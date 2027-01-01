use seekstorm::commit::Commit;
use seekstorm::index::{
    AccessType, Close, Clustering, Document, DocumentCompression, FileType, FrequentwordType,
    IndexConfig, IndexDocument, LexicalSimilarity, NgramSet, QueryCompletion, StemmerType,
    StopwordType, TokenizerType, create_index, open_index, wait_for_pending_indexing,
};
use seekstorm::iterator::GetIterator;
use seekstorm::search::{ResultType, Search, SearchMode};
use seekstorm::vector::{Embedding, Inference, Precision, Quantization};
use seekstorm::vector_similarity::{AnnMode, VectorSimilarity};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct TestRoot(PathBuf);

impl TestRoot {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "g107-index-lifetime-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create unique test root");
        Self(path)
    }

    fn index_path(&self) -> PathBuf {
        self.0.join("index")
    }
}

impl Drop for TestRoot {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("preserving failing G107 index root: {}", self.0.display());
            return;
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn meta() -> IndexConfig {
    IndexConfig {
        id: 107,
        segment_number_bits: 11,
        parallel_search: Default::default(),
        name: "g107-index-lifetime".into(),
        lexical_similarity: LexicalSimilarity::Bm25f,
        tokenizer: TokenizerType::UnicodeAlphanumeric,
        stemmer: StemmerType::None,
        stop_words: StopwordType::None,
        frequent_words: FrequentwordType::None,
        ngram_indexing: NgramSet::SingleTerm as u8,
        document_compression: DocumentCompression::None,
        access_type: AccessType::Mmap,
        spelling_correction: None,
        query_completion: None,
        clustering: Clustering::None,
        inference: Inference::None,
    }
}

fn schema() -> Vec<seekstorm::index::SchemaField> {
    serde_json::from_str(
        r#"[{"field":"text","field_type":"Text","store":true,"index_lexical":true,"longest":true}]"#,
    )
    .expect("decode test schema")
}

fn document(text: &str) -> Document {
    Document::from_iter([("text".into(), serde_json::Value::String(text.into()))])
}

fn f32_ulp_distance(left: f32, right: f32) -> u32 {
    if left == right {
        return 0;
    }
    let ordered = |value: f32| {
        let bits = value.to_bits();
        if bits & 0x8000_0000 == 0 {
            bits | 0x8000_0000
        } else {
            !bits
        }
    };
    ordered(left).abs_diff(ordered(right))
}

fn assert_score_within_ulps(actual: f32, expected: f32, max_ulps: u32, identity: &str) {
    assert!(
        actual.is_finite(),
        "non-finite score for {identity}: {actual}"
    );
    if expected == 0.0 {
        assert_eq!(actual, 0.0, "nonzero score for {identity}");
    } else {
        let distance = f32_ulp_distance(actual, expected);
        assert!(
            distance <= max_ulps,
            "score for {identity}: actual={actual:?} expected={expected:?} ulp_distance={distance}"
        );
    }
}

#[cfg(target_os = "linux")]
fn kernel_references(index_path: &Path) -> Vec<String> {
    let root = fs::canonicalize(index_path).expect("canonicalize index root");
    let mut references: Vec<_> = fs::read_dir("/proc/self/fd")
        .expect("read process file descriptors")
        .filter_map(Result::ok)
        .filter_map(|entry| fs::read_link(entry.path()).ok())
        .filter(|target| target.starts_with(&root))
        .map(|path| format!("fd:{path:?}"))
        .collect();

    let mappings = fs::read_to_string("/proc/self/maps").expect("read process mappings");
    references.extend(
        mappings
            .lines()
            .filter_map(|line| line.split_whitespace().last())
            .filter(|name| Path::new(name).starts_with(&root))
            .map(|path| format!("map:{path}")),
    );
    references
}

#[cfg(not(target_os = "linux"))]
fn kernel_references(_index_path: &Path) -> Vec<String> {
    Vec::new()
}

fn assert_no_kernel_references(index_path: &Path) {
    let references = kernel_references(index_path);
    assert!(
        references.is_empty(),
        "index kernel references remain: {references:?}"
    );
}

#[tokio::test]
async fn created_and_opened_index_release_after_last_owner() {
    let test_root = TestRoot::new();
    let index_path = test_root.index_path();
    let index = create_index(&index_path, meta(), &schema(), &Vec::new())
        .mute(true)
        .force_shard_number(1)
        .await
        .expect("create index");
    index
        .index_document(document("g107 lifecycle regression"), FileType::None)
        .await;
    wait_for_pending_indexing(&index).await;
    index.commit().await;

    let created_clone = Arc::clone(&index);
    let created_weak = Arc::downgrade(&index);
    drop(index);
    assert!(
        created_weak.upgrade().is_some(),
        "external clone did not retain the created index"
    );
    let created_results = created_clone
        .get_iterator(None, 0, 10, false, true, vec!["text".into()])
        .await;
    assert_eq!(created_results.results.len(), 1);
    drop(created_clone);
    assert!(created_weak.upgrade().is_none());
    assert_no_kernel_references(&index_path);

    let reopened = open_index(&index_path).await.expect("open existing index");
    let opened_weak = Arc::downgrade(&reopened);
    reopened.close().await;
    drop(reopened);
    assert!(
        opened_weak.upgrade().is_none(),
        "opened index remains strongly retained after close and last owner drop"
    );
    assert_no_kernel_references(&index_path);
}

#[tokio::test]
async fn multi_shard_completion_and_vector_paths_survive_commit_and_reopen() {
    let test_root = TestRoot::new();
    let index_path = test_root.index_path();
    let mut meta = meta();
    meta.query_completion = Some(QueryCompletion {
        max_completion_entries: 128,
    });
    meta.inference = Inference::External {
        dimensions: 2,
        precision: Precision::F32,
        quantization: Quantization::None,
        similarity: VectorSimilarity::Euclidean,
    };
    let schema: Vec<seekstorm::index::SchemaField> = serde_json::from_str(
        r#"[
            {"field":"text","field_type":"Text","store":true,"index_lexical":true,"longest":true,"completion_source":true},
            {"field":"vector","field_type":"Json","store":false,"index_lexical":false,"index_vector":true}
        ]"#,
    )
    .expect("decode completion and vector schema");

    let index = create_index(&index_path, meta, &schema, &Vec::new())
        .mute(true)
        .force_shard_number(2)
        .await
        .expect("create two-shard index");
    let rows = [
        ("amber river", vec![1.0_f32, 0.0]),
        ("silver forest", vec![0.0, 1.0]),
        ("copper mountain", vec![0.8, 0.2]),
        ("violet ocean", vec![0.2, 0.8]),
    ];
    for (text, vector) in &rows {
        let mut document = Document::new();
        document.insert("text".into(), serde_json::Value::String((*text).into()));
        document.insert("vector".into(), serde_json::json!(vector));
        index.index_document(document, FileType::None).await;
    }
    wait_for_pending_indexing(&index).await;
    index.commit().await;
    assert_eq!(index.read().await.indexed_doc_count().await, 4);
    assert_eq!(index.read().await.indexed_vector_count().await, 4);

    let completions_path = index_path.join("completions.csv");
    index.close().await;
    assert!(
        fs::metadata(&completions_path)
            .expect("completion file persisted")
            .len()
            > 0,
        "completion source data was not committed"
    );
    let created_weak = Arc::downgrade(&index);
    drop(index);
    assert!(created_weak.upgrade().is_none());
    assert_no_kernel_references(&index_path);

    let reopened = open_index(&index_path)
        .await
        .expect("reopen two-shard index");
    assert_eq!(reopened.read().await.indexed_doc_count().await, 4);
    assert_eq!(reopened.read().await.indexed_vector_count().await, 4);
    let iterated = reopened
        .get_iterator(None, 0, 10, false, true, vec!["text".into()])
        .await;
    let mut actual_texts: Vec<_> = iterated
        .results
        .iter()
        .map(|item| item.doc.as_ref().unwrap()["text"].as_str().unwrap())
        .collect();
    actual_texts.sort_unstable();
    assert_eq!(
        actual_texts,
        vec![
            "amber river",
            "copper mountain",
            "silver forest",
            "violet ocean"
        ]
    );

    let vector_results = reopened
        .search(seekstorm::search::SearchRequest {
            query_string: &String::new(),
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            query_vector: Some(Embedding::F32(vec![1.0, 0.0]).into()),
            search_mode: SearchMode::Vector {
                similarity_threshold: None,
                ann_mode: AnnMode::All,
            },
            ..Default::default()
        })
        .await;
    assert_eq!(vector_results.count, 4);
    assert_eq!(vector_results.results.len(), 4);
    let text_by_doc_id: HashMap<_, _> = iterated
        .results
        .iter()
        .map(|item| {
            (
                item.doc_id as usize,
                item.doc.as_ref().unwrap()["text"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            )
        })
        .collect();
    let mut vector_order = Vec::with_capacity(vector_results.results.len());
    let query_embedding = [1.0_f32, 0.0_f32];
    for result in &vector_results.results {
        let text = text_by_doc_id
            .get(&result.doc_id)
            .expect("vector result has an iterated document identity");
        let vector = &rows
            .iter()
            .find(|(body, _)| *body == text.as_str())
            .expect("returned identity is in the original input rows")
            .1;
        let squared_distance = vector
            .iter()
            .zip(query_embedding)
            .map(|(&value, query)| (f64::from(query) - f64::from(value)).powi(2))
            .sum::<f64>();
        let expected_score = -(squared_distance as f32);
        assert_score_within_ulps(result.score, expected_score, 4, text);
        #[cfg(feature = "vb")]
        assert_score_within_ulps(result.vector_score, -expected_score, 4, text);
        #[cfg(feature = "vb")]
        eprintln!(
            "reopened vector result doc_id={} text={text:?} score_bits={:08x} vector_score_bits={:08x}",
            result.doc_id,
            result.score.to_bits(),
            result.vector_score.to_bits()
        );
        #[cfg(not(feature = "vb"))]
        eprintln!(
            "reopened vector result doc_id={} text={text:?} score_bits={:08x}",
            result.doc_id,
            result.score.to_bits()
        );
        vector_order.push(text.clone());
    }
    assert_eq!(
        vector_order,
        vec![
            "amber river",
            "copper mountain",
            "violet ocean",
            "silver forest"
        ]
    );

    let reopened_weak = Arc::downgrade(&reopened);
    reopened.close().await;
    drop(reopened);
    assert!(reopened_weak.upgrade().is_none());
    assert_no_kernel_references(&index_path);
}

#[tokio::test]
async fn spawned_indexing_task_owns_root_until_work_finishes_then_releases_it() {
    let test_root = TestRoot::new();
    let index_path = test_root.index_path();
    let index = create_index(&index_path, meta(), &schema(), &Vec::new())
        .mute(true)
        .force_shard_number(1)
        .await
        .expect("create index");

    let large_text = "g107-lifecycle-token ".repeat(50_000);
    index
        .index_document(document(&large_text), FileType::None)
        .await;
    let index_weak = Arc::downgrade(&index);
    drop(index);

    assert!(
        index_weak.upgrade().is_some(),
        "spawned indexing work lost its root owner before completing"
    );
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if index_weak.upgrade().is_none() && kernel_references(&index_path).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("index task did not release its root after completing");
    assert_no_kernel_references(&index_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_commit_releases_child_task_root_owners() {
    let test_root = TestRoot::new();
    let index_path = test_root.index_path();
    let index = create_index(&index_path, meta(), &schema(), &Vec::new())
        .mute(true)
        .force_shard_number(2)
        .await
        .expect("create two-shard index");
    for doc_id in 0..100_000 {
        index
            .index_document(
                document(&format!("cancel commit document {doc_id}")),
                FileType::None,
            )
            .await;
    }
    wait_for_pending_indexing(&index).await;
    assert_eq!(index.read().await.indexed_doc_count().await, 100_000);

    let index_weak = Arc::downgrade(&index);
    let commit_root = Arc::clone(&index);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let commit_task = tokio::spawn(async move {
        let _ = started_tx.send(());
        commit_root.commit().await;
    });
    started_rx.await.expect("commit task entered");
    tokio::time::sleep(Duration::from_millis(1)).await;
    assert!(
        !commit_task.is_finished(),
        "commit completed before the cancellation observation point"
    );
    commit_task.abort();
    assert!(commit_task.await.unwrap_err().is_cancelled());
    drop(index);

    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if index_weak.upgrade().is_none() && kernel_references(&index_path).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelled commit children retained the root or its files");
}

#[tokio::test]
async fn checked_retirement_preserves_other_shard_and_reopens() {
    let root = TestRoot::new();
    let path = root.index_path();
    let index = create_index(&path, meta(), &schema(), &Vec::new())
        .mute(true)
        .force_shard_number(2)
        .await
        .unwrap();
    for text in ["amber", "bronze", "silver", "gold"] {
        index.index_document(document(text), FileType::None).await;
    }
    wait_for_pending_indexing(&index).await;
    index.commit().await;
    let read = index.read().await;
    let mut initial = Vec::new();
    for id in 0..4 {
        initial.push(
            read.get_document(id, false, &None, &Default::default(), &[])
                .await
                .unwrap(),
        );
    }
    assert!(read.try_delete_documents(&[0, usize::MAX]).await.is_err());
    assert_eq!(read.try_delete_documents(&[3, 3]).await.unwrap(), 1);
    assert_eq!(read.try_delete_documents(&[3]).await.unwrap(), 0);
    assert_eq!(read.current_doc_count().await, 3);
    drop(read);
    drop(index);
    let reopened = open_index(&path).await.unwrap();
    let read = reopened.read().await;
    assert_eq!(read.current_doc_count().await, 3);
    for (id, expected) in initial.into_iter().enumerate() {
        let doc = read
            .get_document(id, false, &None, &Default::default(), &[])
            .await;
        if id == 3 {
            assert!(doc.is_err());
        } else {
            assert_eq!(doc.unwrap(), expected);
        }
    }
}

#[tokio::test]
async fn invalid_shard_config_returns_an_error_to_the_opener() {
    let root = TestRoot::new();
    let path = root.index_path();
    let index = create_index(&path, meta(), &schema(), &[])
        .mute(true)
        .force_shard_number(1)
        .await
        .unwrap();
    index
        .index_document(document("metadata"), FileType::None)
        .await;
    wait_for_pending_indexing(&index).await;
    index.close().await;
    drop(index);
    let config = path.join("shards/0/index.json");
    fs::write(&config, b"{").unwrap();
    assert!(matches!(open_index(&path).await, Err(e) if e.contains("invalid index.json")));
    assert_eq!(fs::read(config).unwrap(), b"{");
}
