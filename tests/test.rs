//! Use: cargo test
//! To show output use: cargo test -- --show-output

use seekstorm::commit::Commit;
use seekstorm::index::wait_for_pending_indexing;
use seekstorm::index::{
    AccessType, Close, Clustering, DeleteDocument, DocumentCompression, FileType, FrequentwordType,
    IndexDocument, IndexDocuments, IndexMetaObject, LexicalSimilarity, NgramSet, StemmerType,
    StopwordType, TokenizerType, create_index, open_index,
};
use seekstorm::iterator::GetIterator;
use seekstorm::search::{
    FacetValue, QueryRewriting, QueryType, ResultSort, ResultType, Search, SearchMode, SortOrder,
};
use seekstorm::vector::{Embedding, Inference, Model, Precision, Quantization};
use seekstorm::vector_similarity::{AnnMode, VectorSimilarity};
use std::collections::HashSet;
use std::{fs, path::Path};

#[tokio::test]
async fn test_reopen_allocates_docids_after_persisted_deletions() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let index_path = std::path::PathBuf::from(format!(
        "/cache/tmp/seekstorm-reopen-docid-{}-{nonce}",
        std::process::id()
    ));
    let schema: Vec<seekstorm::index::SchemaField> = serde_json::from_str(
        r#"[{"field":"text","field_type":"Text","store":true,"index_lexical":true,"longest":true}]"#,
    )
    .unwrap();
    let meta = IndexMetaObject {
        id: 0,
        name: "reopen-docid-regression".into(),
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
    };
    let index = create_index(&index_path, meta, &schema, &Vec::new(), 11, true, Some(1))
        .await
        .unwrap();
    let mut first = serde_json::Map::new();
    first.insert(
        "text".into(),
        serde_json::Value::String("bronze falcon".into()),
    );
    index
        .index_document(first.into_iter().collect(), FileType::None)
        .await;
    wait_for_pending_indexing(&index).await;
    index.commit().await;
    let before_delete = index
        .get_iterator(None, 0, 10, false, true, vec!["text".into()])
        .await;
    assert_eq!(
        before_delete
            .results
            .iter()
            .map(|item| item.doc_id)
            .collect::<Vec<_>>(),
        vec![0]
    );
    index.delete_document(0).await;
    index.commit().await;
    let after_delete = index
        .get_iterator(None, 0, 10, false, false, Vec::new())
        .await;
    assert!(after_delete.results.is_empty());
    index.close().await;

    let reopened = open_index(&index_path).await.unwrap();
    assert_eq!(reopened.read().await.indexed_doc_count().await, 1);
    assert_eq!(reopened.read().await.current_doc_count().await, 0);
    assert_eq!(reopened.read().await.uncommitted_doc_count().await, 0);
    let mut second = serde_json::Map::new();
    second.insert(
        "text".into(),
        serde_json::Value::String("silver falcon memory".into()),
    );
    reopened
        .index_document(second.into_iter().collect(), FileType::None)
        .await;
    wait_for_pending_indexing(&reopened).await;
    assert_eq!(reopened.read().await.indexed_doc_count().await, 2);
    assert_eq!(reopened.read().await.current_doc_count().await, 1);
    assert_eq!(reopened.read().await.uncommitted_doc_count().await, 1);
    let visible = reopened
        .search(
            "silver".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            true,
            vec!["text".into()],
            vec![],
            vec![],
            vec![],
            QueryRewriting::SearchOnly,
        )
        .await;
    assert_eq!(
        visible
            .results
            .iter()
            .map(|result| result.doc_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    let hidden = reopened
        .search(
            "silver".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            vec!["text".into()],
            vec![],
            vec![],
            vec![],
            QueryRewriting::SearchOnly,
        )
        .await;
    assert!(hidden.results.is_empty());
    let deleted = reopened
        .search(
            "bronze".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            true,
            vec!["text".into()],
            vec![],
            vec![],
            vec![],
            QueryRewriting::SearchOnly,
        )
        .await;
    assert!(deleted.results.is_empty());
    reopened.commit().await;
    assert_eq!(reopened.read().await.current_doc_count().await, 1);
    assert_eq!(reopened.read().await.committed_doc_count().await, 2);
    let after_add = reopened
        .get_iterator(None, 0, 10, false, true, vec!["text".into()])
        .await;
    assert_eq!(
        after_add
            .results
            .iter()
            .map(|item| item.doc_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        after_add.results[0].doc.as_ref().unwrap()["text"],
        "silver falcon memory"
    );
    reopened.close().await;

    let reopened_again = open_index(&index_path).await.unwrap();
    assert_eq!(reopened_again.read().await.indexed_doc_count().await, 2);
    assert_eq!(reopened_again.read().await.current_doc_count().await, 1);
    assert_eq!(reopened_again.read().await.committed_doc_count().await, 2);
    let final_docs = reopened_again
        .get_iterator(None, 0, 10, false, true, vec!["text".into()])
        .await;
    assert_eq!(
        final_docs
            .results
            .iter()
            .map(|item| item.doc_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    let found = reopened_again
        .search(
            "silver".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            vec!["text".into()],
            vec![],
            vec![],
            vec![],
            QueryRewriting::SearchOnly,
        )
        .await;
    assert_eq!(
        found
            .results
            .iter()
            .map(|result| result.doc_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    reopened_again.close().await;
}

#[tokio::test]
async fn test_reopen_docid_high_watermark_with_uneven_shards() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let index_path = std::path::PathBuf::from(format!(
        "/cache/tmp/seekstorm-reopen-multishard-{}-{nonce}",
        std::process::id()
    ));
    let schema: Vec<seekstorm::index::SchemaField> = serde_json::from_str(
        r#"[{"field":"text","field_type":"Text","store":true,"index_lexical":true,"longest":true}]"#,
    ).unwrap();
    let meta = IndexMetaObject {
        id: 0,
        name: "reopen-multishard-docid-regression".into(),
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
    };
    let index = create_index(&index_path, meta, &schema, &Vec::new(), 11, true, None)
        .await
        .unwrap();
    for text in [
        "amber alpha",
        "birch beta",
        "cobalt gamma",
        "dune delta",
        "ember epsilon",
    ] {
        let mut document = serde_json::Map::new();
        document.insert("text".into(), serde_json::Value::String(text.into()));
        index
            .index_document(document.into_iter().collect(), FileType::None)
            .await;
    }
    wait_for_pending_indexing(&index).await;
    index.commit().await;
    let original = index
        .get_iterator(None, 0, 20, false, true, vec!["text".into()])
        .await;
    let original_ids = original
        .results
        .iter()
        .map(|item| item.doc_id)
        .collect::<Vec<_>>();
    assert_eq!(original_ids, vec![0, 1, 2, 3, 4]);
    index.delete_document(4).await;
    index.commit().await;
    assert!(
        index
            .get_iterator(None, 0, 20, false, false, Vec::new())
            .await
            .results
            .iter()
            .all(|item| item.doc_id != 4)
    );
    index.close().await;

    let reopened = open_index(&index_path).await.unwrap();
    assert_eq!(reopened.read().await.current_doc_count().await, 4);
    let mut document = serde_json::Map::new();
    document.insert(
        "text".into(),
        serde_json::Value::String("frost zeta".into()),
    );
    reopened
        .index_document(document.into_iter().collect(), FileType::None)
        .await;
    wait_for_pending_indexing(&reopened).await;

    assert_eq!(reopened.read().await.indexed_doc_count().await, 6);
    assert_eq!(reopened.read().await.current_doc_count().await, 5);
    let after_first_reopen = reopened
        .get_iterator(None, 0, 20, false, true, vec!["text".into()])
        .await;
    let first_reopen_ids = after_first_reopen
        .results
        .iter()
        .map(|item| item.doc_id)
        .collect::<Vec<_>>();
    assert_eq!(first_reopen_ids, vec![0, 1, 2, 3, 6]);
    assert!(
        after_first_reopen
            .results
            .iter()
            .any(|item| item.doc_id == 6)
    );
    let zeta = reopened
        .search(
            "zeta".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            true,
            vec!["text".into()],
            vec![],
            vec![],
            vec![],
            QueryRewriting::SearchOnly,
        )
        .await;
    assert_eq!(
        zeta.results
            .iter()
            .map(|result| result.doc_id)
            .collect::<Vec<_>>(),
        vec![6]
    );
    let deleted = reopened
        .search(
            "epsilon".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            true,
            vec!["text".into()],
            vec![],
            vec![],
            vec![],
            QueryRewriting::SearchOnly,
        )
        .await;
    assert!(deleted.results.is_empty());
    reopened.commit().await;
    reopened.close().await;

    let reopened_again = open_index(&index_path).await.unwrap();
    let mut final_document = serde_json::Map::new();
    final_document.insert(
        "text".into(),
        serde_json::Value::String("glacier eta".into()),
    );
    reopened_again
        .index_document(final_document.into_iter().collect(), FileType::None)
        .await;
    wait_for_pending_indexing(&reopened_again).await;

    assert_eq!(reopened_again.read().await.current_doc_count().await, 6);
    let final_docs = reopened_again
        .get_iterator(None, 0, 20, true, true, vec!["text".into()])
        .await;
    let final_ids = final_docs
        .results
        .iter()
        .map(|item| item.doc_id)
        .collect::<Vec<_>>();
    assert_eq!(final_ids, vec![0, 1, 2, 3, 4, 6, 8]);
    let eta = reopened_again
        .search(
            "eta".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            true,
            vec!["text".into()],
            vec![],
            vec![],
            vec![],
            QueryRewriting::SearchOnly,
        )
        .await;
    assert_eq!(
        eta.results
            .iter()
            .map(|result| result.doc_id)
            .collect::<Vec<_>>(),
        vec![8]
    );
    reopened_again.commit().await;
    reopened_again.close().await;

    let final_reopen = open_index(&index_path).await.unwrap();
    assert_eq!(final_reopen.read().await.indexed_doc_count().await, 7);
    assert_eq!(final_reopen.read().await.current_doc_count().await, 6);
    let persisted = final_reopen
        .get_iterator(None, 0, 20, false, true, vec!["text".into()])
        .await;
    assert_eq!(
        persisted
            .results
            .iter()
            .map(|item| item.doc_id)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 6, 8]
    );
    final_reopen.close().await;
}

#[tokio::test]
/// create_index test
async fn test_01_create_index() {
    let index_path = Path::new("tests/index_test/");
    let _ = fs::remove_dir_all(index_path);

    let schema_json = r#"
    [{"field":"title","field_type":"Text","store":false,"index_lexical":false},
    {"field":"body","field_type":"Text","store":true,"index_lexical":true,"longest":true},
    {"field":"url","field_type":"Text","store":false,"index_lexical":false}]"#;
    let schema = serde_json::from_str(schema_json).unwrap();

    let meta = IndexMetaObject {
        id: 0,
        name: "test_index".into(),
        lexical_similarity: LexicalSimilarity::Bm25f,
        tokenizer: TokenizerType::UnicodeAlphanumeric,
        stemmer: StemmerType::None,
        stop_words: StopwordType::None,
        frequent_words: FrequentwordType::English,
        ngram_indexing: NgramSet::NgramFF as u8 | NgramSet::NgramFFF as u8,
        document_compression: DocumentCompression::Snappy,
        access_type: AccessType::Mmap,
        spelling_correction: None,
        query_completion: None,
        clustering: Clustering::None,
        inference: Inference::None,
    };

    let segment_number_bits1 = 11;
    let index_arc = create_index(
        index_path,
        meta,
        &schema,
        &Vec::new(),
        segment_number_bits1,
        false,
        None,
    )
    .await
    .unwrap();
    let index = index_arc.read().await;

    let result = index.meta.id;
    assert_eq!(result, 0);
    index_arc.close().await;

    //println!("test1 {} µs", start_time.elapsed().as_micros());
}

#[tokio::test]
/// index document
async fn test_02_index_document() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    // index document
    let document_json = r#"
    {"title":"title1 test","body":"body1","url":"url1"}"#;
    let document = serde_json::from_str(document_json).unwrap();
    index_arc.index_document(document, FileType::None).await;

    // index documents
    let documents_json = r#"
    [{"title":"title1 test","body":"body1","url":"url1"},
    {"title":"title2","body":"body2 test","url":"url2"},
    {"title":"title3 test","body":"body3 test","url":"url3"}]"#;
    let documents_vec = serde_json::from_str(documents_json).unwrap();
    index_arc.index_documents(documents_vec).await;

    // wait until all index threads are finished and commit
    index_arc.commit().await;

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 4);

    index_arc.close().await;
}

#[tokio::test]
/// get iterator
async fn test_03_get_iterator() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 4);

    //min doc_id
    let iterator = index_arc
        .get_iterator(None, 0, 1, false, false, vec![])
        .await;
    let result = iterator.results.first().unwrap().doc_id;
    assert_eq!(result, 0);

    //max doc_id
    let iterator = index_arc
        .get_iterator(None, 0, -1, false, false, vec![])
        .await;
    let result = iterator.results.first().unwrap().doc_id;
    assert_eq!(result, 3);

    //previous doc_id
    let iterator = index_arc
        .get_iterator(Some(3), 1, -1, false, false, vec![])
        .await;

    let result = iterator.results.first().unwrap().doc_id;
    assert_eq!(result, 2);

    //next doc_id
    let iterator = index_arc
        .get_iterator(Some(0), 1, 1, false, false, vec![])
        .await;
    let result = iterator.results.first().unwrap().doc_id;
    assert_eq!(result, 1);

    index_arc.close().await;
}

#[tokio::test]
/// query index
async fn test_04_query_index() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 4);

    let query = "+body2 +test".into();
    let result_object = index_arc
        .search(
            query,
            None,
            QueryType::Intersection,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.results.len();
    assert_eq!(result, 1);

    let result = result_object.result_count;
    assert_eq!(result, 1);

    let result = result_object.result_count_total;
    assert_eq!(result, 1);

    //

    let query = "test".into();
    let result_object = index_arc
        .search(
            query,
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::Count,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.results.len();
    assert_eq!(result, 0);

    let result = result_object.result_count;
    assert_eq!(result, 0);

    let result = result_object.result_count_total;
    assert_eq!(result, 2);

    index_arc.close().await;
}

#[tokio::test]
/// empty query
async fn test_05_empty_query() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 4);

    // default (descending)

    let result_object = index_arc
        .search(
            "".into(),
            None,
            QueryType::Intersection,
            SearchMode::Lexical,
            true,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.results.first().unwrap().doc_id;
    assert_eq!(result, 3);

    let result = result_object.results.len();
    assert_eq!(result, 4);

    let result = result_object.result_count;
    assert_eq!(result, 4);

    let result = result_object.result_count_total;
    assert_eq!(result, 4);

    // descending

    let result_sort = vec![ResultSort {
        field: "_id".into(),
        order: SortOrder::Descending,
        base: FacetValue::None,
    }];

    let result_object = index_arc
        .search(
            "".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            true,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            result_sort,
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.results.first().unwrap().doc_id;
    assert_eq!(result, 3);

    let result = result_object.results.len();
    assert_eq!(result, 4);

    let result = result_object.result_count;
    assert_eq!(result, 4);

    let result = result_object.result_count_total;
    assert_eq!(result, 4);

    // ascending

    let result_sort = vec![ResultSort {
        field: "_id".into(),
        order: SortOrder::Ascending,
        base: FacetValue::None,
    }];

    let result_object = index_arc
        .search(
            "".into(),
            None,
            QueryType::Union,
            SearchMode::Lexical,
            true,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            result_sort,
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.results.first().unwrap().doc_id;
    assert_eq!(result, 0);

    let result = result_object.results.len();
    assert_eq!(result, 4);

    let result = result_object.result_count;
    assert_eq!(result, 4);

    let result = result_object.result_count_total;
    assert_eq!(result, 4);

    index_arc.close().await;
}

#[tokio::test]
/// clear index
async fn test_06_clear_index() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 4);

    // clear index
    index_arc.write().await.clear_index().await;

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 0);

    // index document
    let document_json = r#"
    {"title":"title1 test","body":"body1","url":"url1"}"#;
    let document = serde_json::from_str(document_json).unwrap();
    index_arc.index_document(document, FileType::None).await;

    // wait until all index threads are finished and commit
    index_arc.commit().await;

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 1);
    println!("indexed_doc_count: {}", result);

    // query index
    let query = "body1".into();
    let result_object = index_arc
        .search(
            query,
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    for r in result_object.results.iter() {
        println!("result doc_id: {}", r.doc_id);
    }

    let result = result_object.result_count_total;
    assert_eq!(result, 1);

    index_arc.close().await;
}

#[tokio::test]
/// get document
async fn test_07_get_document() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 1);

    let highlighter = None;
    let return_fields_filter = HashSet::new();
    let distance_fields = Vec::new();
    let index = index_arc.read().await;

    let doc = index
        .get_document(
            0,
            false,
            &highlighter,
            &return_fields_filter,
            &distance_fields,
        )
        .await
        .unwrap();

    let value = doc.get("body").unwrap().to_owned();
    let result = serde_json::from_value::<String>(value).unwrap();

    assert_eq!(result, "body1");
    index_arc.close().await;
}

#[tokio::test]
/// delete document
async fn test_08_delete_document() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 1);

    // query index before delete
    let query = "body1".into();
    let result_object = index_arc
        .search(
            query,
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.result_count_total;
    assert_eq!(result, 1);

    // delete document
    index_arc
        .delete_document(result_object.results[0].doc_id as u64)
        .await;

    // query index after delete
    let query = "body1".into();
    let result_object = index_arc
        .search(
            query,
            None,
            QueryType::Union,
            SearchMode::Lexical,
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.result_count_total;
    assert_eq!(result, 0);

    let result = index_arc.read().await.current_doc_count().await;
    assert_eq!(result, 0);
}

//#### vector search: internal inference

#[tokio::test]
/// create_index test
async fn test_09_create_index_vector_internal() {
    let index_path = Path::new("tests/index_test/");
    let _ = fs::remove_dir_all(index_path);

    let schema_json = r#"
    [{"field":"title","field_type":"Text","store":false,"index_lexical":false,"index_vector":true},
    {"field":"body","field_type":"Text","store":true,"index_lexical":false,"index_vector":true},
    {"field":"url","field_type":"Text","store":false,"index_lexical":false,"index_vector":false}]"#;
    let schema = serde_json::from_str(schema_json).unwrap();

    let meta = IndexMetaObject {
        id: 0,
        name: "test_index".into(),
        lexical_similarity: LexicalSimilarity::Bm25f,
        tokenizer: TokenizerType::UnicodeAlphanumeric,
        stemmer: StemmerType::None,
        stop_words: StopwordType::None,
        frequent_words: FrequentwordType::English,
        ngram_indexing: NgramSet::SingleTerm as u8,
        document_compression: DocumentCompression::Snappy,
        access_type: AccessType::Mmap,
        spelling_correction: None,
        query_completion: None,
        clustering: Clustering::None,
        inference: Inference::Model2Vec {
            model: Model::PotionBase2M,
            chunk_size: 1000,
            quantization: Quantization::ScalarQuantizationI8,
        },
    };

    let segment_number_bits1 = 11;
    let index_arc = create_index(
        index_path,
        meta,
        &schema,
        &Vec::new(),
        segment_number_bits1,
        false,
        None,
    )
    .await
    .unwrap();
    let index = index_arc.read().await;

    let result = index.meta.id;
    assert_eq!(result, 0);
    index_arc.close().await;
}

#[tokio::test]
/// index document
async fn test_10_index_document_vector_internal() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    // index documents
    let documents_json = r#"
    [{"title":"pink panther","body":"animal from a comedy","url":"url1"},
    {"title":"blue whale","body":"largest mammal in the ocean","url":"url2"},
    {"title":"red fox","body":"small carnivorous mammal","url":"url3"}]"#;
    let documents_vec = serde_json::from_str(documents_json).unwrap();
    index_arc.index_documents(documents_vec).await;

    // wait until all index threads are finished and commit
    index_arc.commit().await;

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 3);

    index_arc.close().await;
}

#[tokio::test]
/// query index
async fn test_11_query_index_vector_internal() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 3);

    let query = "rosy panther".into();
    let result_object = index_arc
        .search(
            query,
            None,
            QueryType::Union,
            SearchMode::Vector {
                similarity_threshold: Some(0.7),
                ann_mode: AnnMode::All,
            },
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.results.len();
    assert_eq!(result, 1);

    let result = result_object.result_count;
    assert_eq!(result, 1);

    let result = result_object.result_count_total;
    assert_eq!(result, 1);
}

//#### vector search: external inference

#[tokio::test]
/// create_index test
async fn test_12_create_index_vector_external() {
    let index_path = Path::new("tests/index_test/");
    let _ = fs::remove_dir_all(index_path);

    let schema_json = r#"
    [{"field":"vector","field_type":"Json","store":false,"index_lexical":false,"index_vector":true},
    {"field":"index","field_type":"Text","store":true,"index_lexical":false,"index_vector":false}]"#;
    let schema = serde_json::from_str(schema_json).unwrap();

    let meta = IndexMetaObject {
        id: 0,
        name: "test_index".into(),
        lexical_similarity: LexicalSimilarity::Bm25f,
        tokenizer: TokenizerType::UnicodeAlphanumeric,
        stemmer: StemmerType::None,
        stop_words: StopwordType::None,
        frequent_words: FrequentwordType::English,
        ngram_indexing: NgramSet::SingleTerm as u8,
        document_compression: DocumentCompression::Snappy,
        access_type: AccessType::Mmap,
        spelling_correction: None,
        query_completion: None,
        clustering: Clustering::None,
        inference: Inference::External {
            dimensions: 128,
            precision: Precision::F32,
            quantization: Quantization::None,
            similarity: VectorSimilarity::Euclidean,
        },
    };

    let segment_number_bits1 = 11;
    let index_arc = create_index(
        index_path,
        meta,
        &schema,
        &Vec::new(),
        segment_number_bits1,
        false,
        Some(2),
    )
    .await
    .unwrap();
    let index = index_arc.read().await;

    let result = index.meta.id;
    assert_eq!(result, 0);
    index_arc.close().await;

    //println!("test1 {} µs", start_time.elapsed().as_micros());
}

#[tokio::test]
/// index document
async fn test_13_index_document_vector_external() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    // index documents
    let documents_json = r#"
    [{"vector":[0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018, 0.019, 0.020, 0.021, 0.022, 0.023, 0.024, 0.025, 0.026, 0.027, 0.028, 0.029, 0.030, 0.031, 0.032, 0.033, 0.034, 0.035, 0.036, 0.037, 0.038, 0.039, 0.040, 0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.049, 0.050, 0.051, 0.052, 0.053, 0.054, 0.055, 0.056, 0.057, 0.058, 0.059, 0.060, 0.061, 0.062, 0.063, 0.064, 0.065, 0.066, 0.067, 0.068, 0.069, 0.070, 0.071, 0.072, 0.073, 0.074, 0.075, 0.076, 0.077, 0.078, 0.079, 0.080, 0.081, 0.082, 0.083, 0.084, 0.085, 0.086, 0.087, 0.088, 0.089, 0.090, 0.091, 0.092, 0.093, 0.094, 0.095, 0.096, 0.097, 0.098, 0.099, 0.100, 0.101, 0.102, 0.103, 0.104, 0.105, 0.106, 0.107, 0.108, 0.109, 0.110, 0.111, 0.112, 0.113, 0.114, 0.115, 0.116, 0.117, 0.118, 0.119, 0.120, 0.121, 0.122, 0.123, 0.124, 0.125, 0.126, 0.127, 0.128],"index":"0"},
    {"vector":[0.129, 0.130, 0.131, 0.132, 0.133, 0.134, 0.135, 0.136, 0.137, 0.138, 0.139, 0.140, 0.141, 0.142, 0.143, 0.144, 0.145, 0.146, 0.147, 0.148, 0.149, 0.150, 0.151, 0.152, 0.153, 0.154, 0.155, 0.156, 0.157, 0.158, 0.159, 0.160, 0.161, 0.162, 0.163, 0.164, 0.165, 0.166, 0.167, 0.168, 0.169, 0.170, 0.171, 0.172, 0.173, 0.174, 0.175, 0.176, 0.177, 0.178, 0.179, 0.180, 0.181, 0.182, 0.183, 0.184, 0.185, 0.186, 0.187, 0.188, 0.189, 0.190, 0.191, 0.192, 0.193, 0.194, 0.195, 0.196, 0.197, 0.198, 0.199, 0.200, 0.201, 0.202, 0.203, 0.204, 0.205, 0.206, 0.207, 0.208, 0.209, 0.210, 0.211, 0.212, 0.213, 0.214, 0.215, 0.216, 0.217, 0.218, 0.219, 0.220, 0.221, 0.222, 0.223, 0.224, 0.225, 0.226, 0.227, 0.228, 0.229, 0.230, 0.231, 0.232, 0.233, 0.234, 0.235, 0.236, 0.237, 0.238, 0.239, 0.240, 0.241, 0.242, 0.243, 0.244, 0.245, 0.246, 0.247, 0.248, 0.249, 0.250, 0.251, 0.252, 0.253, 0.254, 0.255, 0.256],"index":"1"},
    {"vector":[0.257, 0.258, 0.259, 0.260, 0.261, 0.262, 0.263, 0.264, 0.265, 0.266, 0.267, 0.268, 0.269, 0.270, 0.271, 0.272, 0.273, 0.274, 0.275, 0.276, 0.277, 0.278, 0.279, 0.280, 0.281, 0.282, 0.283, 0.284, 0.285, 0.286, 0.287, 0.288, 0.289, 0.290, 0.291, 0.292, 0.293, 0.294, 0.295, 0.296, 0.297, 0.298, 0.299, 0.300, 0.301, 0.302, 0.303, 0.304, 0.305, 0.306, 0.307, 0.308, 0.309, 0.310, 0.311, 0.312, 0.313, 0.314, 0.315, 0.316, 0.317, 0.318, 0.319, 0.320, 0.321, 0.322, 0.323, 0.324, 0.325, 0.326, 0.327, 0.328, 0.329, 0.330, 0.331, 0.332, 0.333, 0.334, 0.335, 0.336, 0.337, 0.338, 0.339, 0.340, 0.341, 0.342, 0.343, 0.344, 0.345, 0.346, 0.347, 0.348, 0.349, 0.350, 0.351, 0.352, 0.353, 0.354, 0.355, 0.356, 0.357, 0.358, 0.359, 0.360, 0.361, 0.362, 0.363, 0.364, 0.365, 0.366, 0.367, 0.368, 0.369, 0.370, 0.371, 0.372, 0.373, 0.374, 0.375, 0.376, 0.377, 0.378, 0.379, 0.380, 0.381, 0.382, 0.383, 0.384],"index":"2"}]"#;
    let documents_vec = serde_json::from_str(documents_json).unwrap();
    index_arc.index_documents(documents_vec).await;

    // wait until all index threads are finished and commit
    index_arc.commit().await;

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 3);

    index_arc.close().await;
}

#[tokio::test]
/// query index
async fn test_14_query_index_vector_external() {
    // open index
    let index_path = Path::new("tests/index_test/");
    let index_arc = open_index(index_path).await.unwrap();

    let result = index_arc.read().await.indexed_doc_count().await;
    assert_eq!(result, 3);

    let query = String::new();
    let query_vector = vec![
        0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013,
        0.014, 0.015, 0.016, 0.017, 0.018, 0.019, 0.020, 0.021, 0.022, 0.023, 0.024, 0.025, 0.026,
        0.027, 0.028, 0.029, 0.030, 0.031, 0.032, 0.033, 0.034, 0.035, 0.036, 0.037, 0.038, 0.039,
        0.040, 0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.049, 0.050, 0.051, 0.052,
        0.053, 0.054, 0.055, 0.056, 0.057, 0.058, 0.059, 0.060, 0.061, 0.062, 0.063, 0.064, 0.065,
        0.066, 0.067, 0.068, 0.069, 0.070, 0.071, 0.072, 0.073, 0.074, 0.075, 0.076, 0.077, 0.078,
        0.079, 0.080, 0.081, 0.082, 0.083, 0.084, 0.085, 0.086, 0.087, 0.088, 0.089, 0.090, 0.091,
        0.092, 0.093, 0.094, 0.095, 0.096, 0.097, 0.098, 0.099, 0.100, 0.101, 0.102, 0.103, 0.104,
        0.105, 0.106, 0.107, 0.108, 0.109, 0.110, 0.111, 0.112, 0.113, 0.114, 0.115, 0.116, 0.117,
        0.118, 0.119, 0.120, 0.121, 0.122, 0.123, 0.124, 0.125, 0.126, 0.127, 0.128,
    ];
    let query_embedding = Embedding::F32(query_vector);
    let result_object = index_arc
        .search(
            query,
            Some(query_embedding),
            QueryType::Union,
            SearchMode::Vector {
                similarity_threshold: None,
                ann_mode: AnnMode::All,
            },
            false,
            0,
            10,
            ResultType::TopkCount,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            QueryRewriting::SearchOnly,
        )
        .await;

    let result = result_object.results.len();
    assert_eq!(result, 3);

    let result = result_object.result_count;
    assert_eq!(result, 3);

    let result = result_object.result_count_total;
    assert_eq!(result, 3);
}
