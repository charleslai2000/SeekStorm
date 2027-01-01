use seekstorm::{
    commit::Commit,
    index::{
        AccessType, Close, Clustering, Document, DocumentCompression, FrequentwordType,
        IndexConfig, IndexDocuments, LexicalSimilarity, NgramSet, SchemaField, StemmerType,
        StopwordType, TokenizerType, create_index, open_index, wait_for_pending_indexing,
    },
    search::{ResultType, Search, SearchRequest},
    vector::Inference,
};
use serde_json::json;

async fn dense_term(access_type: AccessType) {
    let path = std::env::temp_dir().join(format!("pivot-{}-{access_type:?}", std::process::id()));
    assert!(!path.exists());
    let schema: Vec<SchemaField> = serde_json::from_str(
        r#"[
        {"field":"id","field_type":"Text","store":true,"index_lexical":true},
        {"field":"text","field_type":"Text","store":true,"index_lexical":true}
    ]"#,
    )
    .unwrap();
    let meta = IndexConfig {
        id: 0,
        segment_number_bits: 11,
        parallel_search: Default::default(),
        name: "dense-term".into(),
        lexical_similarity: LexicalSimilarity::Bm25f,
        tokenizer: TokenizerType::UnicodeAlphanumeric,
        stemmer: StemmerType::None,
        stop_words: StopwordType::None,
        frequent_words: FrequentwordType::English,
        ngram_indexing: NgramSet::NgramFF as u8,
        document_compression: DocumentCompression::None,
        access_type,
        spelling_correction: None,
        query_completion: None,
        clustering: Clustering::None,
        inference: Inference::None,
    };
    let index = create_index(&path, meta, &schema, &[])
        .mute(true)
        .force_shard_number(1)
        .await
        .unwrap();
    let mut start = 0;
    for end in [65_280, 65_536, 65_537] {
        let docs = (start..end)
            .map(|i| {
                let mut doc = Document::new();
                doc.insert("id".into(), json!(i.to_string()));
                doc.insert("text".into(), json!("procedure artifact approval evidence"));
                doc
            })
            .collect();
        index.index_documents(docs).await;
        wait_for_pending_indexing(&index).await;
        index.commit().await;
        check(&index, end).await;
        start = end;
    }
    index.close().await;
    drop(index);
    let reopened = open_index(&path).await.unwrap();
    check(&reopened, start).await;
    reopened.close().await;
    drop(reopened);
    std::fs::remove_dir_all(path).unwrap();
}

async fn check(index: &seekstorm::index::IndexArc, n: usize) {
    for query_string in ["approval", "\"approval evidence\""] {
        let results = index
            .search(SearchRequest {
                query_string,
                length: n + 1,
                result_type: ResultType::TopkCount,
                return_documents: None,
                ..Default::default()
            })
            .await;
        let mut ids: Vec<_> = results.results.into_iter().map(|r| r.doc_id).collect();
        ids.sort_unstable();
        assert_eq!(ids.len(), n);
        for (expected, actual) in ids.into_iter().enumerate() {
            assert_eq!(actual, expected, "{query_string} count={n}");
        }
    }
}

#[tokio::test]
async fn mmap_dense_term() {
    dense_term(AccessType::Mmap).await
}

#[tokio::test]
async fn ram_dense_term() {
    dense_term(AccessType::Ram).await
}
