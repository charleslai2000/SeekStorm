//! Use: cargo test
//! To show output use: cargo test -- --show-output

use seekstorm::commit::Commit;
use seekstorm::index::wait_for_pending_indexing;
use seekstorm::index::{
    AccessType, Close, Clustering, DeleteDocument, DocumentCompression, FileType, FrequentwordType,
    IndexConfig, IndexDocument, LexicalSimilarity, NgramSet, StemmerType, StopwordType,
    TokenizerType, create_index, open_index,
};
use seekstorm::iterator::GetIterator;
use seekstorm::search::{ResultType, Search};
use seekstorm::vector::Inference;

#[tokio::test]
async fn test_reopen_allocates_docids_after_persisted_deletions() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let index_path = std::env::temp_dir().join(format!(
        "seekstorm-reopen-docid-{}-{nonce}",
        std::process::id()
    ));
    let schema: Vec<seekstorm::index::SchemaField> = serde_json::from_str(
        r#"[{"field":"text","field_type":"Text","store":true,"index_lexical":true,"longest":true}]"#,
    )
    .unwrap();
    let meta = IndexConfig {
        id: 0,
        segment_number_bits: 11,
        parallel_search: Default::default(),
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
    let index = create_index(&index_path, meta, &schema, &Vec::new())
        .mute(true)
        .force_shard_number(1)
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
        .search(seekstorm::search::SearchRequest {
            query_string: "silver",
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            include_uncommitted: true,
            field_filter: vec!["text".into()],
            ..Default::default()
        })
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
        .search(seekstorm::search::SearchRequest {
            query_string: "silver",
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            field_filter: vec!["text".into()],
            ..Default::default()
        })
        .await;
    assert!(hidden.results.is_empty());
    let deleted = reopened
        .search(seekstorm::search::SearchRequest {
            query_string: "bronze",
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            include_uncommitted: true,
            field_filter: vec!["text".into()],
            ..Default::default()
        })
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
        .search(seekstorm::search::SearchRequest {
            query_string: "silver",
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            field_filter: vec!["text".into()],
            ..Default::default()
        })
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
    let index_path = std::env::temp_dir().join(format!(
        "seekstorm-reopen-multishard-{}-{nonce}",
        std::process::id()
    ));
    let schema: Vec<seekstorm::index::SchemaField> = serde_json::from_str(
        r#"[{"field":"text","field_type":"Text","store":true,"index_lexical":true,"longest":true}]"#,
    ).unwrap();
    let meta = IndexConfig {
        id: 0,
        segment_number_bits: 11,
        parallel_search: Default::default(),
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
    let index = create_index(&index_path, meta, &schema, &Vec::new())
        .mute(true)
        .force_shard_number(2)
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
        .search(seekstorm::search::SearchRequest {
            query_string: "zeta",
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            include_uncommitted: true,
            field_filter: vec!["text".into()],
            ..Default::default()
        })
        .await;
    assert_eq!(
        zeta.results
            .iter()
            .map(|result| result.doc_id)
            .collect::<Vec<_>>(),
        vec![6]
    );
    let deleted = reopened
        .search(seekstorm::search::SearchRequest {
            query_string: "epsilon",
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            include_uncommitted: true,
            field_filter: vec!["text".into()],
            ..Default::default()
        })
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
        .search(seekstorm::search::SearchRequest {
            query_string: "eta",
            length: 10,
            result_type: ResultType::TopkCount,
            return_documents: None,
            include_uncommitted: true,
            field_filter: vec!["text".into()],
            ..Default::default()
        })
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
