// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `prepare_compaction_commit` followed by `CommitBuilder::execute` against `commit_compaction`.

use super::*;
use crate::dataset::CommitBuilder;
use crate::utils::test::copy_dir_all;
use futures::TryStreamExt;

async fn rows(dataset: &Dataset) -> RecordBatch {
    let batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    concat_batches(&batches[0].schema(), &batches).unwrap()
}

async fn sorted_indices(dataset: &Dataset) -> Vec<(String, Vec<u32>, u64)> {
    let mut found = load_all_indices(dataset)
        .await
        .unwrap()
        .iter()
        .map(|idx| {
            (
                idx.name.clone(),
                idx.fragment_bitmap
                    .as_ref()
                    .map(|bitmap| bitmap.iter().collect())
                    .unwrap_or_default(),
                idx.dataset_version,
            )
        })
        .collect::<Vec<_>>();
    found.sort();
    found
}

/// The same staged rewrite results, committed by `commit_compaction` on one copy of the table and
/// by `prepare_compaction_commit` + `CommitBuilder` on another, leave the same table. The btree
/// index makes the eager remap (and its fragment-id reservation) run on both.
#[tokio::test]
async fn prepare_compaction_matches_commit_compaction() {
    let source = TempStrDir::default();
    let a = TempStrDir::default();
    let b = TempStrDir::default();
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset(
            source.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(8),
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["i"],
            IndexType::Scalar,
            Some("i_idx".into()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let options = CompactionOptions {
        target_rows_per_fragment: 16,
        ..Default::default()
    };
    let completed = execute_compaction_plan(&dataset, &options).await;
    assert!(!completed.is_empty());
    copy_dir_all(
        std::path::Path::new(source.as_str()),
        std::path::Path::new(a.as_str()),
    )
    .unwrap();
    copy_dir_all(
        std::path::Path::new(source.as_str()),
        std::path::Path::new(b.as_str()),
    )
    .unwrap();
    let remap = || Arc::new(DatasetIndexRemapperOptions::default());

    let mut by_commit = Dataset::open(a.as_str()).await.unwrap();
    let metrics = commit_compaction(&mut by_commit, completed.clone(), remap(), &options)
        .await
        .unwrap();
    let by_commit = Dataset::open(a.as_str()).await.unwrap();

    let mut handle = Dataset::open(b.as_str()).await.unwrap();
    let prepared = prepare_compaction_commit(&mut handle, completed, remap(), &options)
        .await
        .unwrap()
        .expect("tasks to commit");
    assert_eq!(prepared.metrics, metrics);
    assert!(matches!(
        prepared.transaction.operation,
        Operation::Rewrite { .. }
    ));
    // The reservation moved the tip past `handle`; the commit rebases over it, as `apply_commit` does.
    let by_prepare = CommitBuilder::new(Arc::new(handle))
        .execute(prepared.transaction)
        .await
        .unwrap();

    assert_eq!(by_commit.manifest.version, by_prepare.manifest.version);
    assert_eq!(
        by_commit.fragments().as_ref(),
        by_prepare.fragments().as_ref()
    );
    assert_eq!(
        sorted_indices(&by_commit).await,
        sorted_indices(&by_prepare).await
    );
    assert_eq!(rows(&by_commit).await, rows(&by_prepare).await);
    assert!(
        prepare_compaction_commit(
            &mut Dataset::open(b.as_str()).await.unwrap(),
            vec![],
            remap(),
            &options
        )
        .await
        .unwrap()
        .is_none()
    );
}

async fn staged_table(dir: &TempStrDir, indexed: bool) -> (Vec<RewriteResult>, CompactionOptions) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(8),
        )
        .await
        .unwrap();
    if indexed {
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("i_idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let options = CompactionOptions {
        target_rows_per_fragment: 16,
        ..Default::default()
    };
    let completed = execute_compaction_plan(&dataset, &options).await;
    assert!(!completed.is_empty());
    (completed, options)
}

/// The caller-owned flow: plan the reservation, commit it, prepare from it. Returns the handle at
/// the reservation and the `Rewrite` transaction; nothing but the reservation is committed.
async fn reserve_and_prepare(
    uri: &str,
    completed: Vec<RewriteResult>,
    options: &CompactionOptions,
) -> (Arc<Dataset>, Transaction) {
    let handle = Dataset::open(uri).await.unwrap();
    let plan = plan_compaction_reservation(&handle, &completed, options).expect("ids needed");
    let reserved = CommitBuilder::new(Arc::new(handle))
        .with_strict_read_version()
        .execute(plan)
        .await
        .unwrap();
    let reservation = CompactionReservation::from_committed(&reserved)
        .await
        .unwrap();
    let mut at_reserved = reserved;
    let prepared = prepare_compaction_commit_reserved(
        &mut at_reserved,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        options,
        Some(reservation),
    )
    .await
    .unwrap()
    .expect("tasks to commit");
    // The prepare wrote no Lance version of its own.
    assert_eq!(
        Dataset::open(uri).await.unwrap().manifest.version,
        reservation_version(&at_reserved)
    );
    (Arc::new(at_reserved), prepared.transaction)
}

fn reservation_version(dataset: &Dataset) -> u64 {
    dataset.manifest.version
}

/// The caller-owned flow leaves the same table as `commit_compaction`, with and without an index.
async fn reserved_matches_commit_compaction(indexed: bool) {
    let source = TempStrDir::default();
    let a = TempStrDir::default();
    let b = TempStrDir::default();
    let (completed, options) = staged_table(&source, indexed).await;
    copy_dir_all(
        std::path::Path::new(source.as_str()),
        std::path::Path::new(a.as_str()),
    )
    .unwrap();
    copy_dir_all(
        std::path::Path::new(source.as_str()),
        std::path::Path::new(b.as_str()),
    )
    .unwrap();

    let mut handle = Dataset::open(a.as_str()).await.unwrap();
    commit_compaction(
        &mut handle,
        completed.clone(),
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();
    let by_commit = Dataset::open(a.as_str()).await.unwrap();

    let (at_reserved, transaction) = reserve_and_prepare(b.as_str(), completed, &options).await;
    let tip = at_reserved.manifest.version;
    let by_prepare = CommitBuilder::new(at_reserved)
        .with_expected_tip(tip)
        .execute(transaction)
        .await
        .unwrap();

    assert_eq!(by_commit.manifest.version, by_prepare.manifest.version);
    assert_eq!(
        by_commit.fragments().as_ref(),
        by_prepare.fragments().as_ref()
    );
    assert_eq!(
        sorted_indices(&by_commit).await,
        sorted_indices(&by_prepare).await
    );
    assert_eq!(rows(&by_commit).await, rows(&by_prepare).await);
}

#[tokio::test]
async fn prepare_compaction_reserved_matches_commit_compaction() {
    Box::pin(reserved_matches_commit_compaction(true)).await;
}

#[tokio::test]
async fn prepare_compaction_reserved_plain_table_matches_commit_compaction() {
    Box::pin(reserved_matches_commit_compaction(false)).await;
}

/// The strict commit (`with_expected_tip` at the reservation) refuses any commit that moved the
/// tip after the reservation, a compatible append included, and writes nothing. Without the
/// strict mode Lance rebases the same transaction over the append, as before.
#[tokio::test]
async fn prepare_compaction_reserved_strict_commit_refuses_a_moved_tip() {
    let source = TempStrDir::default();
    let appended = TempStrDir::default();
    let deleted = TempStrDir::default();
    let (completed, options) = staged_table(&source, false).await;
    copy_dir_all(
        std::path::Path::new(source.as_str()),
        std::path::Path::new(appended.as_str()),
    )
    .unwrap();
    copy_dir_all(
        std::path::Path::new(source.as_str()),
        std::path::Path::new(deleted.as_str()),
    )
    .unwrap();
    let is_retryable =
        |err: &lance_core::Error| matches!(err, lance_core::Error::RetryableCommitConflict { .. });

    let (at_reserved, transaction) =
        reserve_and_prepare(appended.as_str(), completed.clone(), &options).await;
    let tip = at_reserved.manifest.version;
    let batch = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_batch_rows(lance_datagen::RowCount::from(8))
        .unwrap();
    let mut other = Dataset::open(appended.as_str()).await.unwrap();
    other
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let refused = CommitBuilder::new(at_reserved.clone())
        .with_expected_tip(tip)
        .execute(transaction.clone())
        .await
        .unwrap_err();
    assert!(is_retryable(&refused), "{refused}");
    assert_eq!(
        Dataset::open(appended.as_str())
            .await
            .unwrap()
            .manifest
            .version,
        other.manifest.version
    );
    let landed = CommitBuilder::new(at_reserved)
        .with_max_retries(0)
        .execute(transaction)
        .await
        .unwrap();
    assert_eq!(landed.manifest.version, other.manifest.version + 1);
    assert_eq!(landed.count_rows(None).await.unwrap(), 40);

    let (at_reserved, transaction) =
        reserve_and_prepare(deleted.as_str(), completed, &options).await;
    let tip = at_reserved.manifest.version;
    let mut other = Dataset::open(deleted.as_str()).await.unwrap();
    other.delete("i < 4").await.unwrap();
    let refused = CommitBuilder::new(at_reserved)
        .with_expected_tip(tip)
        .execute(transaction)
        .await
        .unwrap_err();
    assert!(is_retryable(&refused), "{refused}");
    assert_eq!(
        Dataset::open(deleted.as_str())
            .await
            .unwrap()
            .manifest
            .version,
        other.manifest.version
    );
}

/// Results that need fragment ids are refused without a reservation, and nothing is planned for
/// no results.
#[tokio::test]
async fn prepare_compaction_reserved_without_a_reservation_is_refused() {
    let dir = TempStrDir::default();
    let (completed, options) = staged_table(&dir, false).await;
    let mut handle = Dataset::open(dir.as_str()).await.unwrap();
    assert!(plan_compaction_reservation(&handle, &[], &options).is_none());
    let err = prepare_compaction_commit_reserved(
        &mut handle,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
        None,
    )
    .await;
    assert!(err.is_err());
    assert_eq!(
        Dataset::open(dir.as_str()).await.unwrap().manifest.version,
        1
    );
}
