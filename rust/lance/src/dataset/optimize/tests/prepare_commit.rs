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
    copy_dir_all(source.std_path(), a.std_path()).unwrap();
    copy_dir_all(source.std_path(), b.std_path()).unwrap();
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

/// A prepared rewrite is not rebased behind the caller's back: committed from a handle that is
/// behind the tip with no retries it is refused, with retries it lands next to the append.
#[tokio::test]
async fn prepare_compaction_is_refused_at_a_moved_tip_with_zero_retries() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset(uri, FragmentCount::from(4), FragmentRowCount::from(8))
        .await
        .unwrap();
    let options = CompactionOptions {
        target_rows_per_fragment: 16,
        ..Default::default()
    };
    let completed = execute_compaction_plan(&dataset, &options).await;
    let mut handle = Dataset::open(uri).await.unwrap();
    let prepared = prepare_compaction_commit(
        &mut handle,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap()
    .expect("tasks to commit");
    assert_eq!(handle.manifest.version, 1);

    // Another writer moves the tip with a commit that does not conflict with the rewrite.
    let batch = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_batch_rows(lance_datagen::RowCount::from(8))
        .unwrap();
    let mut other = Dataset::open(uri).await.unwrap();
    other
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(other.manifest.version, 2);

    let stale = Arc::new(handle);
    let refused = CommitBuilder::new(stale.clone())
        .with_max_retries(0)
        .execute(prepared.transaction.clone())
        .await;
    assert!(refused.is_err());
    assert_eq!(Dataset::open(uri).await.unwrap().manifest.version, 2);

    let landed = CommitBuilder::new(stale)
        .execute(prepared.transaction)
        .await
        .unwrap();
    assert_eq!(landed.manifest.version, 3);
    assert_eq!(landed.count_rows(None).await.unwrap(), 40);
}
