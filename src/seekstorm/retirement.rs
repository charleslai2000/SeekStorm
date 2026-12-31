use crate::index::Index;
use std::collections::BTreeMap;
use std::io::{self, Seek, SeekFrom, Write};

impl Index {
    /// Retire committed global document IDs and return the number newly deleted.
    /// Duplicate IDs and previously deleted IDs are ignored. The caller must
    /// serialize document lookup against index replacement. A failed append
    /// is rolled back before returning. If rollback itself fails, stop using
    /// the index. Flush does not provide crash atomicity or power-loss safety.
    pub async fn try_delete_documents(&self, ids: &[usize]) -> io::Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        if self.shard_number == 0 || self.shard_number != self.shard_vec.len() {
            return Err(io::Error::other("invalid shard layout"));
        }
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for &id in ids {
            groups
                .entry(id % self.shard_number)
                .or_default()
                .push(id / self.shard_number);
        }

        // Lock in shard order. Finish all awaits and validate every ID before
        // the first append so cancellation cannot strand a partial batch.
        let mut pending = Vec::with_capacity(groups.len());
        for (shard_id, mut local) in groups {
            let mut shard = self.shard_vec[shard_id].write().await;
            local.sort_unstable();
            local.dedup();
            if local
                .last()
                .is_some_and(|&id| id >= shard.committed_doc_count)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unknown committed document",
                ));
            }
            local.retain(|id| !shard.delete_hashset.contains(id));
            if local.is_empty() {
                continue;
            }
            let start = shard.delete_file.seek(SeekFrom::End(0))?;
            if start % 8 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incomplete deletion record",
                ));
            }
            let bytes = local
                .iter()
                .flat_map(|&id| (id as u64).to_le_bytes())
                .collect::<Vec<_>>();
            pending.push((shard, start, local, bytes));
        }
        for i in 0..pending.len() {
            let (shard, _, _, bytes) = &mut pending[i];
            let file = &mut shard.delete_file;
            let result = file.write_all(bytes).and_then(|()| file.flush());
            if let Err(error) = result {
                // write_all can fail after a complete ID and part of the next.
                // Restore earlier shards too, even if one rollback fails.
                let mut rollback = None;
                for (shard, start, _, _) in &mut pending[..=i] {
                    let file = &mut shard.delete_file;
                    if let Err(err) = file
                        .set_len(*start)
                        .and_then(|()| file.seek(SeekFrom::Start(*start)))
                    {
                        rollback.get_or_insert(err);
                    }
                }
                if let Some(err) = rollback {
                    return Err(io::Error::other(format!(
                        "delete log append failed: {error}, rollback failed: {err}"
                    )));
                }
                return Err(error);
            }
        }
        let mut count = 0;
        for (mut shard, _, local, _) in pending {
            count += local.len();
            shard.delete_hashset.extend(local);
        }
        Ok(count)
    }
}
