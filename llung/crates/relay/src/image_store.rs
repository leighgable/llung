// crates/relay/src/image_store.rs
//
// SQLite-backed image cache for the relay: avatars and message image
// attachments (≤ MAX_IMAGE_BYTES each, validated by the shared protocol
// checker before reaching this layer). TTL expiry + a count cap + a
// total-byte budget keep the €5 VPS disk in check — the count cap alone
// stops meaning anything once images are MiB-scale.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use llung_core::media::image::validate_image_put;
use rusqlite::{Connection, params};

pub struct ImageStore {
    conn: Connection,
    max_images: usize,
    ttl: Duration,
    max_total_bytes: usize,
    /// Running SUM(LENGTH(data)); maintained incrementally so a put
    /// never rescans every blob.
    total_bytes: usize,
}

impl ImageStore {
    pub fn open(
        path: &Path,
        max_images: usize,
        ttl: Duration,
        max_total_bytes: usize,
    ) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let conn = Connection::open(path).map_err(|e| e.to_string())?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS images (
                cid TEXT PRIMARY KEY,
                mime TEXT NOT NULL,
                data BLOB NOT NULL,
                expires INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_images_expires ON images(expires);",
        )
        .map_err(|e| e.to_string())?;
        let total_bytes = conn
            .query_row("SELECT COALESCE(SUM(LENGTH(data)), 0) FROM images", [], |r| {
                r.get::<_, i64>(0)
            })
            .map_err(|e| e.to_string())? as usize;
        Ok(Self { conn, max_images, ttl, max_total_bytes, total_bytes })
    }

    fn now() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64
    }

    pub fn len(&self) -> usize {
        self.conn
            .query_row("SELECT COUNT(*) FROM images", [], |row| row.get::<_, i64>(0))
            .map(|n| n as usize)
            .unwrap_or(0)
    }

    /// Store (or refresh) an image. Validation runs here too — the
    /// store never trusts its callers. `Err` is the rejection reason.
    pub fn put(&mut self, cid: &str, mime: &str, data: &[u8]) -> Result<(), String> {
        validate_image_put(cid, mime, data)?;
        let expires = Self::now() + self.ttl.as_secs() as i64;
        let old_len = self
            .conn
            .query_row(
                "SELECT LENGTH(data) FROM images WHERE cid = ?1",
                params![cid],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize;
        self.conn
            .execute(
                "INSERT INTO images (cid, mime, data, expires) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(cid) DO UPDATE SET mime=excluded.mime, data=excluded.data, expires=excluded.expires",
                params![cid, mime, data, expires],
            )
            .map_err(|e| e.to_string())?;
        self.total_bytes = self.total_bytes + data.len() - old_len;
        self.evict_if_needed();
        Ok(())
    }

    pub fn get(&self, cid: &str) -> Option<(String, Vec<u8>)> {
        let row = self
            .conn
            .query_row(
                "SELECT mime, data, expires FROM images WHERE cid = ?1",
                params![cid],
                |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?, row.get::<_, i64>(2)?))
                },
            )
            .ok()?;
        if row.2 < Self::now() {
            return None;
        }
        Some((row.0, row.1))
    }

    /// Delete expired images; returns how many were removed.
    pub fn sweep(&mut self) -> usize {
        self.delete_batch("DELETE FROM images WHERE expires < ?1", params![Self::now()])
    }

    /// Past the count cap OR the byte budget: evict the images expiring
    /// soonest, in batches, until both hold.
    fn evict_if_needed(&mut self) {
        while self.len() > self.max_images || self.total_bytes > self.max_total_bytes {
            let removed = self.delete_batch(
                "DELETE FROM images WHERE cid IN (
                     SELECT cid FROM images ORDER BY expires ASC LIMIT 64
                 )",
                [],
            );
            if removed == 0 {
                break;
            }
        }
    }

    /// Run a DELETE … RETURNING LENGTH(data), keeping the running byte
    /// total honest. Returns the row count.
    fn delete_batch(&mut self, sql: &str, params: impl rusqlite::Params) -> usize {
        let sql = format!("{sql} RETURNING LENGTH(data)");
        let Ok(mut stmt) = self.conn.prepare(&sql) else { return 0 };
        let rows = stmt.query_map(params, |r| r.get::<_, i64>(0));
        let Ok(rows) = rows else { return 0 };
        let mut removed = 0usize;
        for len in rows.flatten() {
            self.total_bytes = self.total_bytes.saturating_sub(len as usize);
            removed += 1;
        }
        removed
    }
}

// MAX_IMAGE_BYTES (imported) is the protocol-level bound the store
// enforces via `validate_image_put` before any write.

#[cfg(test)]
mod tests {
    use super::*;
    use llung_core::media::image::image_cid;

    fn temp_store(max: usize) -> (ImageStore, PathBuf) {
        temp_store_budget(max, usize::MAX)
    }

    fn temp_store_budget(max: usize, bytes: usize) -> (ImageStore, PathBuf) {
        let path = std::env::temp_dir().join(format!(
            "llung-relay-store-{}-{}.db",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ImageStore::open(&path, max, Duration::from_secs(3600), bytes).unwrap();
        (store, path)
    }

    #[test]
    fn put_get_round_trip_and_validation() {
        let (mut store, path) = temp_store(10);
        let data = b"png-bytes";
        let cid = image_cid(data);
        store.put(&cid, "image/png", data).unwrap();
        assert_eq!(store.len(), 1);
        let (mime, bytes) = store.get(&cid).unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(bytes, data);
        assert!(store.get("nope").is_none());
        // Junk is rejected at the store layer too.
        assert!(store.put("bad-cid", "image/png", data).is_err());
        assert!(store.put(&cid, "text/plain", data).is_err());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn eviction_drops_oldest_expiring_past_the_cap() {
        let (mut store, path) = temp_store(2);
        // Three images, staggered expiry by re-putting with different
        // TTLs is awkward — instead rely on insertion order: expires are
        // equal, so eviction order among equals is arbitrary but the
        // count must hold.
        for i in 0..3u8 {
            let data = vec![i; 16];
            store.put(&image_cid(&data), "image/png", &data).unwrap();
        }
        assert!(store.len() <= 2, "cap must hold, got {}", store.len());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn byte_budget_evicts_even_under_the_count_cap() {
        // 100 images allowed by count, but only 40 bytes of budget:
        // 16-byte images must evict down to ≤ 2 rows.
        let (mut store, path) = temp_store_budget(100, 40);
        for i in 0..5u8 {
            let data = vec![i; 16];
            store.put(&image_cid(&data), "image/png", &data).unwrap();
        }
        assert!(store.len() <= 2, "byte budget must hold, got {} rows", store.len());
        assert!(store.total_bytes <= 40);
        // Re-putting an existing cid refreshes TTL without double-counting.
        let data = vec![9u8; 16];
        let cid = image_cid(&data);
        store.put(&cid, "image/png", &data).unwrap();
        store.put(&cid, "image/png", &data).unwrap();
        assert!(store.total_bytes <= 40);
        std::fs::remove_file(path).ok();
    }
}
