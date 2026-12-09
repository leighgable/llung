use crate::identity::{
    being::{Being, BeingKind, BeingStatus},
    crypto::decrypt_with_secret_key,
    machine::MachineIdentity,
};
use crate::network::message::ChatMessage;
use crate::storage::dag::ChatDag;
use crate::storage::schema;
// use crypto_box::Nonce;
use libp2p::{PeerId, identity::Keypair};
// use rand_core::os_rng;
use rand::rngs::SysRng;
use rand_core::UnwrapErr;
use rusqlite::{Connection, OptionalExtension, Result, params};
use std::{
    error::Error,
    time::{SystemTime, UNIX_EPOCH},
};
use x25519_dalek::{self, PublicKey, StaticSecret};
pub struct Database {
    conn: Connection,
}

impl Database {
    pub fn new(db_path: &str) -> Result<(Self, MachineIdentity), Box<dyn Error>> {
        let mut conn: Connection = Connection::open(db_path)?;

        let tx = conn.transaction()?;

        schema::run_migrations(&tx)?;

        let machine: MachineIdentity = Self::get_or_create_machine_identity(&tx)?;

        tx.commit()?;

        Ok((Self { conn }, machine))
    }

    pub fn create_machine(&self, device_name: &str) -> Result<MachineIdentity, Box<dyn Error>> {
        let keypair = Keypair::generate_ed25519();
        let peer_id = keypair.public().to_peer_id();
        let secret = keypair.to_protobuf_encoding()?;

        self.conn.execute(
            "INSERT INTO machines (peer_id, being_id, machine_name, secret_key)
            VALUES (?1, NULL, ?2, ?3)",
            (&peer_id.to_base58(), device_name, &secret),
        )?;

        Ok(MachineIdentity {
            keypair,
            peer_id,
            device_name: device_name.to_string(),
            being_id: String::new(), // filled later
        })
    }

    pub fn create_being_for_machine(
        &self,
        peer_id: &str,
        human_name: &str,
        kind: BeingKind,
    ) -> Result<Being, Box<dyn Error>> {
        let mut rng = UnwrapErr(SysRng);
        let keypair = Keypair::generate_ed25519();
        let being_id = keypair.public().to_peer_id().to_base58();
        let secret = keypair.to_protobuf_encoding()?;
        let enc_secret = StaticSecret::random_from_rng(&mut rng);
        let enc_public = PublicKey::from(&enc_secret);

        self.conn.execute(
            "INSERT INTO beings (being_id, human_name, kind, status, avatar_cid, secret_key, enc_secret_key, enc_public_key)
            VALUES (?1, ?2, ?3, ?4, NULL, ?5, ?6, ?7)",
            (
                &being_id,
                human_name,
                kind,
                BeingStatus::Available,
                &secret,
                &enc_secret.to_bytes().to_vec(),
                &enc_public.to_bytes().to_vec(),
            ),
        )?;

        self.conn.execute(
            "UPDATE machines SET being_id = ?1 WHERE peer_id = ?2",
            (&being_id, peer_id),
        )?;

        Ok(Being {
            being_id,
            human_name: human_name.to_string(),
            kind,
            status: BeingStatus::Available,
            avatar_cid: None,
        })
    }

    fn get_or_create_machine_identity(
        conn: &Connection,
    ) -> Result<MachineIdentity, Box<dyn Error>> {
        // Try to load an existing device keypair for this DB file
        let mut stmt = conn.prepare("SELECT peer_id, secret_key FROM machines LIMIT 1")?;
        if let Some(row) = stmt
            .query_map([], |row| {
                let peer_id: String = row.get(0)?;
                let secret: Vec<u8> = row.get(1)?;
                Ok((peer_id, secret))
            })?
            .next()
        {
            let (peer_id_str, secret) = row?;
            let keypair = Keypair::from_protobuf_encoding(&secret)?; // or ed25519 bytes
            let peer_id = keypair.public().to_peer_id();
            return Ok(MachineIdentity {
                keypair,
                peer_id,
                device_name: "default".into(), // or load from db
                being_id: String::new(),       // filled later by session.rs
            });
        }
        // Generate fresh device keypair
        let keypair = Keypair::generate_ed25519();
        let peer_id = keypair.public().to_peer_id();
        let secret = keypair
            .to_protobuf_encoding()
            .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?; // or ed25519 bytes
        conn.execute(
            &format!("INSERT INTO machines (peer_id, being_id, machine_name, secret_key) VALUES (?1, NULL, 'default', ?2)"),
            (&peer_id.to_base58(), &secret),
        )?;

        Ok(MachineIdentity {
            keypair,
            peer_id,
            device_name: "default".into(),
            being_id: String::new(),
        })
    }

    pub fn create_being(
        &self,
        human_name: &str,
        kind: BeingKind,
        avatar_cid: Option<&str>,
    ) -> Result<Being, Box<dyn Error>> {
        let mut rng = UnwrapErr(SysRng);
        let keypair: Keypair = Keypair::generate_ed25519();
        let being_id: String = keypair.public().to_peer_id().to_base58();
        let secret = keypair.to_protobuf_encoding()?;
        let enc_secret = StaticSecret::random_from_rng(&mut rng);
        let enc_public = PublicKey::from(&enc_secret);

        self.conn.execute(
            "INSERT INTO beings (being_id, human_name, kind, status, avatar_cid, secret_key, enc_secret_key, enc_public_key)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            (
                &being_id,
                human_name,
                kind,
                BeingStatus::Available,
                avatar_cid,
                &secret,
                &enc_secret.to_bytes().to_vec(),
                &enc_public.to_bytes().to_vec(),
            ),
        )?;
        self.conn.execute(
            "UPDATE machines SET being_id = ?1 WHERE being_id IS NULL",
            [&being_id],
        )?;

        Ok(Being {
            being_id,
            human_name: human_name.to_string(),
            kind,
            status: BeingStatus::Available,
            avatar_cid: avatar_cid.map(|s| s.to_string()),
        })
    }

    /// Loads existing user or returns None (caller must run registration flow).
    ///
    /// Resolve a network PeerId to the stable Being that owns it.
    pub fn get_being_by_peer_id(
        &self,
        peer_id: &PeerId,
    ) -> Result<Option<Being>, Box<dyn std::error::Error>> {
        let mut stmt = self.conn.prepare(
            "SELECT b.being_id, b.human_name, b.kind, b.status, b.avatar_cid
             FROM beings b
             JOIN machines d ON b.being_id = d.being_id
             WHERE d.peer_id = ?1",
        )?;

        let mut rows = stmt.query_map([&peer_id.to_base58()], |row| {
            Ok(Being {
                being_id: row.get(0)?,
                human_name: row.get(1)?,
                kind: row.get(2)?,
                status: row.get(3)?,
                avatar_cid: row.get(4)?,
            })
        })?;

        rows.next().transpose().map_err(|e| e.into())
    }

    /// The account's own (human) being id — the owner. Plan C1 seeds an
    /// agent's allowlist with it. Filters on `kind = 'human'` rather than
    /// taking `load_being`'s first row, because every locally spawned
    /// agent is also a row in `beings`.
    /// The being's ed25519 keypair (from `beings.secret_key`), if this
    /// device holds it. Only the founding device does (key custody, plan
    /// C2); paired devices have no being secret and get `None`.
    pub fn load_being_keypair(&self, being_id: &str) -> Result<Option<Keypair>> {
        let row: Option<Vec<u8>> = self.conn.query_row(
            "SELECT secret_key FROM beings WHERE being_id = ?1",
            params![being_id], |r| r.get::<_, Vec<u8>>(0),
        ).optional()?;
        Ok(row.and_then(|b| Keypair::from_protobuf_encoding(&b).ok()))
    }

    pub fn owner_being_id(&self) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT being_id FROM beings WHERE kind = 'human' ORDER BY rowid LIMIT 1",
                [],
                |row| row.get::<_, String>(0),
            )
            .optional()
    }

    pub fn load_being(&self) -> Result<Option<Being>, Box<dyn Error>> {
        let result = self.conn.query_row(
            "SELECT being_id, human_name, kind, status, avatar_cid FROM beings LIMIT 1",
            [], // no query parameters
            |row| {
                Ok(Being {
                    being_id: row.get(0)?,
                    human_name: row.get(1)?,
                    kind: row.get(2)?,
                    status: row.get(3)?,
                    avatar_cid: row.get(4)?,
                })
            },
        );

        match result {
            Ok(being) => Ok(Some(being)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(Box::new(e)),
        }
    }

    /// X25519 public key of the local human Being, published via presence
    /// so peers can encrypt direct messages (invites) to us.
    pub fn get_human_enc_public_key(&self) -> Result<Option<[u8; 32]>, Box<dyn std::error::Error>> {
        let mut stmt = self
            .conn
            .prepare("SELECT enc_public_key FROM beings WHERE kind = 'human' LIMIT 1")?;
        let result = stmt.query_row([], |row| row.get::<_, Vec<u8>>(0));

        match result {
            Ok(bytes) => {
                let key: [u8; 32] = bytes
                    .get(..32)
                    .and_then(|s| s.try_into().ok())
                    .ok_or("enc public key wrong length")?;
                Ok(Some(key))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(Box::new(e)),
        }
    }

    pub fn decrypt_with_identity_key(
        &self,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut stmt = self
            .conn
            .prepare("SELECT enc_secret_key FROM beings WHERE kind = 'human' LIMIT 1")?;
        let secret_key_bytes: Vec<u8> = stmt.query_row([], |row| row.get(0))?;

        let secret_key: [u8; 32] = secret_key_bytes[..32]
            .try_into()
            .map_err(|_| "secret key wrong length")?;

        decrypt_with_secret_key(&secret_key, ciphertext)
    }

    /// Called once during registration.
    pub fn create_being_identity(
        &self,
        name: &str,
        avatar_cid: Option<&str>,
    ) -> Result<Being, Box<dyn Error>> {
        let keypair = Keypair::generate_ed25519(); // master user key
        let being_id = keypair.public().to_peer_id().to_base58(); // reuse base58 for convenience
        let secret = keypair
            .to_protobuf_encoding()
            .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?; // or ed25519 bytes

        self.conn.execute(
            "INSERT INTO beings (being_id, human_name, kind, status, avatar_cid, secret_key)
             VALUES (?1, ?2, 'human', '{\"type\":\"available\"}', ?3, ?4)",
            (&being_id, name, &avatar_cid, &secret),
        )?;

        // Link the current device to this user
        self.conn.execute(
            "UPDATE machines SET being_id = ?1 WHERE being_id = ''",
            [&being_id],
        )?;

        Ok(Being {
            being_id,
            human_name: name.into(),
            kind: BeingKind::Human,
            status: BeingStatus::Available,
            avatar_cid: avatar_cid.map(|s| s.into()),
        })
    }

    /// Open an additional connection to an existing database.
    /// Useful for async tasks (e.g. the agent bridge), since a rusqlite
    /// Connection cannot be shared across threads.
    pub fn open(db_path: &str) -> Result<Self> {
        let conn = Connection::open(db_path)?;
        // Multiple connections share this file (e.g. the agent's main
        // handle and the compressor's durable memo store) and the
        // journal is rollback-mode, not WAL: without a busy timeout a
        // cross-connection read/write during a transaction fails
        // instantly with SQLITE_BUSY — and the memo callers discard
        // errors, so the durable memo silently stopped landing
        // exactly while the agent was busiest.
        conn.pragma_update(None, "busy_timeout", 5000)?;
        schema::run_migrations(&conn)?;
        Ok(Self { conn })
    }

    fn load_or_create_keypair(conn: &Connection, table: &str) -> Result<Keypair> {
        let mut stmt = conn.prepare(&format!("SELECT secret_bytes FROM {table} WHERE id = 1"))?;
        let mut rows = stmt.query([])?;

        if let Some(row) = rows.next()? {
            let secret_bytes: Vec<u8> = row.get(0)?;

            match Keypair::from_protobuf_encoding(&secret_bytes) {
                Ok(keypair) => Ok(keypair),
                Err(err) => {
                    tracing::info!("⚠️ WARNING: Invalid identity in {table}: {err}");
                    tracing::info!("⚠️ Generating new keypair and overwriting...");

                    let new_keypair = Keypair::generate_ed25519();
                    let new_bytes = new_keypair
                        .to_protobuf_encoding()
                        .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;

                    conn.execute(
                        &format!(
                            "INSERT OR REPLACE INTO {table} (id, secret_bytes) VALUES (1, ?1)"
                        ),
                        params![new_bytes],
                    )?;

                    Ok(new_keypair)
                }
            }
        } else {
            // First run: generate and persist fresh keypair
            let keypair = Keypair::generate_ed25519();
            let bytes = keypair
                .to_protobuf_encoding()
                .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;

            conn.execute(
                &format!("INSERT INTO {table} (id, secret_bytes) VALUES (1, ?1)"),
                params![bytes],
            )?;

            Ok(keypair)
        }
    }

    pub fn save_being(&self, being: &Being) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT INTO beings (being_id, human_name, kind, status, avatar_cid)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(being_id) DO UPDATE SET
                human_name = excluded.human_name,
                kind = excluded.kind,
                status = excluded.status,
                avatar_cid = excluded.avatar_cid",
            params![
                being.being_id,
                being.human_name,
                being.kind,
                being.status,
                being.avatar_cid
            ],
        )?;
        Ok(())
    }
    /// Fetches a Being by PeerId if it exists in SQLite
    pub fn get_being(&self, being_id: &str) -> Result<Option<Being>> {
        let mut stmt = self.conn.prepare(
            "SELECT peer_id, human_name, kind, status, avatar_cid FROM beings WHERE being_id = ?1",
        )?;

        let mut rows = stmt.query(params![being_id])?;

        if let Some(row) = rows.next()? {
            let being_id: String = row.get(0)?;
            let human_name: String = row.get(1)?;
            let kind: BeingKind = row.get(2)?;
            let status: BeingStatus = row.get(3)?;
            let avatar_cid: Option<String> = row.get(4)?;

            Ok(Some(Being {
                being_id,
                human_name,
                kind,
                status,
                avatar_cid,
            }))
        } else {
            Ok(None)
        }
    }
    /// Persist a chat message. INSERT OR IGNORE dedupes redeliveries
    /// (e.g. both the UI task and the agent task saving the same gossip).
    pub fn save_message(&self, msg: &ChatMessage) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO messages (id, topic, parent_id, sender_id, sender_name, content, timestamp, kind)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                &msg.id,
                &msg.topic,
                &msg.parent_id,
                &msg.sender_id,
                &msg.sender_name,
                &msg.content,
                msg.timestamp as i64,
                &msg.kind,
            ],
        )?;
        Ok(())
    }

    /// The account's Aukora supervisor key seed, creating it on first
    /// use (i.e. at account setup). Persisting the seed means every
    /// agent spawned on this account signs grants with the SAME
    /// supervisor identity across restarts and devices.
    pub fn get_or_create_supervisor_seed(&self) -> Result<[u8; 32], Box<dyn std::error::Error>> {
        if let Some(seed) = self
            .conn
            .query_row("SELECT seed_bytes FROM aukora_supervisor WHERE id = 1", [], |row| {
                row.get::<_, Vec<u8>>(0)
            })
            .optional()?
        {
            return seed
                .try_into()
                .map_err(|_| "aukora_supervisor seed is not 32 bytes".into());
        }
        let mut rng = UnwrapErr(SysRng);
        let seed = StaticSecret::random_from_rng(&mut rng).to_bytes();
        self.conn.execute(
            "INSERT INTO aukora_supervisor (id, seed_bytes) VALUES (1, ?1)",
            [&seed.to_vec()],
        )?;
        Ok(seed)
    }

    // ── Aukora kernel state persistence ──
    //
    // The agent crate owns the KernelState type; the DB stores the raw
    // pieces (merkle root, nonce counter, consumed nonces, pinned key
    // pins) keyed by agent being-id, so anti-replay and the receipt
    // chain survive process restarts.

    /// Upsert the per-agent kernel row: current history merkle root and
    /// the monotonic nonce allocation counter.
    pub fn kernel_save_snapshot(
        &self,
        agent_id: &str,
        history_root: &[u8; 32],
        next_nonce: u64,
    ) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT INTO kernel_state (agent_id, history_root, next_nonce)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(agent_id) DO UPDATE SET
                 history_root = excluded.history_root,
                 next_nonce = excluded.next_nonce",
            params![agent_id, history_root.as_slice(), next_nonce as i64],
        )?;
        Ok(())
    }

    /// Load the persisted (history_root, next_nonce), if any.
    pub fn kernel_load_snapshot(
        &self,
        agent_id: &str,
    ) -> rusqlite::Result<Option<([u8; 32], u64)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT history_root, next_nonce FROM kernel_state WHERE agent_id = ?1")?;
        let row = stmt
            .query_map([agent_id], |row| {
                let root: Vec<u8> = row.get(0)?;
                let next_nonce: i64 = row.get(1)?;
                Ok((root, next_nonce))
            })?
            .next();
        match row {
            Some(Ok((root, next_nonce))) => {
                let root: [u8; 32] = root.try_into().unwrap_or([0u8; 32]);
                Ok(Some((root, next_nonce.max(0) as u64)))
            }
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }

    /// Record a consumed anti-replay nonce (idempotent).
    pub fn kernel_record_nonce(
        &self,
        agent_id: &str,
        nonce: u64,
    ) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO kernel_nonces (agent_id, nonce) VALUES (?1, ?2)",
            params![agent_id, nonce as i64],
        )?;
        Ok(())
    }

    /// All consumed nonces for an agent (empty for a fresh agent).
    pub fn kernel_consumed_nonces(&self, agent_id: &str) -> rusqlite::Result<Vec<u64>> {
        let mut stmt = self
            .conn
            .prepare("SELECT nonce FROM kernel_nonces WHERE agent_id = ?1")?;
        let rows = stmt.query_map([agent_id], |row| row.get::<_, i64>(0))?;
        rows.map(|r| r.map(|n: i64| n.max(0) as u64)).collect()
    }

    /// Pin a supervisor public key for an agent (idempotent).
    pub fn kernel_add_pinned_key(
        &self,
        agent_id: &str,
        key_pin: &[u8; 32],
    ) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO kernel_pinned_keys (agent_id, key_pin) VALUES (?1, ?2)",
            params![agent_id, key_pin.as_slice()],
        )?;
        Ok(())
    }

    /// Add a standing grant rule (idempotent on the PK).
    pub fn kernel_add_standing(
        &self,
        agent_id: &str,
        effect: &str,
        authorized_by: &[u8; 32],
    ) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO kernel_standing (agent_id, effect, authorized_by)
             VALUES (?1, ?2, ?3)",
            params![agent_id, effect, authorized_by.as_slice()],
        )?;
        Ok(())
    }

    /// Delete ALL standing grant rules for an agent (save syncs by
    /// clearing then re-inserting the kernel's current rules, so
    /// revocations survive a restart).
    pub fn kernel_clear_standing(&self, agent_id: &str) -> rusqlite::Result<()> {
        self.conn.execute(
            "DELETE FROM kernel_standing WHERE agent_id = ?1",
            params![agent_id],
        )?;
        Ok(())
    }

    /// Remove a standing grant rule; true when a row was deleted.
    pub fn kernel_remove_standing(
        &self,
        agent_id: &str,
        effect: &str,
    ) -> rusqlite::Result<bool> {
        let n = self.conn.execute(
            "DELETE FROM kernel_standing WHERE agent_id = ?1 AND effect = ?2",
            params![agent_id, effect],
        )?;
        Ok(n > 0)
    }

    /// All standing grant rules for an agent: (effect, authorized_by).
    pub fn kernel_standing(&self, agent_id: &str) -> rusqlite::Result<Vec<(String, [u8; 32])>> {
        let mut stmt = self
            .conn
            .prepare("SELECT effect, authorized_by FROM kernel_standing WHERE agent_id = ?1")?;
        let rows = stmt.query_map([agent_id], |row| {
            let effect: String = row.get(0)?;
            let pin: Vec<u8> = row.get(1)?;
            Ok((effect, pin))
        })?;
        rows.map(|r| {
            r.and_then(|(effect, pin)| {
                let pin: [u8; 32] = pin
                    .try_into()
                    .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(0, 0))?;
                Ok((effect, pin))
            })
        })
        .collect()
    }

    /// All pinned supervisor key pins for an agent.
    pub fn kernel_pinned_keys(&self, agent_id: &str) -> rusqlite::Result<Vec<[u8; 32]>> {
        let mut stmt = self
            .conn
            .prepare("SELECT key_pin FROM kernel_pinned_keys WHERE agent_id = ?1")?;
        let rows = stmt.query_map([agent_id], |row| row.get::<_, Vec<u8>>(0))?;
        rows.map(|r| {
            r.and_then(|bytes: Vec<u8>| {
                bytes
                    .try_into()
                    .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(0, 0))
            })
        })
        .collect()
    }

    pub fn load_dag(&self) -> Result<ChatDag, Box<dyn std::error::Error>> {
        let messages = self.load_all_messages()?;
        Ok(ChatDag::build_from_flat_list(messages))
    }

    pub fn save_message_with_root(
        &self,
        msg: &ChatMessage,
    ) -> Result<[u8; 32], Box<dyn std::error::Error>> {
        self.save_message(msg)?;
        let dag = self.load_dag()?;
        Ok(dag.epoch_root())
    }

    pub fn load_all_messages(&self) -> Result<Vec<ChatMessage>, Box<dyn std::error::Error>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, topic, parent_id, sender_id, sender_name, content, timestamp, kind
             FROM messages ORDER BY timestamp ASC"
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(ChatMessage {
                id: row.get(0)?,
                topic: row.get(1)?,
                parent_id: row.get(2)?,
                sender_id: row.get(3)?,
                sender_name: row.get(4)?,
                content: row.get(5)?,
                // The attachment is not its own column: Media-kind
                // payloads round-trip via `kind`, and `image_attachment`
                // falls back to them after a reload.
                attachment: None,
                timestamp: row.get::<_, i64>(6)? as u64,
                kind: row.get(7)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.into())
    }

    /// All messages for a topic, oldest first — feed into
    /// `ChatTree::build_from_flat_list`.
    pub fn load_messages_for_topic(
        &self,
        topic: &str,
    ) -> Result<Vec<ChatMessage>, Box<dyn std::error::Error>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, topic, parent_id, sender_id, sender_name, content, timestamp, kind
             FROM messages WHERE topic = ?1 ORDER BY timestamp ASC",
        )?;
        let rows = stmt.query_map([topic], |row| {
            Ok(ChatMessage {
                id: row.get(0)?,
                topic: row.get(1)?,
                parent_id: row.get(2)?,
                sender_id: row.get(3)?,
                sender_name: row.get(4)?,
                content: row.get(5)?,
                // The attachment is not its own column: Media-kind
                // payloads round-trip via `kind`, and `image_attachment`
                // falls back to them after a reload.
                attachment: None,
                timestamp: row.get::<_, i64>(6)? as u64,
                kind: row.get(7)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.into())
    }

    /// The path from a message up to its root (i.e. one branch of the
    /// conversation), oldest first.
    pub fn get_branch(&self, message_id: &str) -> Result<Vec<ChatMessage>> {
        let mut stmt = self.conn.prepare(schema::BRANCH_SELECT)?;
        let rows = stmt.query_map(params![message_id], Self::row_to_message)?;
        rows.collect()
    }

    fn row_to_message(row: &rusqlite::Row<'_>) -> rusqlite::Result<ChatMessage> {
        Ok(ChatMessage {
            id: row.get(0)?,
            topic: row.get(1)?,
            sender_id: row.get(2)?,
            sender_name: row.get(3)?,
            parent_id: row.get(4)?,
            content: row.get(5)?,
            // See load_all_messages: attachments reload via the kind column.
            attachment: None,
            timestamp: row.get::<_, i64>(6)? as u64,
            kind: row.get(7)?,
        })
    }

    pub fn list_topics(&self) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT topic FROM messages ORDER BY topic")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.into())
    }

    pub fn get_or_create_keypair(&self) -> rusqlite::Result<libp2p::identity::Keypair> {
        Self::load_or_create_keypair(&self.conn, "node_identity")
    }

    /// Identity keypair for the LLM agent Being, giving it its own
    /// PeerId (and thus its own gossipsub identity) distinct from the
    /// human operator's node.
    pub fn get_or_create_agent_keypair(&self) -> rusqlite::Result<libp2p::identity::Keypair> {
        Self::load_or_create_keypair(&self.conn, "agent_identity")
    }
    pub fn save_avatar_cache(&self, cid: &str, bytes: &[u8]) -> Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;

        self.conn.execute(
            "INSERT INTO avatar_cache (cid, image_bytes, created_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(cid) DO NOTHING",
            params![cid, bytes, now],
        )?;
        Ok(())
    }

    pub fn get_avatar_cache(
        &self,
        cid: &str,
    ) -> Result<Option<Vec<u8>>, Box<dyn std::error::Error>> {
        let mut stmt = self
            .conn
            .prepare("SELECT image_bytes FROM avatar_cache WHERE cid = ?1")?;
        let mut rows = stmt.query_map([cid], |row| row.get::<_, Vec<u8>>(0))?;
        Ok(rows.next().transpose()?)
    }

    /// One message by id.
    pub fn get_message(&self, id: &str) -> Result<Option<ChatMessage>> {
        self.conn
            .query_row(
                "SELECT id, topic, parent_id, sender_id, sender_name, content, timestamp, kind
                 FROM messages WHERE id = ?1",
                [id],
                |row| {
                    Ok(ChatMessage {
                        id: row.get(0)?,
                        topic: row.get(1)?,
                        parent_id: row.get(2)?,
                        sender_id: row.get(3)?,
                        sender_name: row.get(4)?,
                        content: row.get(5)?,
                        attachment: None,
                        timestamp: row.get::<_, i64>(6)? as u64,
                        kind: row.get(7)?,
                    })
                },
            )
            .optional()
    }

    // ── agent watches ──

    pub fn watch_save(&self, agent_id: &str, watch_id: &str, spec: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO agent_watches (agent_id, watch_id, spec) VALUES (?1, ?2, ?3)
             ON CONFLICT(agent_id, watch_id) DO UPDATE SET spec = excluded.spec",
            params![agent_id, watch_id, spec],
        )?;
        Ok(())
    }

    pub fn watch_delete(&self, agent_id: &str, watch_id: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM agent_watches WHERE agent_id = ?1 AND watch_id = ?2",
            params![agent_id, watch_id],
        )?;
        Ok(())
    }

    /// Every watch spec of an agent.
    pub fn watch_load(&self, agent_id: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT spec FROM agent_watches WHERE agent_id = ?1 ORDER BY watch_id")?;
        let rows = stmt.query_map([agent_id], |row| row.get::<_, String>(0))?;
        rows.collect()
    }

    // ── agent inbox ──

    /// Queue an addressed message for an agent (idempotent).
    pub fn inbox_push(&self, agent_id: &str, message_id: &str, topic: &str, text: &str) -> Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        self.conn.execute(
            "INSERT OR IGNORE INTO agent_inbox (agent_id, message_id, topic, text, attempts, enqueued_at)
             VALUES (?1, ?2, ?3, ?4, 0, ?5)",
            params![agent_id, message_id, topic, text, now],
        )?;
        Ok(())
    }

    /// Record that a turn on this inbox item started.
    pub fn inbox_attempt(&self, agent_id: &str, message_id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE agent_inbox SET attempts = attempts + 1 WHERE agent_id = ?1 AND message_id = ?2",
            params![agent_id, message_id],
        )?;
        Ok(())
    }

    pub fn inbox_remove(&self, agent_id: &str, message_id: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM agent_inbox WHERE agent_id = ?1 AND message_id = ?2",
            params![agent_id, message_id],
        )?;
        Ok(())
    }

    /// Pending inbox items, oldest first: (message_id, topic, text, attempts).
    pub fn inbox_load(&self, agent_id: &str) -> Result<Vec<(String, String, String, u32)>> {
        let mut stmt = self.conn.prepare(
            "SELECT message_id, topic, text, attempts FROM agent_inbox
             WHERE agent_id = ?1 ORDER BY enqueued_at, rowid",
        )?;
        let rows = stmt.query_map([agent_id], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get::<_, i64>(3)? as u32))
        })?;
        rows.collect()
    }

    // ── agent spawns ──

    pub fn agent_spawn_save(&self, name: &str, being_id: &str, spec: &str) -> Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        self.conn.execute(
            "INSERT INTO agent_spawns (name, being_id, spec, updated_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(name) DO UPDATE SET being_id = excluded.being_id,
               spec = excluded.spec, updated_at = excluded.updated_at",
            params![name, being_id, spec, now],
        )?;
        Ok(())
    }

    /// Every remembered spawn: (name, being_id, spec).
    pub fn agent_spawn_load_all(&self) -> Result<Vec<(String, String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT name, being_id, spec FROM agent_spawns ORDER BY name")?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        rows.collect()
    }

    // ── device certificates (plan C2) ──

    /// Cache a verified device cert (call only after `DeviceCert::verify`
    /// succeeded). Upserts by machine.
    pub fn device_cert_save(&self, cert: &crate::identity::device::DeviceCert) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
        let json = serde_json::to_string(cert).map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
        self.conn.execute(
            "INSERT INTO device_certs (machine_peer_id, being_id, cert, verified_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(machine_peer_id) DO UPDATE SET being_id = excluded.being_id,
               cert = excluded.cert, verified_at = excluded.verified_at",
            params![cert.machine_peer_id(), cert.being_id(), json, now],
        )?;
        Ok(())
    }

    /// Record a verified revocation (call after `DeviceRevoke::verify`).
    pub fn device_revoke_save(&self, rev: &crate::identity::device::DeviceRevoke) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
        let json = serde_json::to_string(rev).map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
        self.conn.execute(
            "INSERT INTO device_revocations (machine_peer_id, being_id, revoke, revoked_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(machine_peer_id) DO UPDATE SET being_id = excluded.being_id,
               revoke = excluded.revoke, revoked_at = excluded.revoked_at",
            params![rev.machine_peer_id, rev.being_id, json, now],
        )?;
        Ok(())
    }

    pub fn device_is_revoked(&self, machine_peer_id: &str) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM device_revocations WHERE machine_peer_id = ?1",
            params![machine_peer_id], |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    /// The being a machine belongs to via a CACHED, still-valid,
    /// non-revoked certificate — the C2 mapping for remote devices the
    /// local `machines` table does not know. `now` is unix seconds.
    /// Returns None when there is no cert, it is expired, or revoked.
    /// Machine peer ids holding a valid, non-revoked cert for `being_id`
    /// (plan C6: the owner's verified devices to forward prompts to).
    /// `now` is unix seconds. Expired/revoked certs are excluded.
    pub fn certified_machines_for_being(&self, being_id: &str, now: i64) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT machine_peer_id, cert FROM device_certs WHERE being_id = ?1",
        )?;
        let rows = stmt.query_map(params![being_id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (machine, json) = row?;
            if self.device_is_revoked(&machine)? {
                continue;
            }
            if let Ok(cert) = serde_json::from_str::<crate::identity::device::DeviceCert>(&json) {
                if cert.verify(now).is_ok() {
                    out.push(machine);
                }
            }
        }
        Ok(out)
    }

    pub fn verified_cert_being(&self, machine_peer_id: &str, now: i64) -> Result<Option<String>> {
        if self.device_is_revoked(machine_peer_id)? {
            return Ok(None);
        }
        let row: Option<String> = self.conn.query_row(
            "SELECT cert FROM device_certs WHERE machine_peer_id = ?1",
            params![machine_peer_id], |r| r.get::<_, String>(0),
        ).optional()?;
        let Some(json) = row else { return Ok(None) };
        let Ok(cert) = serde_json::from_str::<crate::identity::device::DeviceCert>(&json) else {
            return Ok(None);
        };
        if cert.verify(now).is_err() {
            return Ok(None);
        }
        Ok(Some(cert.being_id().to_string()))
    }

    // ── per-topic keys (plan C3) ──

    /// Store (or replace) a topic's symmetric key. A topic with a key is
    /// private; its gossipsub payloads are sealed.
    pub fn topic_key_save(&self, topic: &str, key: &[u8; 32]) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
        self.conn.execute(
            "INSERT INTO topic_keys (topic, key, created_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(topic) DO UPDATE SET key = excluded.key",
            params![topic, key.to_vec(), now],
        )?;
        Ok(())
    }

    pub fn topic_key_load(&self, topic: &str) -> Result<Option<[u8; 32]>> {
        let row: Option<Vec<u8>> = self.conn.query_row(
            "SELECT key FROM topic_keys WHERE topic = ?1",
            params![topic], |r| r.get::<_, Vec<u8>>(0),
        ).optional()?;
        Ok(row.and_then(|v| <[u8; 32]>::try_from(v.as_slice()).ok()))
    }

    /// Every (topic, key) we hold — pushed to the network engine at
    /// startup so it can seal/open the topics we are members of.
    pub fn topic_keys_all(&self) -> Result<Vec<(String, [u8; 32])>> {
        let mut stmt = self.conn.prepare("SELECT topic, key FROM topic_keys")?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (topic, key) = row?;
            if let Ok(k) = <[u8; 32]>::try_from(key.as_slice()) {
                out.push((topic, k));
            }
        }
        Ok(out)
    }

    // ── history compressor (per-agent choice + durable memo) ──

    /// The persisted compressor choice for an agent: `(backend, model)`,
    /// each nullable. `None` (no row) = the default (rules-only). A row
    /// with a NULL backend = explicitly rules-only.
    pub fn compressor_config_load(
        &self,
        agent_id: &str,
    ) -> Result<Option<(Option<String>, Option<String>)>> {
        self.conn
            .query_row(
                "SELECT backend, model FROM agent_compressor WHERE agent_id = ?1",
                params![agent_id],
                |r| Ok((r.get::<_, Option<String>>(0)?, r.get::<_, Option<String>>(1)?)),
            )
            .optional()
    }

    /// Persist an agent's compressor choice (NULL backend = rules-only).
    pub fn compressor_config_save(
        &self,
        agent_id: &str,
        backend: Option<&str>,
        model: Option<&str>,
    ) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
        self.conn.execute(
            "INSERT INTO agent_compressor (agent_id, backend, model, updated_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(agent_id) DO UPDATE SET backend = excluded.backend,
               model = excluded.model, updated_at = excluded.updated_at",
            params![agent_id, backend, model, now],
        )?;
        Ok(())
    }

    /// A durable summarizer memo hit (successful compressions only).
    pub fn compressor_memo_get(&self, model_key: &str, req_hash: u64) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT summary FROM compressor_memo WHERE model_key = ?1 AND req_hash = ?2",
                params![model_key, req_hash as i64],
                |r| r.get::<_, String>(0),
            )
            .optional()
    }

    /// Record a successful compression. Trims the oldest rows past a cap
    /// so the table cannot grow without bound on a long-lived host.
    pub fn compressor_memo_put(&self, model_key: &str, req_hash: u64, summary: &str) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
        self.conn.execute(
            "INSERT INTO compressor_memo (model_key, req_hash, summary, created_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(model_key, req_hash) DO UPDATE SET summary = excluded.summary, created_at = excluded.created_at",
            params![model_key, req_hash as i64, summary, now],
        )?;
        const CAP: i64 = 100_000;
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM compressor_memo", [], |r| r.get(0),
        )?;
        if count > CAP {
            self.conn.execute(
                "DELETE FROM compressor_memo WHERE rowid IN (
                   SELECT rowid FROM compressor_memo ORDER BY created_at ASC LIMIT ?1
                 )",
                params![count - CAP],
            )?;
        }
        Ok(())
    }

    pub fn agent_spawn_delete(&self, name: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM agent_spawns WHERE name = ?1", [name])?;
        Ok(())
    }

    // ── agent authorization (plan C1: who may drive an agent) ──
    //
    // The machine → being mapping these ids are checked against is
    // `get_being_by_peer_id` (this account's own devices and the agents
    // this host spawned). Remote devices of the same account need device
    // certificates (C2).

    /// The beings allowed to drive `agent_id` (revoked rows excluded).
    pub fn authorized_load(&self, agent_id: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT being_id FROM agent_authorized WHERE agent_id = ?1 AND allowed = 1 \
             ORDER BY being_id",
        )?;
        let rows = stmt.query_map(params![agent_id], |row| row.get::<_, String>(0))?;
        rows.collect()
    }

    /// True when an allow/deny decision was ever recorded for this
    /// agent. False means "never configured": the spawner seeds the
    /// owner. True with an empty [`Self::authorized_load`] means the
    /// operator deliberately revoked everybody.
    pub fn authorized_is_configured(&self, agent_id: &str) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM agent_authorized WHERE agent_id = ?1",
            params![agent_id],
            |row| row.get(0),
        )?;
        Ok(n > 0)
    }

    /// Allow (`allowed = true`) or revoke (`false`) one being. A
    /// revocation stays as a tombstone row (see the schema note).
    pub fn authorized_set(&self, agent_id: &str, being_id: &str, allowed: bool) -> Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        self.conn.execute(
            "INSERT INTO agent_authorized (agent_id, being_id, allowed, updated_at) \
             VALUES (?1, ?2, ?3, ?4) \
             ON CONFLICT(agent_id, being_id) DO UPDATE SET \
               allowed = excluded.allowed, updated_at = excluded.updated_at",
            params![agent_id, being_id, allowed as i64, now],
        )?;
        Ok(())
    }

    /// The newest agent Being named `name` with its machine identity —
    /// lets a respawned agent keep its identity (kernel state, watches,
    /// inbox) instead of provisioning a stranger.
    pub fn find_agent_identity(
        &self,
        name: &str,
    ) -> std::result::Result<Option<(MachineIdentity, Being)>, Box<dyn Error>> {
        let row = self
            .conn
            .query_row(
                "SELECT b.being_id, b.human_name, b.kind, b.status, b.avatar_cid,
                        m.peer_id, m.machine_name, m.secret_key
                 FROM beings b JOIN machines m ON m.being_id = b.being_id
                 WHERE b.human_name = ?1 AND b.kind = ?2
                 ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1",
                params![name, BeingKind::Agent],
                |row| {
                    Ok((
                        Being {
                            being_id: row.get(0)?,
                            human_name: row.get(1)?,
                            kind: row.get(2)?,
                            status: row.get(3)?,
                            avatar_cid: row.get(4)?,
                        },
                        row.get::<_, String>(6)?,
                        row.get::<_, Vec<u8>>(7)?,
                    ))
                },
            )
            .optional()?;
        let Some((being, machine_name, secret)) = row else {
            return Ok(None);
        };
        let keypair = Keypair::from_protobuf_encoding(&secret)?;
        let peer_id = keypair.public().to_peer_id();
        Ok(Some((
            MachineIdentity {
                keypair,
                peer_id,
                device_name: machine_name,
                being_id: being.being_id.clone(),
            },
            being,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db_path(tag: &str) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("llung-db-test-{tag}-{nanos}.sqlite"))
            .to_string_lossy()
            .into_owned()
    }

    /// Regression: `/agent spawn` provisions a machine + being. The INSERT
    /// in `create_machine` must target the `machine_name` column the
    /// schema actually defines (it once said `device_name` and crashed
    /// with "table machines has no column named device_name").
    #[test]
    fn agent_provisioning_inserts_machine_and_being() {
        let path = temp_db_path("provision");
        let (db, _human_machine) = Database::new(&path).unwrap();

        let agent_machine = db.create_machine("plotter").unwrap();
        assert_eq!(agent_machine.device_name, "plotter");

        let being = db
            .create_being_for_machine(
                &agent_machine.peer_id.to_base58(),
                "plotter",
                BeingKind::Agent,
            )
            .unwrap();
        assert_eq!(being.human_name, "plotter");
        assert_eq!(being.kind, BeingKind::Agent);

        // Reload from disk: the agent's machine row must be intact.
        let db2 = Database::open(&path).unwrap();
        let _ = db2.load_being().expect("db reopens after provisioning");

        // A respawn finds the same identity by name.
        let (machine, found) = db.find_agent_identity("plotter").unwrap().expect("found");
        assert_eq!(found.being_id, being.being_id);
        assert_eq!(machine.peer_id, agent_machine.peer_id);
        assert!(db.find_agent_identity("nobody").unwrap().is_none());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn agent_watches_inbox_and_spawns_round_trip() {
        let path = temp_db_path("agent-state");
        let (db, _) = Database::new(&path).unwrap();

        db.watch_save("a", "w1", "{\"x\":1}").unwrap();
        db.watch_save("a", "w1", "{\"x\":2}").unwrap();
        db.watch_save("b", "w1", "{}").unwrap();
        assert_eq!(db.watch_load("a").unwrap(), vec!["{\"x\":2}".to_string()]);
        db.watch_delete("a", "w1").unwrap();
        assert!(db.watch_load("a").unwrap().is_empty());

        db.inbox_push("a", "m1", "t", "alice: hi").unwrap();
        db.inbox_push("a", "m2", "t", "bob: yo").unwrap();
        db.inbox_push("a", "m1", "t", "dup").unwrap();
        db.inbox_attempt("a", "m1").unwrap();
        let items = db.inbox_load("a").unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0], ("m1".into(), "t".into(), "alice: hi".into(), 1));
        db.inbox_remove("a", "m1").unwrap();
        assert_eq!(db.inbox_load("a").unwrap().len(), 1);

        db.agent_spawn_save("scout", "b1", "{}").unwrap();
        db.agent_spawn_save("scout", "b2", "{\"m\":1}").unwrap();
        assert_eq!(
            db.agent_spawn_load_all().unwrap(),
            vec![("scout".into(), "b2".into(), "{\"m\":1}".into())]
        );
        db.agent_spawn_delete("scout").unwrap();
        assert!(db.agent_spawn_load_all().unwrap().is_empty());

        std::fs::remove_file(&path).ok();
    }
    #[test]
    fn device_cert_cache_maps_verified_non_revoked_machine() {
        use crate::identity::device::{issue_cert, issue_revoke};
        let path = temp_db_path("c2cert");
        let (db, _m) = Database::new(&path).unwrap();
        let bk = Keypair::generate_ed25519();
        let bid = bk.public().to_peer_id().to_base58();
        let machine = Keypair::generate_ed25519().public().to_peer_id().to_base58();

        // No cert yet → no mapping.
        assert_eq!(db.verified_cert_being(&machine, 1500).unwrap(), None);

        let cert = issue_cert(&bk, &bid, &machine, 1000, Some(2000)).unwrap();
        db.device_cert_save(&cert).unwrap();
        assert_eq!(db.verified_cert_being(&machine, 1500).unwrap().as_deref(), Some(bid.as_str()));
        // Expired → no mapping.
        assert_eq!(db.verified_cert_being(&machine, 2500).unwrap(), None);

        // Revoke → no mapping even within the validity window.
        let rev = issue_revoke(&bk, &bid, &machine, 1200).unwrap();
        db.device_revoke_save(&rev).unwrap();
        assert!(db.device_is_revoked(&machine).unwrap());
        assert_eq!(db.verified_cert_being(&machine, 1500).unwrap(), None);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn topic_keys_round_trip() {
        let path = temp_db_path("c3keys");
        let (db, _m) = Database::new(&path).unwrap();
        assert_eq!(db.topic_key_load("lab").unwrap(), None);
        let k = [9u8; 32];
        db.topic_key_save("lab", &k).unwrap();
        assert_eq!(db.topic_key_load("lab").unwrap(), Some(k));
        // Replace.
        let k2 = [3u8; 32];
        db.topic_key_save("lab", &k2).unwrap();
        assert_eq!(db.topic_key_load("lab").unwrap(), Some(k2));
        db.topic_key_save("other", &k).unwrap();
        let all = db.topic_keys_all().unwrap();
        assert_eq!(all.len(), 2);
        std::fs::remove_file(&path).ok();
    }
    #[test]
    fn compressor_config_and_memo_round_trip() {
        let path = temp_db_path("compressor");
        let (db, _m) = Database::new(&path).unwrap();
        // No row = default.
        assert_eq!(db.compressor_config_load("a").unwrap(), None);
        // Rules row (NULL backend).
        db.compressor_config_save("a", None, None).unwrap();
        assert_eq!(db.compressor_config_load("a").unwrap(), Some((None, None)));
        // Model choice, then replace.
        db.compressor_config_save("a", Some("llamacpp"), Some("inkling-small")).unwrap();
        assert_eq!(
            db.compressor_config_load("a").unwrap(),
            Some((Some("llamacpp".into()), Some("inkling-small".into())))
        );
        // Durable memo: put/get, model-keyed isolation.
        assert_eq!(db.compressor_memo_get("m1", 42).unwrap(), None);
        db.compressor_memo_put("m1", 42, "summary").unwrap();
        assert_eq!(db.compressor_memo_get("m1", 42).unwrap().as_deref(), Some("summary"));
        assert_eq!(db.compressor_memo_get("m2", 42).unwrap(), None);
        // Overwrite.
        db.compressor_memo_put("m1", 42, "new").unwrap();
        assert_eq!(db.compressor_memo_get("m1", 42).unwrap().as_deref(), Some("new"));
        std::fs::remove_file(&path).ok();
    }
}
