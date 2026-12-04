use rand::rngs::SysRng;
use rand_core::UnwrapErr;
use x25519_dalek::{PublicKey, StaticSecret};

pub const CREATE_MESSAGES_TABLE: &str = r#"
    CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,      
        topic TEXT NOT NULL,
        parent_id TEXT,           
        sender_id TEXT NOT NULL,
        sender_name TEXT NOT NULL,
        content TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT '"Human"',
        timestamp INTEGER DEFAULT (unixepoch())
    );

CREATE INDEX IF NOT EXISTS idx_messages_topic ON messages(topic);
CREATE INDEX IF NOT EXISTS idx_messages_parent ON messages(parent_id);


"#;

pub const CREATE_AVATAR_CACHE_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS avatar_cache (
        cid TEXT PRIMARY KEY,
        image_bytes BLOB NOT NULL,
        created_at INTEGER NOT NULL
    );
";

pub const CREATE_BEINGS_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS beings (
        being_id TEXT PRIMARY KEY,
        human_name TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'human',
        status TEXT NOT NULL,
        avatar_cid TEXT,
        secret_key BLOB NOT NULL,
        enc_secret_key BLOB NOT NULL,
        enc_public_key BLOB NOT NULL
    );
";

pub const CREATE_MACHINES_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS machines (
        peer_id TEXT PRIMARY KEY,
        being_id TEXT REFERENCES beings(being_id),
        machine_name TEXT NOT NULL DEFAULT 'mystery',
        secret_key BLOB NOT NULL,
        created_at INTEGER DEFAULT (unixepoch())
    );
";

pub const CREATE_AGENT_IDENTITY_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS agent_identity (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        secret_bytes BLOB NOT NULL
    );
";

// The account's Aukora supervisor key (ed25519 seed). One row, created
// with the account; agents load it to sign grants instead of minting a
// throwaway key per process.
pub const CREATE_AUKORA_SUPERVISOR_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS aukora_supervisor (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        seed_bytes BLOB NOT NULL
    );
";

pub const CREATE_MEDIA_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS media_assets (
        cid TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        mime_type TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        local_path TEXT,          -- NULL if not downloaded yet
        download_status TEXT NOT NULL DEFAULT 'remote' -- 'remote', 'downloading', 'ready', 'failed'
    );
";

// Aukora kernel state, persisted per agent so anti-replay nonces and the
// receipt-history merkle root survive restarts. `next_nonce` is the
// monotonic allocation counter (gaps are fine, reuse is not).
pub const CREATE_KERNEL_STATE_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS kernel_state (
        agent_id TEXT PRIMARY KEY,
        history_root BLOB NOT NULL,
        next_nonce INTEGER NOT NULL
    );
";

// Consumed anti-replay nonces (one row per executed manifest).
pub const CREATE_KERNEL_NONCES_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS kernel_nonces (
        agent_id TEXT NOT NULL,
        nonce INTEGER NOT NULL,
        PRIMARY KEY (agent_id, nonce)
    );
";

// Operator-approved standing (perpetual) grants per agent.
pub const CREATE_KERNEL_STANDING_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS kernel_standing (
        agent_id TEXT NOT NULL,
        effect TEXT NOT NULL,
        authorized_by BLOB NOT NULL,
        PRIMARY KEY (agent_id, effect)
    );
";

// Supervisor public keys pinned by the kernel's strict key-pinning check.
pub const CREATE_KERNEL_PINNED_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS kernel_pinned_keys (
        agent_id TEXT NOT NULL,
        key_pin BLOB NOT NULL,
        PRIMARY KEY (agent_id, key_pin)
    );
";

// An agent's wake-up watches (`watch` tool): the harness polls these
// between turns and starts a turn when one fires. `spec` is JSON owned by
// the agent crate. Persisted so a watch outlives an app restart.
pub const CREATE_AGENT_WATCHES_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS agent_watches (
        agent_id TEXT NOT NULL,
        watch_id TEXT NOT NULL,
        spec TEXT NOT NULL,
        PRIMARY KEY (agent_id, watch_id)
    );
";

// An agent's durable inbox: addressed messages (and wake-ups) that have
// not been answered yet. Removed when their turn ends; `attempts` stops
// a message that crashes the app from being replayed forever.
pub const CREATE_AGENT_INBOX_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS agent_inbox (
        agent_id TEXT NOT NULL,
        message_id TEXT NOT NULL,
        topic TEXT NOT NULL,
        text TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        enqueued_at INTEGER NOT NULL,
        PRIMARY KEY (agent_id, message_id)
    );
";

// How each local agent was spawned (backend, model, topics, ...: JSON
// owned by the UI), so it can be resumed after a restart with the same
// identity.
pub const CREATE_AGENT_SPAWNS_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS agent_spawns (
        name TEXT PRIMARY KEY,
        being_id TEXT NOT NULL,
        spec TEXT NOT NULL,
        updated_at INTEGER NOT NULL
    );
";

// Which beings may drive an agent (plan C1: sender authorization).
// A revoked row is KEPT with allowed = 0 rather than deleted: its
// presence is what distinguishes "never configured" (the spawner seeds
// the owner) from "explicitly emptied" (the agent answers nobody).
pub const CREATE_AGENT_AUTHORIZED_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS agent_authorized (
        agent_id TEXT NOT NULL,
        being_id TEXT NOT NULL,
        allowed INTEGER NOT NULL DEFAULT 1,
        updated_at INTEGER NOT NULL,
        PRIMARY KEY (agent_id, being_id)
    );
";

// Verified device certificates (plan C2): a being-signed binding of a
// machine to an account, cached so peers (and our own agents) can map a
// verified gossipsub author to a being without trusting presence.
pub const CREATE_DEVICE_CERTS_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS device_certs (
        machine_peer_id TEXT PRIMARY KEY,
        being_id TEXT NOT NULL,
        cert TEXT NOT NULL,
        verified_at INTEGER NOT NULL
    );
";

// Being-signed revocations (plan C2). Kept so a revoked machine stays
// revoked across restarts; a cert for a revoked machine is never trusted.
pub const CREATE_DEVICE_REVOCATIONS_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS device_revocations (
        machine_peer_id TEXT PRIMARY KEY,
        being_id TEXT NOT NULL,
        revoke TEXT NOT NULL,
        revoked_at INTEGER NOT NULL
    );
";

// Per-topic symmetric keys (plan C3). A topic with a key is private:
// its gossipsub payloads are sealed. Absent = public/plaintext topic.
pub const CREATE_TOPIC_KEYS_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS topic_keys (
        topic TEXT PRIMARY KEY,
        key BLOB NOT NULL,
        created_at INTEGER NOT NULL
    );
";

// Per-agent history-compressor choice (backend/model). A row with a
// NULL backend means rules-only truncation. Absent row = the default
// (rules-only). Set by `/compact`, read at spawn.
pub const CREATE_AGENT_COMPRESSOR_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS agent_compressor (
        agent_id TEXT PRIMARY KEY,
        backend TEXT,
        model TEXT,
        updated_at INTEGER NOT NULL
    );
";

// Durable summarizer memo: successful compression requests keyed by
// (model identity, request hash). Survives restarts so the aligned left
// spine of the summary tree is never re-summarized. Model identity is
// part of the key so two compressors never read each other's summaries.
pub const CREATE_COMPRESSOR_MEMO_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS compressor_memo (
        model_key TEXT NOT NULL,
        req_hash INTEGER NOT NULL,
        summary TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        PRIMARY KEY (model_key, req_hash)
    );
";

pub const CREATE_MESSAGE_ATTACHMENTS_TABLE: &str = "
    CREATE TABLE IF NOT EXISTS message_attachments (
        message_id TEXT NOT NULL,
        cid TEXT NOT NULL,
        PRIMARY KEY (message_id, cid),
        FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE,
        FOREIGN KEY (cid) REFERENCES media_assets(cid) ON DELETE CASCADE
    );
";

pub const BRANCH_SELECT: &str = "
    WITH RECURSIVE branch_path AS (
        -- Base case: start with the specific message
        SELECT id, topic, sender_id, sender_name, parent_id, content, timestamp, kind
        FROM messages
        WHERE id = ?

        UNION ALL

        -- Recursive step: join with the parent message
        SELECT m.id, m.topic, m.sender_id, m.sender_name, m.parent_id, m.content, m.timestamp, m.kind
        FROM messages m
        JOIN branch_path bp ON m.id = bp.parent_id
    )
    SELECT * FROM branch_path ORDER BY timestamp ASC;
";

pub fn run_migrations(conn: &rusqlite::Connection) -> rusqlite::Result<()> {
    // execute_batch (not execute) is required for CREATE_MESSAGES_TABLE,
    // which contains multiple statements.
    conn.execute_batch(CREATE_BEINGS_TABLE)?;
    conn.execute_batch(CREATE_MESSAGES_TABLE)?;
    conn.execute_batch(CREATE_MEDIA_TABLE)?;
    conn.execute_batch(CREATE_MESSAGE_ATTACHMENTS_TABLE)?;
    conn.execute_batch(CREATE_MACHINES_TABLE)?;
    conn.execute_batch(CREATE_AVATAR_CACHE_TABLE)?;
    conn.execute_batch(CREATE_KERNEL_STATE_TABLE)?;
    conn.execute_batch(CREATE_KERNEL_NONCES_TABLE)?;
    conn.execute_batch(CREATE_KERNEL_PINNED_TABLE)?;
    conn.execute_batch(CREATE_AUKORA_SUPERVISOR_TABLE)?;
    conn.execute_batch(CREATE_KERNEL_STANDING_TABLE)?;
    conn.execute_batch(CREATE_AGENT_WATCHES_TABLE)?;
    conn.execute_batch(CREATE_AGENT_INBOX_TABLE)?;
    conn.execute_batch(CREATE_AGENT_SPAWNS_TABLE)?;
    conn.execute_batch(CREATE_AGENT_AUTHORIZED_TABLE)?;
    conn.execute_batch(CREATE_DEVICE_CERTS_TABLE)?;
    conn.execute_batch(CREATE_DEVICE_REVOCATIONS_TABLE)?;
    conn.execute_batch(CREATE_TOPIC_KEYS_TABLE)?;
    conn.execute_batch(CREATE_AGENT_COMPRESSOR_TABLE)?;
    conn.execute_batch(CREATE_COMPRESSOR_MEMO_TABLE)?;

    // Older databases have a `beings` table without the `kind` column.
    let mut stmt = conn.prepare("PRAGMA table_info(beings)")?;
    let columns: Vec<String> = stmt
        .query_map([], |row| row.get(1))?
        .collect::<rusqlite::Result<_>>()?;
    if !columns.iter().any(|c| c == "enc_secret_key") {
        conn.execute("ALTER TABLE beings ADD COLUMN enc_secret_key BLOB", [])?;
        conn.execute("ALTER TABLE beings ADD COLUMN enc_public_key BLOB", [])?;

        let mut stmt = conn.prepare("SELECT being_id FROM beings WHERE enc_secret_key IS NULL")?;
        let ids: Vec<String> = stmt
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;

        for id in ids {
            let mut rng = UnwrapErr(SysRng);
            let secret = StaticSecret::random_from_rng(&mut rng);
            let public = PublicKey::from(&secret);

            conn.execute(
                "UPDATE beings SET enc_secret_key = ?1, enc_public_key = ?2 WHERE being_id = ?3",
                (
                    &secret.as_bytes().to_vec(),
                    &public.as_bytes().to_vec(),
                    &id,
                ),
            )?;
        }
    }

    // Older databases have a `messages` table with `sender_peer_id` instead
    // of `sender_id`/`sender_name`.
    let mut stmt = conn.prepare("PRAGMA table_info(messages)")?;
    let columns: Vec<String> = stmt
        .query_map([], |row| row.get(1))?
        .collect::<rusqlite::Result<_>>()?;
    if !columns.iter().any(|c| c == "sender_id") {
        if columns.iter().any(|c| c == "sender_peer_id") {
            conn.execute(
                "ALTER TABLE messages RENAME COLUMN sender_peer_id TO sender_id",
                [],
            )?;
        } else {
            conn.execute(
                "ALTER TABLE messages ADD COLUMN sender_id TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        conn.execute(
            "ALTER TABLE messages ADD COLUMN sender_name TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }

    // Older databases have a `messages` table without the `kind` column.
    let mut stmt = conn.prepare("PRAGMA table_info(messages)")?;
    let columns: Vec<String> = stmt
        .query_map([], |row| row.get(1))?
        .collect::<rusqlite::Result<_>>()?;
    if !columns.iter().any(|c| c == "kind") {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN kind TEXT NOT NULL DEFAULT '\"Human\"'",
            [],
        )?;
    }

    Ok(())
}
