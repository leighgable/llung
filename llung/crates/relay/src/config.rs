// crates/relay/src/config.rs
//
// Environment-driven configuration. Everything has a sane default so the
// binary runs bare on a fresh VPS; env vars tune it.

use std::path::PathBuf;
use std::time::Duration;

pub struct RelayConfig {
    /// TCP + QUIC listen port.
    pub port: u16,
    /// Persistent server identity (PEM-ish protobuf libp2p encoding).
    /// Generate once, back it up: the PeerId is baked into every
    /// client's relay multiaddr.
    pub key_path: PathBuf,
    /// SQLite image cache (avatars, message images).
    pub db_path: PathBuf,
    /// Maximum cached images; oldest-expiring evicted past this.
    pub max_images: usize,
    /// Total image bytes cached; oldest-expiring evicted past this.
    /// The count cap alone is not a disk guard once images are MiB-scale
    /// (4096 × 8 MiB = 32 GiB on a €5 VPS). Default 2 GiB.
    pub max_total_bytes: usize,
    /// How long a cached image lives without being re-put.
    pub image_ttl: Duration,
    /// Circuit relay v2 limits (per server / per peer).
    pub max_reservations: usize,
    pub max_circuits_per_peer: usize,
    /// TOTAL concurrent circuits across all peers (DoS guard on a small
    /// VPS; size it for your bandwidth, plan C4).
    pub max_circuits: usize,
    /// How long ONE circuit may stay open. libp2p's default is 2 minutes
    /// — far too short for a relayed phone ↔ laptop session (plan C4):
    /// the circuit must carry real traffic (plots, history sync) without
    /// being cut mid-transfer. Default 1 hour; renewals are cheap because
    /// the client re-establishes (C4 reconnect logic).
    pub max_circuit_duration: Duration,
    /// Bytes one circuit may carry before the relay closes it. libp2p's
    /// default is 128 KiB — one plot image exceeds that. Default 256 MiB.
    pub max_circuit_bytes: u64,
    /// Listen on IPv6 as well (cellular networks are largely v6; DCUtR
    /// over v6 beats CGNAT'd v4, plan C4). Failure to bind v6 (a host
    /// without v6) is logged, never fatal.
    pub listen_v6: bool,
    /// Explicit public addresses (comma-separated multiaddrs, e.g.
    /// "/ip4/1.2.3.4/tcp/4001,/ip4/1.2.3.4/udp/4001/quic-v1"). Reservations
    /// are answered with the relay's external addresses; behind NAT the
    /// identify-learned ones are useless, so declare them here.
    pub announce_addrs: Vec<String>,
    /// PUT floor: one peer can push at most this many images per
    /// connection minute... kept simple: a per-peer burst cap.
    pub max_puts_per_peer: u32,
}

fn data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("LLUNG_DATA_DIR") {
        if !custom.is_empty() {
            return PathBuf::from(custom);
        }
    }
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("llung")
}

fn env_u16(name: &str, default: u16) -> u16 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(default)
}

fn env_secs(name: &str, default: u64) -> Duration {
    Duration::from_secs(
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default),
    )
}

impl RelayConfig {
    pub fn from_env() -> Self {
        let dir = data_dir().join("relay");
        Self {
            port: env_u16("LLUNG_RELAY_PORT", 4001),
            key_path: std::env::var("LLUNG_RELAY_KEY")
                .map(PathBuf::from)
                .unwrap_or_else(|_| dir.join("relay-key.pb")),
            db_path: std::env::var("LLUNG_RELAY_DB")
                .map(PathBuf::from)
                .unwrap_or_else(|_| dir.join("images.db")),
            max_images: env_usize("LLUNG_RELAY_MAX_IMAGES", 4096),
            max_total_bytes: env_usize("LLUNG_RELAY_MAX_TOTAL_MB", 2048) * 1024 * 1024,
            image_ttl: env_secs("LLUNG_RELAY_IMAGE_TTL_SECS", 30 * 24 * 3600),
            max_reservations: env_usize("LLUNG_RELAY_MAX_RESERVATIONS", 512),
            max_circuits_per_peer: env_usize("LLUNG_RELAY_MAX_CIRCUITS_PER_PEER", 8),
            max_circuits: env_usize("LLUNG_RELAY_MAX_CIRCUITS", 1024),
            max_circuit_duration: env_secs("LLUNG_RELAY_MAX_CIRCUIT_SECS", 3600),
            // 256 MiB — a relayed image transfer or history sync must fit.
            max_circuit_bytes: env_u64("LLUNG_RELAY_MAX_CIRCUIT_BYTES", 256 * 1024 * 1024),
            listen_v6: env_bool("LLUNG_RELAY_LISTEN_V6", true),
            announce_addrs: std::env::var("LLUNG_RELAY_ANNOUNCE")
                .unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            max_puts_per_peer: env_u16("LLUNG_RELAY_MAX_PUTS_PER_PEER", 60) as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        // No env guarantees in a test environment: just ensure parsing
        // doesn't panic and the struct is buildable.
        let cfg = RelayConfig::from_env();
        assert!(cfg.port > 0);
        assert!(cfg.max_images > 0);
        assert!(cfg.max_total_bytes > 0);
        assert!(cfg.image_ttl.as_secs() > 0);
        assert!(cfg.max_puts_per_peer > 0);
        // Plan C4: the defaults must carry a REAL session, not libp2p's
        // 2-minute / 128-KiB ones.
        assert_eq!(cfg.max_circuit_duration.as_secs(), 3600);
        assert_eq!(cfg.max_circuit_bytes, 256 * 1024 * 1024);
        assert!(cfg.max_circuits >= cfg.max_circuits_per_peer);
    }
}
