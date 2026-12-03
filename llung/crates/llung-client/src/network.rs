//! Network event handling extracted from `tui::App` (B1 slice 2):
//! presence/mesh dialing and the relay image pipeline.

use crate::util;
use crate::{ClientEvent, ClientCore, PeerRecord};
use libp2p::PeerId;
use llung_core::identity::being::PresenceMessage;
use llung_core::storage::db::Database;
use util::{should_dial_for_mesh, MESH_TARGET};

impl ClientCore {
    pub fn handle_presence(&mut self, sender: PeerId, presence: PresenceMessage) {
        // Key by being_id if your PresenceMessage has it, otherwise by peer_id
        let key = if presence.being_id.is_empty() {
            sender.to_base58()
        } else {
            presence.being_id.clone()
        };
        self.known_peers.insert(
            key.clone(),
            PeerRecord {
                name: presence.human_name.clone(),
                avatar_cid: presence.avatar_cid,
                enc_public_key: presence.enc_public_key,
            },
        );
        // Presence may arrive after the peer's messages did.
        self.emit(ClientEvent::PeerRenamed {
            being_id: key,
            name: presence.human_name.clone(),
        });

        // Another device of OUR account: dial its advertised addresses
        // so the history-exchange protocol can sync the account across
        // devices (over direct, hole-punched, or relay-circuit paths).
        // Own devices always get dialed, mesh rules don't apply.
        let their_machine = presence.machine_id.to_base58();
        let is_own_device = !self.self_being_id.is_empty()
            && presence.being_id == self.self_being_id
            && their_machine != self.peer_id;
        if is_own_device {
            for addr in &presence.listen_addrs {
                if self.dialed_self_addrs.insert(addr.clone()) {
                    tracing::info!(%addr, "dialing own device");
                    self.dial_addr(addr);
                }
            }
            return;
        }

        // Grow the p2p mesh: as the group scales, members should sync
        // history (and images) peer-to-peer instead of leaning on the
        // relay. Deterministic direction keeps exactly ONE side dialing
        // (halving connections on a full mesh); the cap bounds outbound
        // connections on big groups.
        if should_dial_for_mesh(
            &self.peer_id,
            &their_machine,
            self.mesh_dialed.len(),
            self.mesh_dialed.contains(&their_machine),
            MESH_TARGET,
        ) {
            self.mesh_dialed.insert(their_machine.clone());
            for addr in &presence.listen_addrs {
                tracing::info!(%addr, machine = %their_machine, "mesh dialing peer");
                self.dial_addr(addr);
            }
        }
    }

    /// Drain one relay-fetched image result: cache it, drop the inflight
    /// marker, notify the frontend.
    pub fn handle_image_result(
        &mut self,
        db: &Database,
        cid: String,
        result: Option<(String, Vec<u8>)>,
    ) {
        self.pending_image_fetches.remove(&cid);
        match result {
            Some((_mime, data)) => self.on_image_fetched(db, &cid, &data),
            None => tracing::debug!(%cid, "image not on any relay (yet)"),
        }
    }

    /// Cache a relay-fetched image locally; the frontend re-attaches
    /// thumbnails (load_missing_avatars) and redraws on `ImageCached`.
    pub fn on_image_fetched(&mut self, db: &Database, cid: &str, data: &[u8]) {
        if db.save_avatar_cache(cid, data).is_err() {
            return;
        }
        self.emit(ClientEvent::ImageCached { cid: cid.into() });
    }
}
