use libp2p::PeerId;
use tokio::sync::oneshot;

use crate::identity::being::{Being, BeingStatus};
use crate::media::status::DownloadStatus;
use crate::network::sync::SyncResponse;

/// Inbound history-sync request: the app (which owns the DB) answers.
pub struct HistoryQuery {
    pub request: crate::network::sync::SyncRequest,
    pub respond: oneshot::Sender<SyncResponse>,
}

/// Inbound `ImageRequest::Get` callback: the app (which owns the DB)
/// answers from its local avatar/media cache. `(mime_type, bytes)` or None.
pub struct ImageQuery {
    pub cid: String,
    pub respond: oneshot::Sender<Option<(String, Vec<u8>)>>,
}

#[derive(Debug)]
pub enum NetworkEvent {
    MessageReceived {
        topic: String,
        /// The PROPAGATION source: the peer that handed us this message
        /// (a relay, a mesh neighbour — not necessarily who wrote it).
        /// Presence handling, mesh dialing and DM keying need it.
        sender: PeerId,
        /// The gossipsub signing identity (`message.source`, present
        /// because the swarm runs `ValidationMode::Strict`). This — and
        /// only this — identifies the author: `sender` can be any peer
        /// that relayed the message, and a payload's own `sender_id` /
        /// `sender_name` fields are self-reported. Authorization
        /// decisions (plan C1) must use `author`; `None` means the
        /// message carries no verifiable signature.
        author: Option<PeerId>,
        data: Vec<u8>,
    },
    DirectMessageReceived {
        sender: PeerId,
        payload: Vec<u8>,
    },
    PeerDiscovered {
        peer_id: PeerId,
    },
    /// Plan C4 (measure): a machine peer's transport changed. `connected`
    /// goes false when the LAST connection to the peer closed; `relayed`
    /// is true when the live connection runs over a `/p2p-circuit`
    /// (through a relay) rather than directly. The peer list renders
    /// this — the direct-vs-relayed ratio decides whether more NAT work
    /// is worth it.
    PeerTransport {
        peer_id: PeerId,
        connected: bool,
        relayed: bool,
    },
    ProfileUpdated {
        peer_id: PeerId,
        profile: Being,
    },
    MediaCidFound {
        cid: String,
        providers: Vec<PeerId>,
    },
    StatusChanged {
        peer_id: PeerId,
        status: BeingStatus,
    },
    MediaProgress {
        cid: String,
        status: DownloadStatus,
    },
    /// A peer (usually a relay) pushed a validated lightweight image
    /// into our cache. The app persists it (avatar/media cache).
    ImagePushed {
        from: PeerId,
        cid: String,
        mime_type: String,
        data: Vec<u8>,
    },
    /// History sync returned messages (one event per Chain/Missing
    /// response). The app saves them idempotently.
    HistoryReceived {
        from: PeerId,
        messages: Vec<crate::network::message::ChatMessage>,
    },
}
