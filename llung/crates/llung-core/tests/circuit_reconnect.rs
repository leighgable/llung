//! Plan C4 (reconnects): a RELAYED session must survive a circuit reset.
//!
//! Stages a real circuit-relay server in-process with a tiny
//! `max_circuit_duration` (4 s), puts two engine nodes behind it, and
//! forces the relay to kill their circuit mid-session. The reconnect
//! logic under test: when the LAST connection to a peer closes, the
//! engine re-dials everything in its address book (the address book
//! holds the peer's `/p2p-circuit` address, so the relay builds a fresh
//! circuit and the session continues).
//!
//! Without the fix, the peers stay mutually deaf until restart — the
//! exact "phone reconnects but the laptop ignores it" failure.

use libp2p::gossipsub::IdentTopic;
use libp2p::identity::Keypair;
use libp2p::swarm::NetworkBehaviour;
use libp2p::{Multiaddr, PeerId, StreamProtocol};
use llung_core::app::build_swarm;
use llung_core::identity::being::{BeingKind, BeingStatus, PresenceMessage};
use llung_core::network::{NetworkCommand, NetworkEngine, NetworkEvent, dns::DnsSetup};
use std::time::Duration;
use tokio::sync::mpsc;

/// Circuit lifetime on the staged relay: short enough that the test
/// provably survives at least one forced reset.
const CIRCUIT_TTL: Duration = Duration::from_secs(4);

// A minimal relay: TCP + circuit-relay v2 with a tiny circuit duration.
#[derive(NetworkBehaviour)]
struct RelayBehaviour {
    relay: libp2p::relay::Behaviour,
    empty: libp2p::swarm::dummy::Behaviour,
}

/// Returns (relay base addr WITHOUT the trailing /p2p, relay peer id).
async fn stage_relay() -> (Multiaddr, PeerId) {
    let key = Keypair::generate_ed25519();
    let peer = key.public().to_peer_id();
    let mut swarm = libp2p::SwarmBuilder::with_existing_identity(key)
        .with_tokio()
        .with_tcp(
            libp2p::tcp::Config::default(),
            libp2p::noise::Config::new,
            libp2p::yamux::Config::default,
        )
        .expect("tcp")
        .with_behaviour(|key| {
            Ok(RelayBehaviour {
                relay: libp2p::relay::Behaviour::new(
                    key.public().to_peer_id(),
                    libp2p::relay::Config {
                        max_reservations: 32,
                        max_circuits: 64,
                        max_circuits_per_peer: 8,
                        reservation_duration: Duration::from_secs(3600),
                        // THE knob under test.
                        max_circuit_duration: CIRCUIT_TTL,
                        max_circuit_bytes: 64 * 1024 * 1024,
                        ..Default::default()
                    },
                ),
                empty: libp2p::swarm::dummy::Behaviour,
            })
        })
        .expect("behaviour")
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(600)))
        .build();

    swarm
        .listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap())
        .expect("listen");
    let addr = loop {
        if let libp2p::swarm::SwarmEvent::NewListenAddr { address, .. } =
            swarm.select_next_some().await
        {
            if address.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::Tcp(_))) {
                break address;
            }
        }
    };
    // The relay server answers reservations with its EXTERNAL addresses;
    // without one, every RESERVE fails (NoAddressesInReservation). The
    // production relay learns them via identify / LLUNG_RELAY_ANNOUNCE.
    swarm.add_external_address(addr.clone().with(libp2p::multiaddr::Protocol::P2p(peer)));
    tokio::spawn(async move {
        loop {
            swarm.select_next_some().await;
        }
    });
    (addr, peer)
}

fn presence(name: &str, peer_id: PeerId) -> PresenceMessage {
    PresenceMessage {
        being_id: peer_id.to_base58(),
        machine_id: peer_id,
        human_name: name.into(),
        kind: BeingKind::Human,
        status: BeingStatus::Available,
        avatar_cid: None,
        enc_public_key: None,
        listen_addrs: Vec::new(),
        device_cert: None,
    }
}

/// An engine node attached to the relay. `dial_peer` is dialed at the
/// peer's CIRCUIT address (through the relay) — no direct path exists
/// between the two nodes anywhere.
fn spawn_node(
    name: &str,
    relay_addr: Multiaddr,
) -> (
    mpsc::Sender<NetworkCommand>,
    mpsc::Receiver<NetworkEvent>,
    PeerId,
) {
    let mut swarm = build_swarm(Keypair::generate_ed25519(), DnsSetup::none("test"))
        .expect("swarm builds");
    let peer_id = *swarm.local_peer_id();
    swarm
        .listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap())
        .expect("tcp listen");
    let (cmd_tx, cmd_rx) = mpsc::channel(32);
    let (event_tx, event_rx) = mpsc::channel(64);
    let engine = NetworkEngine::new(
        swarm,
        cmd_rx,
        event_tx,
        presence(name, peer_id),
        IdentTopic::new("presence-c4"),
        None,
        vec![relay_addr],
        None,
    );
    tokio::spawn(async move { engine.run().await });
    (cmd_tx, event_rx, peer_id)
}

use futures::StreamExt;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn relayed_session_survives_a_forced_circuit_reset() {
    let _ = tracing_subscriber::fmt()
        .with_test_writer()
        .with_max_level(tracing::Level::DEBUG)
        .try_init();
    let (relay_base, relay_peer) = stage_relay().await;
    let relay_addr = relay_base.clone().with(libp2p::multiaddr::Protocol::P2p(relay_peer));
    let (tx_a, _rx_a, peer_a) = spawn_node("alice", relay_addr.clone());
    let (tx_b, mut rx_b, peer_b) = spawn_node("bob", relay_addr.clone());

    let topic = IdentTopic::new("lab");
    tx_a.send(NetworkCommand::SubscribeTopic { topic: topic.clone() }).await.unwrap();
    tx_b.send(NetworkCommand::SubscribeTopic { topic: topic.clone() }).await.unwrap();

    // Circuit address for Bob: relay base + /p2p/<relay>/p2p-circuit/p2p/<bob>.
    let bob_circuit = relay_base
        .clone()
        .with(libp2p::multiaddr::Protocol::P2p(relay_peer))
        .with(libp2p::multiaddr::Protocol::P2pCircuit)
        .with(libp2p::multiaddr::Protocol::P2p(peer_b));

    // Both need a reservation first (the engine dials its relays at
    // startup); then Alice dials Bob THROUGH the relay.
    tokio::time::sleep(Duration::from_secs(3)).await;
    tx_a.send(NetworkCommand::Dial { multiaddr: bob_circuit.clone() }).await.unwrap();
    let alice_circuit = relay_base
        .with(libp2p::multiaddr::Protocol::P2p(relay_peer))
        .with(libp2p::multiaddr::Protocol::P2pCircuit)
        .with(libp2p::multiaddr::Protocol::P2p(peer_a));
    tx_b.send(NetworkCommand::Dial { multiaddr: alice_circuit })
        .await
        .unwrap();

    let publish = |tx: &mpsc::Sender<NetworkCommand>, tag: &str| {
        let tx = tx.clone();
        let t = topic.clone();
        let text = format!("c4 {tag}");
        tokio::spawn(async move {
            tx.send(NetworkCommand::PublishMessage {
                topic: t,
                contents: text.into_bytes(),
            })
            .await
            .unwrap();
        });
    };

    // --- phase 1: the session works over the relay ----------------
    let mut saw_first = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    while !saw_first && tokio::time::Instant::now() < deadline {
        publish(&tx_a, "direct-first");
        let until = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            tokio::select! {
                _ = tokio::time::sleep_until(until) => break,
                Some(ev) = rx_b.recv() => {
                    if let NetworkEvent::MessageReceived { data, .. } = ev {
                        if data == b"c4 direct-first" {
                            saw_first = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    assert!(saw_first, "the relayed session never came up");

    // --- phase 2: wait out the circuit TTL (forced reset) ----------
    tokio::time::sleep(CIRCUIT_TTL + Duration::from_secs(2)).await;

    // --- phase 3: the session must be back on its own ---------------
    let mut saw_after = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    while !saw_after && tokio::time::Instant::now() < deadline {
        publish(&tx_a, "after-reset");
        let until = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            tokio::select! {
                _ = tokio::time::sleep_until(until) => break,
                Some(ev) = rx_b.recv() => {
                    if let NetworkEvent::MessageReceived { data, .. } = ev {
                        if data == b"c4 after-reset" {
                            saw_after = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    assert!(
        saw_after,
        "after the relay killed the circuit, the peers never reconnected"
    );
}
