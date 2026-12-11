pub mod aukora;
pub mod history;
pub mod interface;
pub mod orchestrator;
pub mod paths;
pub mod places;
pub mod sandbox;
pub mod settings;
pub mod tools;
pub mod watch;
pub mod web;

pub use agent_api::{AgentCommand, AgentStream, config, effects, permissions, status};
pub use orchestrator::{AgentLoopContext, run_agent_loop, spawn_agent_loop};

use llung_core::{
    identity::being::{Being, BeingKind},
    identity::machine::MachineIdentity,
    storage::db::Database,
};

pub struct AgentIdentity {
    pub machine: MachineIdentity,
    pub being: Being,
}

pub fn provision_agent(
    db: &Database,
    name: &str,
) -> Result<AgentIdentity, Box<dyn std::error::Error>> {
    let machine = db.create_machine(name)?;
    let being =
        db.create_being_for_machine(&machine.peer_id.to_base58(), name, BeingKind::Agent)?;

    Ok(AgentIdentity { machine, being })
}

/// Like [`provision_agent`], but an agent spawned under this name before
/// keeps its identity: same being id, so its kernel state, standing
/// grants, watches and unanswered messages (all keyed by being id) come
/// back with it. Returns whether it was resumed.
pub fn provision_or_resume_agent(
    db: &Database,
    name: &str,
) -> Result<(AgentIdentity, bool), Box<dyn std::error::Error>> {
    if let Some((machine, being)) = db.find_agent_identity(name)? {
        return Ok((AgentIdentity { machine, being }, true));
    }
    Ok((provision_agent(db, name)?, false))
}
