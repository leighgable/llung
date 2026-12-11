//! The plain types a frontend exchanges with an agent loop: spawn
//! configuration, effect tiers, permission prompts, status, the command
//! and stream messages, and model defaults. No model client, tool
//! runtime or sandbox, so it builds for every target, including the
//! ones that cannot host an agent.

pub mod command;
pub mod compressor;
pub mod config;
pub mod effects;
pub mod models;
pub mod permissions;
pub mod places;
pub mod settings;
pub mod status;
pub mod stream;

pub use command::AgentCommand;
pub use compressor::CompressorConfig;
pub use stream::AgentStream;
