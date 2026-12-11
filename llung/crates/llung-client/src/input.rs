//! Shared input dispatch (B2): the slash-command table every frontend
//! uses. Frontends call [`ClientCore::handle_input`] with one line of
//! user input; the core runs the command and queues
//! [`ClientEvent`]s. Arms that only a frontend can satisfy (quit,
//! theme, sidebar, branch view navigation, masked key entry, the plot
//! tool panel) come back as a [`FrontendAction`] instead — the core
//! never touches a terminal.

use crate::commands::{
    format_tool_listing, help_text, parse_grant_command, parse_key_command, parse_places_command,
    parse_runtime_command,
    GrantCommand, KeyCommand,
};
use crate::{ClientCore, ClientEvent};
use llung_core::storage::db::Database;

/// A sidebar the frontend can toggle (TUI only; other frontends report
/// it as unavailable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Sidebar {
    Peers,
    Chats,
    Media,
}

/// What only a frontend can do, returned from [`ClientCore::handle_input`].
#[derive(Clone, Debug, serde::Serialize)]
pub enum FrontendAction {
    /// Exit the app (TUI: restore the terminal; CLI: leave the loop).
    Quit,
    /// Toggle a sidebar panel.
    ToggleSidebar { mode: Sidebar },
    /// `/theme <args>` — theme selection is presentation state.
    Theme { args: String },
    /// `/branch <args>` — chat-tree view navigation (TUI-only today).
    Branch { args: String },
    /// `/key set <provider>`: the frontend collects the secret (masked
    /// in the TUI, stdin in the CLI) and then calls
    /// [`ClientCore::store_key`].
    KeyEntry { provider: String },
    /// `/plot`: the frontend shows the pending tool panel, runs
    /// [`ClientCore::run_plot`], then shows the response.
    RunPlot { call_id: String, arguments: String },
}

impl ClientCore {
    /// Run one line of user input: a `/command` or a chat message.
    /// Returns the frontend-only action to perform, if any.
    pub async fn handle_input(
        &mut self,
        line: &str,
        db: &Database,
    ) -> Result<Option<FrontendAction>, Box<dyn std::error::Error>> {
        let line = line.trim();
        if line.is_empty() {
            return Ok(None);
        }
        if !line.starts_with('/') {
            self.send_text(line.to_string(), db).await?;
            return Ok(None);
        }
        self.handle_command(line, db).await
    }

    /// The slash-command table. Shared by every frontend; UI-only arms
    /// return a [`FrontendAction`].
    pub async fn handle_command(
        &mut self,
        cmd: &str,
        db: &Database,
    ) -> Result<Option<FrontendAction>, Box<dyn std::error::Error>> {
        let (name, args) = match cmd.find(' ') {
            Some(i) => (&cmd[..i], cmd[i + 1..].trim()),
            None => (cmd, ""),
        };

        match name {
            "/quit" | "/q" => return Ok(Some(FrontendAction::Quit)),
            "/peers" => return Ok(Some(FrontendAction::ToggleSidebar { mode: Sidebar::Peers })),
            "/chats" => return Ok(Some(FrontendAction::ToggleSidebar { mode: Sidebar::Chats })),
            "/media" => return Ok(Some(FrontendAction::ToggleSidebar { mode: Sidebar::Media })),
            "/theme" => {
                return Ok(Some(FrontendAction::Theme {
                    args: args.to_string(),
                }))
            }
            "/branch" => {
                return Ok(Some(FrontendAction::Branch {
                    args: args.to_string(),
                }))
            }
            "/invite" => {
                if let Err(e) = self.handle_invite_command(args, db).await {
                    self.notice(e);
                }
            }
            "/join" => {
                let topic_id = args
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_start_matches('#');
                if topic_id.is_empty() {
                    self.notice("usage: /join #<topic>");
                } else {
                    self.join_topic(topic_id);
                    // The frontend rebuilds the view for the new topic
                    // before the confirmation line (B1 §2.2 ordering).
                    self.emit(ClientEvent::TopicJoined {
                        topic: topic_id.to_string(),
                    });
                    self.notice(format!("Switched to #{topic_id}"));
                }
            }
            "/agent" => {
                let mut parts = args.split_whitespace();
                let sub = parts.next().unwrap_or("");
                let rest: Vec<String> = parts.map(String::from).collect();
                match sub {
                    "spawn" => {
                        let name = rest.first().cloned().unwrap_or_default();
                        let terms: Vec<String> = rest.into_iter().skip(1).collect();
                        self.spawn_from_command(db, name, terms).await?;
                    }
                    // Plan C1: who may drive an agent.
                    "allow" => self.agent_allow(&rest.join(" ")).await,
                    "deny" => self.agent_deny(&rest.join(" ")).await,
                    _ => {
                        self.notice(
                            "Unknown /agent subcommand. Try: /agent spawn <name> [backend=llamacpp|lemonade] · /agent allow <agent> [<being-id>|me] · /agent deny <agent> <being-id>|me",
                        );
                    }
                }
            }
            "/attach" => {
                let (path_str, caption) = Self::parse_attach_args(args);
                if let Some(usage) = path_str {
                    // `Err(usage)`: the argument form was invalid.
                    self.notice(usage);
                } else if let Some((path_str, caption)) = caption {
                    let expanded = shellexpand::tilde(&path_str);
                    let path = std::path::Path::new(expanded.as_ref());
                    if !path.exists() {
                        self.notice(format!("File not found: {}", path.display()));
                    } else if let Err(e) = self.send_attachment(path, caption, db).await {
                        self.notice(format!("Failed to attach: {e}"));
                    }
                }
            }
            "/plot" => {
                // /plot <path> [kind=scatter] [x=col] [y=col] [z=col] [bins=N]
                match self.prepare_plot(args) {
                    Err(e) => self.notice(e),
                    Ok((call_id, arguments)) => {
                        return Ok(Some(FrontendAction::RunPlot { call_id, arguments }))
                    }
                }
            }
            "/stop" => self.stop_agents(args.trim()).await,
            "/status" => {
                for line in self.agent_status_lines() {
                    self.notice(line);
                }
            }
            "/tools" => {
                for line in format_tool_listing(args.trim()) {
                    self.notice(line);
                }
            }
            "/grant" => match parse_grant_command(args) {
                Err(usage) => self.notice(usage),
                Ok(GrantCommand::Pending) => {
                    for line in self.grant_pending_lines() {
                        self.notice(line);
                    }
                }
                Ok(GrantCommand::List) => self.grant_list().await,
                Ok(GrantCommand::Grant { effect, agent }) => {
                    self.grant_change(effect, agent, true).await
                }
                Ok(GrantCommand::Revoke { effect, agent }) => {
                    self.grant_change(effect, agent, false).await
                }
            },
            "/places" | "/workspace" | "/runs" | "/data" | "/rw" => {
                match parse_places_command(name, args) {
                    Err(usage) => self.notice(usage),
                    Ok(None) => {
                        for line in self.places_show() {
                            self.notice(line);
                        }
                    }
                    Ok(Some(change)) => self.places_change(change),
                }
            }
            "/modelserver" | "/interpreters" => match parse_runtime_command(name, args) {
                Err(usage) => self.notice(usage),
                Ok(None) => {
                    for line in self.runtime_show() {
                        self.notice(line);
                    }
                }
                Ok(Some(change)) => self.runtime_change(change),
            },
            "/key" => match parse_key_command(args.trim()) {
                Err(usage) => self.notice(usage),
                Ok(KeyCommand::List) => {
                    for line in self.key_list_lines().await {
                        self.notice(line);
                    }
                }
                Ok(KeyCommand::Set { provider }) => {
                    return Ok(Some(FrontendAction::KeyEntry { provider }))
                }
                Ok(KeyCommand::Delete { provider }) => self.delete_key(provider).await,
            },
            "/compact" => self.compact_command(args).await,
            // Plan C6 (device side): answer a forwarded prompt, or send a
            // signed kill-switch command to a host machine.
            "/remote" => {
                let mut parts = args.split_whitespace();
                let (Some(id), Some(ans)) = (parts.next(), parts.next()) else {
                    self.notice("usage: /remote <request-id> <y|n|always>");
                    return Ok(None);
                };
                let answer = match ans {
                    "y" | "yes" | "once" => agent_api::permissions::PermissionAnswer::Once,
                    "always" | "standing" => agent_api::permissions::PermissionAnswer::Standing,
                    "n" | "no" | "deny" => agent_api::permissions::PermissionAnswer::Deny,
                    _ => {
                        self.notice("usage: /remote <request-id> <y|n|always>");
                        return Ok(None);
                    }
                };
                match self.answer_remote(id, answer) {
                    Ok(()) => self.notice(format!("🔐 remote answer sent for {id}")),
                    Err(e) => self.notice(format!("✗ {e}")),
                }
            }
            "/remote-stop" => {
                let mut parts = args.split_whitespace();
                let Some(host) = parts.next() else {
                    self.notice("usage: /remote-stop <host-machine-id> [agent]");
                    return Ok(None);
                };
                let action = llung_core::identity::remote::CommandAction::StopAgent {
                    agent: parts.next().map(String::from),
                };
                match self.send_remote_command(host, action) {
                    Ok(()) => self.notice("🔐 remote stop sent"),
                    Err(e) => self.notice(format!("✗ {e}")),
                }
            }
            "/remote-revoke" => {
                let mut parts = args.split_whitespace();
                let (Some(host), Some(effect)) = (parts.next(), parts.next()) else {
                    self.notice("usage: /remote-revoke <host-machine-id> <effect> [agent]");
                    return Ok(None);
                };
                let action = llung_core::identity::remote::CommandAction::Revoke {
                    agent: parts.next().map(String::from),
                    effect: effect.to_string(),
                };
                match self.send_remote_command(host, action) {
                    Ok(()) => self.notice("🔐 remote revoke sent"),
                    Err(e) => self.notice(format!("✗ {e}")),
                }
            }
            "/help" | "/h" | "/?" => {
                for line in help_text() {
                    self.notice(line);
                }
            }
            _ => {
                self.notice(format!("Unknown command '{name}' — try /help"));
            }
        }
        Ok(None)
    }

    /// `/attach` argument parsing: `Some(usage)` on a bad form, else
    /// `Some((path, caption))`. Moved out of the TUI arm so the CLI
    /// shares it (B2).
    fn parse_attach_args(args: &str) -> (Option<String>, Option<(String, Option<String>)>) {
        let (path_str, caption) = if args.starts_with('"') {
            if let Some(end_quote) = args[1..].find('"') {
                let path = args[1..=end_quote].to_string();
                let cap = args[end_quote + 2..].trim();
                (
                    path,
                    if cap.is_empty() {
                        None
                    } else {
                        Some(cap.to_string())
                    },
                )
            } else {
                return (Some("Usage: /attach <path> [caption]".into()), None);
            }
        } else {
            let mut parts = args.splitn(2, ' ');
            let path = parts.next().unwrap_or("").to_string();
            let cap = parts.next().map(|s| s.to_string());
            (path, cap)
        };

        if path_str.is_empty() {
            return (Some("Usage: /attach <path> [caption]".into()), None);
        }
        (None, Some((path_str, caption)))
    }

    /// Spawn every remembered agent (B2 `--headless`): the same
    /// identity, backend, topics, standing grants, watches and inbox
    /// the TUI restores. Unlike [`ClientCore::resume_agents`] this
    /// spawns ALL stored spawns, not only the ones with unfinished
    /// business — a headless host must answer @mentions even when
    /// nothing is pending.
    pub async fn restore_all_agents(&mut self, db: &Database) {
        let spawns = db.agent_spawn_load_all().unwrap_or_default();
        if spawns.is_empty() {
            self.notice("no remembered agents — spawn one with /agent spawn <name>");
            return;
        }
        for (name, _being_id, _spec) in spawns {
            if self.agent_grant_txs.contains_key(&name) {
                continue;
            }
            tracing::info!(agent = %name, "restoring agent (headless)");
            // Empty terms → spawn_from_command merges the stored spec.
            if let Err(e) = self.spawn_from_command(db, name.clone(), Vec::new()).await {
                self.notice(format!("could not restore agent '{name}': {e}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `/attach` forms: quoted path with caption, bare path, and the
    /// two usage errors — shared by the TUI and the CLI.
    #[test]
    fn attach_args_parse_all_forms() {
        let (err, ok) = ClientCore::parse_attach_args("/tmp/x.png a caption");
        assert!(err.is_none());
        assert_eq!(ok, Some(("/tmp/x.png".to_string(), Some("a caption".to_string()))));

        let (err, ok) = ClientCore::parse_attach_args("\"/tmp/a b.png\" hi there");
        assert!(err.is_none());
        assert_eq!(
            ok,
            Some(("/tmp/a b.png".to_string(), Some("hi there".to_string())))
        );

        let (err, ok) = ClientCore::parse_attach_args("\"/tmp/unterminated.png");
        assert_eq!(err.as_deref(), Some("Usage: /attach <path> [caption]"));
        assert!(ok.is_none());

        let (err, ok) = ClientCore::parse_attach_args("");
        assert_eq!(err.as_deref(), Some("Usage: /attach <path> [caption]"));
        assert!(ok.is_none());
    }

    /// The dispatcher must never reach into a terminal: UI-only arms
    /// come back as actions, and nothing else does.
    #[test]
    fn frontend_actions_are_the_only_ui_hooks() {
        // No DB needed: these are pure shape checks on the action enum.
        let acts = [
            FrontendAction::Quit,
            FrontendAction::ToggleSidebar { mode: Sidebar::Peers },
            FrontendAction::Theme { args: String::new() },
            FrontendAction::Branch { args: "tip".into() },
            FrontendAction::KeyEntry { provider: "kimi".into() },
            FrontendAction::RunPlot {
                call_id: "c".into(),
                arguments: "{}".into(),
            },
        ];
        // Serializable for --json frontends.
        for a in &acts {
            assert!(serde_json::to_string(a).is_ok(), "{a:?}");
        }
    }
}
