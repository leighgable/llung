//! Permission prompt handling extracted from `tui::App` (B1 slice 3).
//! The prompt queue lives here; the frontend renders the notices and
//! intercepts y/Y/n keys.

use crate::{ClientCore, ClientEvent};
use agent::permissions::{PermissionAnswer, PermissionRequest};
use util::tier_label;
use crate::util;

impl ClientCore {
    /// Queue a permission request: shown one at a time; concurrent
    /// asks from other agents wait their turn.
    pub fn queue_permission(&mut self, req: PermissionRequest) {
        // Plan C6: make the prompt remotely answerable until it expires.
        self.register_remote_prompt(&req);
        self.perm_queue.push_back(req);
        self.promote_permission();
    }

    /// Move the next queued request onto the screen (if idle).
    pub fn promote_permission(&mut self) {
        if self.pending_perm.is_some() {
            return;
        }
        if let Some(req) = self.perm_queue.pop_front() {
            let standing = if req.allow_standing { " · Y always" } else { "" };
            self.notice(format!(
                "🔐 {} asks for `{}`{}: {} — [y once{} · n deny]",
                req.agent_name, req.effect, tier_label(req.tier), req.summary, standing
            ));
            self.update_status_line_pending();
            self.pending_perm = Some(req);
        }
    }

    /// ` · agents: scout (gpu:torch 4m), helper` for the status row.
    pub fn agents_status(&self) -> String {
        if self.agent_cmd_txs.is_empty() {
            return String::new();
        }
        let mut names: Vec<&String> = self.agent_cmd_txs.keys().collect();
        names.sort();
        let parts: Vec<String> = names
            .into_iter()
            .map(|n| match self.agent_status.get(n) {
                Some(h) => agent::status::snapshot(h).short(),
                None => n.clone(),
            })
            .collect();
        format!(" · agents: {}", parts.join(", "))
    }

    /// Drop the on-screen permission prompt if its agent stopped waiting
    /// (the request timed out, or the turn was stopped).
    pub fn expire_permission(&mut self) {
        if self.pending_perm.as_ref().is_some_and(|r| r.respond.is_closed()) {
            if let Some(req) = self.pending_perm.take() {
                self.notice(format!(
                    "🔐 `{}` for {} expired unanswered (treated as denied)",
                    req.effect, req.agent_name
                ));
                // Plan C6: a late remote reply must now be refused.
                self.remote.settle(&req.request_id);
                self.remote_timing.remove(&req.request_id);
            }
            self.status_line.clear();
        }
        self.perm_queue.retain(|r| {
            if r.respond.is_closed() {
                self.remote.settle(&r.request_id);
                self.remote_timing.remove(&r.request_id);
                false
            } else {
                true
            }
        });
        self.promote_permission();
    }

    pub fn update_status_line_pending(&mut self) {
        if let Some(req) = &self.pending_perm {
            let always = if req.allow_standing { " · Y=always" } else { "" };
            self.status_line = format!(
                "⏳ permission: {} → `{}` — y=once{} · n=deny",
                req.agent_name, req.effect, always
            );
        }
    }

    /// Answer the on-screen permission prompt (y/Y/n).
    pub fn answer_permission(&mut self, db: &llung_core::storage::db::Database, answer: PermissionAnswer) {
        // Answer the on-screen prompt by its request id (plan C6: this
        // also settles the remote tracker and tells the owner's devices).
        if let Some(req) = &self.pending_perm {
            let id = req.request_id.clone();
            self.answer_permission_by_id(db, &id, answer);
        }
    }
}
