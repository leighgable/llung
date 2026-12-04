# Fix: "new message on another branch" spam during heavy agent work

## Symptom
Watching an agent do a lot of work (many tool steps, or several agents),
the TUI spammed "new message on another branch — /branch tip for the
newest" instead of showing the output.

## Root cause
A turn's messages form a **star** under the trigger, not a chain:
- tool calls hang off the trigger (`parent = trigger`),
- tool responses hang off their call (`parent = call`),
- agent prose hangs off the trigger.

`handle_chat_message` decided whether a message extends the focused
branch with an **ancestor-only** test: render if the message's parent is
the cursor or an *ancestor* of the cursor. The cursor follows the newest
rendered message. Once it followed one sibling (e.g. agent `a2`, or a
tool call), a message under a **different** sibling (a tool response
whose call is a sibling of the cursor) has a parent that is *not* an
ancestor of the cursor → falsely flagged "another branch". With
interleaved traffic this happened constantly and cascaded (a mis-flagged
call meant its response was mis-flagged too).

The actual view (`ChatDag::context_chain`) already folds in those
conversational sibling subtrees — so the render check was *stricter than
the view*, hiding messages the view would have shown.

## Fix
- `ChatDag::is_on_branch(focus, id)` (llung-core/storage/dag.rs): true iff
  `id` is a member of `context_chain(focus)` — the focus's ancestor chain
  plus the conversational sibling subtrees hanging off it. Computed
  structurally (walk up from `id` to the nearest chain ancestor; the node
  just below it must be a non-chain, non-Human/Media "chatter" child),
  O(depth), no full-view allocation.
- `handle_chat_message` (llung-client/network.rs) uses `is_on_branch`
  for conversational traffic instead of the ancestor-only test. Human/
  Media forks still render only by directly extending the cursor, so
  explicit `/branch` forks stay hidden as before.

## Tests (+2)
- `is_on_branch_matches_context_chain_membership`: property test — for
  every focus/id pair in a star+fork DAG, `is_on_branch` agrees with
  `context_chain` membership; plus the regression (cursor on sibling
  `a2`, response under sibling `t1` stays on-branch) and fork exclusion.
- `interleaved_tool_traffic_does_not_spam_other_branch`: drives
  `handle_chat_message` through a realistic turn (trigger → prose → call
  → sibling prose → response under the first call → second call/response)
  and asserts every message renders, none flagged OtherBranch.

Workspace: 596 pass / 0 fail.
