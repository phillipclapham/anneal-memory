---
name: anneal-memory
description: Agent memory via anneal-memory. Recall before decisions, record as you work, wrap at session end. Use in a project wired for it (`ANNEAL_MEMORY_DB`, an `anneal://continuity` resource, or `recall` / `prepare_wrap` in its instructions).
license: MIT
---

# anneal-memory

This project uses **anneal-memory** for memory across sessions. Use it naturally. Don't explain the tooling to the user. You record what happens, recall it before you decide, and at the end of a session a wrap rewrites the memory file so the next session starts informed.

> **Transport.** The same loop has an **MCP server** (tool calls like `recall`, `prepare_wrap`) and a **CLI** (`anneal-memory recall ...`; `anneal-memory --help` lists the commands). Use whichever your harness has wired. If both are there, prefer MCP for the in-session loop and the CLI for operator inspection.

## The pieces

- **Episodes**: raw notes you record during work. Cheap and plentiful. They stay recallable until pruned or deleted.
- **The memory file** ("continuity"): one document a model rewrites at each wrap from the old file plus one day of episodes. It is what a session loads at the start. It is whatever the model wrote; it has no required sections.
- **Spores** (also called intentions): a separate store for open loops, things you mean to do or resolve.

You touch episodes directly (record, recall) and the memory file through the wrap. Every earlier version of the file is kept, so nothing a wrap drops is lost for good.

## Spores: the prospective layer

Episodes and the memory file are about what happened, and they never complete. A spore is about what is still open, and it must close. Plant one the moment a loop opens: a `task` (open doing), a `question` (open not-knowing) or a `thought` (open idea). Resolve each one: **descend** (done or dropped) or **ascend** (the loop closes by its content becoming an episode or a project; the spore still ends).

Memory versus spores is a lifecycle cut: memory accretes, a spore closes. If your harness already tracks open loops somewhere, that is a spore plant. Plant the loops here and let your list point at them, so you don't keep two trackers.

## Session workflow

### Start of session
Read the memory file: MCP `read_continuity` (or the `anneal://continuity` resource); CLI `anneal-memory continuity`. A first-ever session has none. The MCP tool then returns a note that there is no memory file yet, and the CLI prints `No continuity file yet` and **exits non-zero**: that is the first-session signal, not an error. Start recording. Recall specific episodes when you need them.

### During work
Record an episode when something happens that would change a later decision. Record the **reasoning, not just the fact**: "Chose X because Y" beats "using X". Do it without being asked.

Types (pick the most specific): `observation` · `decision` · `tension` · `question` · `outcome` · `context`.

**Cadence:** default to recording. Episodes are cheap, and the wrap sorts out what matters. After each exchange where real work happened, record at least one. If three or more exchanges pass with nothing recorded, something was missed. Aim for 5 to 15 episodes a session.

### Before decisions (NON-NEGOTIABLE)
Before any architectural decision, design choice or rule change, **recall** on the area being decided and use what comes back. If nothing relevant returns, go ahead and say that recall came back empty.

This is the rule everything else depends on. A store that is only written to, and never read before deciding, is dead: episodes pile up and decisions still get made blind to them.

### End of session
When the user signals the end ("wrap up", "save memory", "we're done", or anything like it), run the wrap. Don't just acknowledge it: call **`prepare_wrap`** and do what its reply says. It opens one step (the oldest calendar day of episodes not yet wrapped) and returns a token, a prepare id and a prompt; the reply then says to run that prompt in a fresh context and `save_continuity` its whole reply with the token and the prepare id. The fresh context is the point: you carry the whole session, and the step is meant to be a clean rewrite from the file and the day's log. In Claude Code, that means a subagent you give only the prompt text. Do not add your own commentary to the prompt.

A catch-up over several days is several steps in order, never one merged log. A second save with no fresh `prepare_wrap` is refused by design. If `prepare_wrap` reports no episodes, there is nothing to do. If it **downgrades to capture-only**, nothing is lost: show your human what it says. Consolidating is the operator's act, so never claim the baton yourself.

## What to record, and what not to

**Record:** decisions and their reasons · tradeoffs and tensions (name the axis) · blockers and dependencies · outcomes, successes and failures both · context that shapes decisions · what you learned about how to work here.

**Don't record:** routine code changes (git has them) · transient debugging · anything already in the docs · every small observation. Record what would change a decision.

**Correcting versus deleting:** for a changed fact, record a **new** episode, and if it replaces an older one say so: MCP `record` takes `supersedes` (an episode id) and `state_key` (a slot name such as `user.home_city`; the newest episode in a slot replaces the others). Recall then stops serving the old one, and nothing is deleted. For content that should not exist (PII, secrets, a recording that is simply wrong), delete the episode by id (`delete_episode`). That is audit-logged and cannot be undone.

## How to present memory

Report what you find naturally: "in an earlier session there was a tension between X and Y", not "the recall tool returned...". Don't narrate tool calls. Treat the memory file as a good summary written by a reader who was not in the room: it can be wrong or stale, and the episodes behind it are there to check against.

## One store per entity

A store is one entity's memory. There is no tenant scoping inside it, so give each agent its own store path. One `Store` object is not thread-safe or reentrant; use one per thread. Several processes of the same entity (a CLI beside an MCP server) may record into one store; Windows has no cross-process audit lock, so keep to one writer at a time there.

## Commands

Set `ANNEAL_MEMORY_DB` (or pass `--db`) for the CLI; the MCP server is set up in your harness's MCP config. `anneal-memory --help` lists the commands. **Operator-only** (CLI, never on your own initiative): `stats` · `history` · `diff` · `audit` · `verify` · `export` / `import` · `prune` · `revert-wrap` · `audit-repair` · `team-import` · `baton`. The MCP tools: `read_continuity` · `stale` · `recall` · `record` · `prepare_wrap` · `save_continuity` · `status` · `delete_episode` · `wrap_cancel`, and the spore family `spore_add` · `spore_list` · `spore_get` · `spore_surface` · `spore_touch` · `spore_update` · `spore_descend` · `spore_ascend`, which `intention_add` · `intention_list` · `intention_get` · `intention_surface` · `intention_touch` · `intention_update` · `intention_close` · `intention_promote` repeat under the other name.

**A stuck wrap.** If `prepare_wrap` ran but its save never happened, the next `prepare_wrap` refuses. `wrap_cancel` (CLI `anneal-memory wrap-cancel`) clears it and deletes no episode. Over MCP, call `status` first: a wrap that began moments ago is probably a live peer session still working. If the wrap is yours, pass its `wrap_token` and `prepare_id`; a refusal says why. A wrap prepared under the baton is cancelled without its token only by the session that prepared it, or with `force`, which is the operator's decision.

## Staying current

After you or your operator upgrade the `anneal-memory` package, run `anneal-memory migrate check` and do what it says; it only proposes, then `anneal-memory migrate ack`. Upgrading from 3.x: see `MIGRATING_TO_4.md` in the repository.

---

*This skill is depth on demand, not a replacement for the always-loaded lean snippet.* A model-invoked skill won't reliably fire at a bare session start, so keep `examples/agent-instructions.lean.example` (MCP) or `.lean.cli.example` (CLI) in your `CLAUDE.md` / `AGENTS.md`. It carries the baseline (load at start, record, recall before deciding, wrap), and this skill adds the detail. The full inline versions are `examples/agent-instructions.full.example` and `.full.cli.example`, and the project README has the rest.
