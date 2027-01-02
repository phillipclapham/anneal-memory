# Changelog

All notable changes to anneal-memory. Format is loosely [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project uses [SemVer](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **A rewrite says what went into it.** `prepare_wrap` marks every line of a relayed episode (`external`, `tool`, `operator`, or a lowered effective trust) in the prompt, and the save starts the memory file with a notice, `[anneal: UNVERIFIED REWRITE | rewrite history includes: ...]`. The library writes that first line from what the step was prepared on, whatever the writer does with it. A well-formed notice at the top of a reply is dropped, an edited list of classes included; anything else stays, as prose. It stays through later rewrites, reverts to a marked version, and deletion of the episode. Before, a tool's report rewritten as "I chose" was loaded by the next session as the agent's own words. The notice covers the whole file; it cannot say which sentence came from where. README, "Who said it?", has the limits.
- `prepare_wrap` and `prepare-wrap --json` give every ready step three more fields. `prose_max_chars` is the exact prose limit inside the unchanged `max_chars` file cap. `sources` lists the notice classes including inherited ones, `episode_sources` just those from this slice, even if already inherited. Both lists are sorted, without duplicates, and `[]` for none.
- `stale` (CLI and MCP) repeats the notice above its lines, and `stale --json` has an optional top-level `notice`.

### Changed
- **On upgrade:** a memory file whose history the library does not know gets the notice with `unknown` on its first rewrite, and keeps it. A store with only the agent's own episodes, started on this version, gets none, and its prompt is unchanged, for as long as each step starts from the memory the last wrap saved (after a revert or an edit it gets `unknown`). A keyed `prepare_wrap` left open by 4.3 cannot be retried after the upgrade on a store with a memory file, or when the open step holds relayed episodes (`IdempotencyConflictError`): save the first reply with its token, or cancel and prepare with a new key. The notice counts inside `max_chars` (about 180 to 230 characters), and the prompt gives the writer the smaller budget.
- The remote `orient` no longer says that a first person in the memory is the agent's: the text may quote others.

### Fixed
- An episode of `operator` origin lost its wrap warning on JSON import into another store (#75). Its lines and the rewrite notice now say `operator-claim`, even after further JSON trips. The file still cannot raise trust or origin above `agent`. Upgrade exporters as well as writers; this does not repair earlier imports.
- A keyed `prepare_wrap` retried after a `save_meta` that made a new version of the memory returned a step whose save was then refused. The retry now refuses (`sources_moved`).
- A reply to a deleted episode could be saved over a new one with the same id, losing the new episode's warning. A keyed `prepare_wrap` retry and a save now refuse a replacement. For a step opened before the upgrade, any recorded retirement of one of its ids counts, even an earlier one: cancel, and prepare afresh with a new key.
- `record -` refuses text that is not UTF-8 with a message instead of a traceback.
- A server started by `uvx` prints a `baton claim` command that begins with `uvx`, so it runs where nothing is installed.
- Docs, integration guides. DSPy: the callback stored a Prediction's repr, once for each module that handed it up (a `ChainOfThought` inside a module, three times), even with a blank answer. It stores the fields once (with `WithMemory` beside the callback too), and nothing when only the reasoning has text. ReAct's inner steps were recorded as the agent's own, answers written from tool output included; they take trust `tool`. LangGraph: the tool callback stored a block list's repr, and `None` or `null` for a tool that returned nothing; it stores the text, or nothing (a result that is the word `null` is skipped with them). Haystack: a blank tool result was stored as `Tool result:`, and one made of content parts as their repr. DSPy's blank tool result was stored the same way. Each was run on the installed package with a scripted model or called directly.
- A keyed `prepare_wrap` retry said ready when an episode's trust was lowered (or its origin or operator claim changed) from another connection while it rebuilt the prompt, which then did not mark that episode (#89). Its last look compares the marks too, and refuses with `sources_moved`.
- A keyed `prepare_wrap` retry could return the text of an episode deleted while it rebuilt the prompt, in a step the save then refused. It refuses with `sources_moved`.
- Orphan adoption dropped the record of a set-aside week (a gap) by its filename alone (#91). After a clock set back and a rotation that crashed, the new week adopted under that name erased the gap from `verify()`, with the set-aside copy still on disk. The record now goes only when the set-aside copy is gone from its name (renamed back). Adoption also took an entry-less record as the chain's tip when it was the manifest's last (releases up to 0.8.5 adopted entry-less files): every orphan week was then refused, a crash-left rotation included, and writes stopped. Such a record is skipped, as it is no link in the chain. Both ran on 4.3.2.
- A retention cleanup that failed while saving the manifest, or was cut off, left `verify()` invalid until the next week's rotation (#83): it deleted the weeks first. It now saves the manifest first (the weeks taken out, the anchor moved), then deletes; a failed save deletes nothing. A file a failed or interrupted delete leaves ends on the manifest's `chain_anchor`, or chains into one that does: `verify()`, `stats()`, `anneal-memory audit` and orphan adoption take it as expired history, not a gap, and the next cleanup deletes it; until it can, no further week is taken out, so the anchor never moves past it. The manifest's format is unchanged. An older anneal-memory reports such a leftover as unmanifested and does not delete it.
- Audit retention could delete a fresh week under an older week's record, and `verify()` still called the trail valid (#90). After a cleanup whose save failed, the manifest kept the record of a week it had deleted; a clock set back into that week sealed new entries under the same name, and the next cleanup deleted them by the old week's time. Rotation no longer seals onto a name the manifest records, whether or not its file is on disk, and retention deletes a week only when its file ends on the entry its record names (or is gone). A file an older release sealed that way is kept, with a warning. 4.3.2 has the fault.
- Audit retention could delete entries early after a system clock was set back inside a week: the manifest kept the time of the week's last entry, not its newest. Rotation, adoption and `audit-repair` record the newest. A week sealed before this release keeps the time it was given.
- Retention now removes a `.dup-` copy of a week it expires, when the copy holds the same bytes; before, it stayed on disk with the week's text. A copy that a disk or permission error stops it reading keeps its week, and every week after it, until it can; a damaged copy stays, with a warning. A copy left by a week that expired before this release, or one that differs, still stays.
- Retention deleted a week recorded as a plain `.jsonl` without looking at a `.jsonl.gz` beside it, and `verify()` then refused the `.gz` left behind. The two are now removed together, or both kept when they differ.
- Audit retention stops at the first week it keeps. After a clock moved back it could delete a week listed behind an unexpired one, and `verify()` then failed. It also keeps a rotated `.gz` whose leftover plain copy it cannot read or does not match, which left the same failure.
- On Windows, a rename onto a file a reader holds open is refused, and `verify()` in another process reads the audit files: an append could lose its event. Manifest saves, a first entry's rename into place, rotation's renames, and the deletes rotation and retention make are tried again for about 1.6 s (renames that set a file aside, in quarantine or repair, are not); a rotated copy that still cannot be deleted no longer refuses the append, and a week retention cannot delete is left on disk for its next cleanup without breaking the chain (#83, below); and `verify()` calls a manifest it may not read unreadable, not corrupt. Tested by simulating the refusal, not run on Windows.
- `AuditTrail.verify()` run in another process while an append committed the first entry of a new active file (staged, its record saved, the rename still to come) could return a false invalid after about 0.1 s on a slow disk. A staged first entry beside a recorded first entry and an active file with no entry now counts as in flight, and so does one that is renamed in while verify looks, so verify keeps looking within its 5 s cap. verify never opens the staged file, which on Windows could make the append's rename fail. One left by a crash, or put there by hand, looks the same: that verify waits out the cap and gives its usual invalid.
- The text form of a marked step (MCP `prepare_wrap`, `prepare-wrap` without `--json`) stated only the file limit; it states how much of it the reply may take.
- `save_meta` between two wraps no longer makes the next one treat an agent-only memory file as of unknown origin.
- `stats` left an episode an earlier release stored with no time zone out of "By age". A stored time near year 9999 with an offset no longer crashes the text output.
- A wrap read a timestamp with more than six decimals (on Python 3.10) or a lowercase `z` differently from `recall`, so it could show those episodes out of order or under the wrong day. It reads them as the store does.
- Docs: the AutoGen guide put recalled tool and external episodes, marked, in a system message; only those with `agent` trust and origin go there (a JSON import's episodes, `operator-claim` ones included, are among them). It also recorded what a user proxy sends, code-execution output included, as the agent's own; it records it with trust `tool`. The CAMEL guide recorded an incoming message, and the DSPy guide a module error, as the agent's own; both take trust `tool`. The Google ADK memory service, the LlamaIndex memory block and the Haystack run spans recorded what a user sends as the agent's own; they record it with trust `tool`. The guides skip a blank message, which `record` refuses. They strip text before cutting it, so leading blank lines no longer leave nothing to record. The Pydantic AI response hook recorded a native tool's return as the agent's own, or crashed on one that was not text; it records it with trust `tool`. The error records of the LlamaIndex, smolagents and CAMEL guides took the agent's trust; they are recorded with trust `tool`. The LangGraph guide now says that keeping a summary out of the system prompt covers recall only: the wrap reads every episode and its continuity is loaded into the system prompt. The LlamaIndex memory block records a `ReActAgent`'s `return_direct` result as the agent's own, and the guide now says so.

## [4.3.2] - 2026-12-28

### Fixed
- `sessions.claim_baton` on a memory file whose directory is a file, or lies below one (as `os.devnull` does for an in-memory store with no temporary directory), raised the bare "Not a directory". It now says the memory file's directory is not a directory, so no store is there to claim the baton for, as it says when the directory does not exist. The error keeps its type and errno (`NotADirectoryError`, or `FileNotFoundError` on Windows), and nothing is written. On Windows, which answers "not found" for a folder below a file, it looks up to the nearest part of the path that exists to tell the two cases apart.
- `import` with a stdout that cannot be written exits as it does with its output intact when the file's episodes are already there (0, or 3 with refusals) or all refused (3). It exited 1 or 120.
- Docs: the AutoGen guide recorded tool and function replies, and the DSPy guide a ReAct prediction, as the agent's own words; they record them with trust `tool`. The recall tools of the AutoGen, DSPy, Haystack, LlamaIndex, pydantic-ai and Google ADK guides listed tool and external episodes as they listed the agent's own; they print under each one the line `anneal-memory recall` prints there. The LangGraph middleware let an agent summary of external content into the system prompt; it reads an episode's class by its origin too, and a reply that follows a tool's result in the same turn is recorded with its origin capped at `tool`, so a model's summary of that result stays out. The six recall tools and the LangGraph middleware read an episode deleted between the recall and the class check as `external`, not as the agent's own. The LlamaIndex memory block recorded tool replies, and the assistant copy of a `return_direct` tool's result, as the agent's own; it records them with trust `tool`. The LlamaIndex span handler skipped tool replies and recorded a string from any span, a retrieved document's text included, as the agent's own; it records tool replies with trust `tool` and strings from model spans only, and the guide says how to cap what both of its handlers record from a model call over a tool's text. The AutoGen install line reads `ag2[openai]<1`: `ag2` 1.0 has no `autogen` module and none of the guide's hooks, and without the `openai` extra an agent with an OpenAI-compatible configuration cannot be built (anneal-memory#70, anneal-memory#72).
- Docs: the Haystack tracer recorded the agent and pipeline run spans, which carry tool results, as the agent's own words; it records them with trust `tool` while the result is still a tool result, and the guide says what it cannot label. It also recorded a tool call's span as a decision, not an outcome.
- `recall`, `keyword_candidates`, the replacement recall serves for a superseded episode, the replaced matches it lists (heads and their old episodes), the word-by-word fallback of the MCP `recall` and of `search` asked newest first, a tie in a word-ranked score, and the episodes a wrap is shown ordered episodes by their text, so on a store a release before 4.3.0 wrote, an episode stored with an offset, with whole seconds or with a date alone could sort out of place, and a `limit` could leave out the newest (anneal-memory#69). They order by the time each names now, to the microsecond; in a newest-first `recall` equal times page in one fixed order, the later written first, and a wrap lists them in the order written. A date alone is the start of its UTC day, so `since` at that midnight keeps it, and `until` a date alone leaves it out as it leaves out a midnight episode. No row is rewritten and the store format is unchanged; with no such rows, recall reads the same index as before.

## [4.3.1] - 2026-12-27

### Fixed
- `prune` and retention could delete an episode before its time. An episode that a release before 4.3.0 stored with a UTC offset was compared as text, so one written as `-05:00` went up to five hours early and one written as `+09:00` stayed up to nine hours late. They compare times now, as `since`/`until` do, and so does `prune --dry-run`.
- `audit --since` with an offset compared it as text: an hour ago written as `+09:00` showed no entries. An offset such as "-05:60" on any `--since` or `--until` is a one-line error, not a traceback.
- A remote server's `recall` compared `since`/`until` with captures waiting to sync as text, so a cutoff with an offset could leave one out.
- `import --json` with some episodes refused and a stdout that cannot be written exits 3, as it does with its output intact. It exited 1 or 120.
- Docs: the Haystack tracer and the DSPy, OpenAI Agents, pydantic-ai and smolagents guides recorded tool output as the agent's own words, so recall did not mark it. They record it with trust `tool`.

## [4.3.0] - 2026-12-26

### Changed: read this before upgrading
Each of these gives a new exit code, a new refusal or different output to something that used to pass.

- `verify --json` exits 1 when the trail is invalid, as the text form always did. It exited 0, so a script or a cron job checking the exit status was told a tampered trail was fine.
- `verify`, and the server's `--verify-audit`, exit 1 when there is neither a database file nor any audit file at the path (a directory or an empty `--db` included), so a typo in `--db` no longer reports "valid: 0 entries". A database with no audit file says "No audit file found" and exits 0; `verify --json` has a new `audit_file_found` field. A trail copied without its database still verifies.
- `import` exits 3 when any episode could not be imported (it exited 0, even when all of them failed), and prints each failure on stderr under `--json` too.
- `since` and `until` on `Store.recall`, `Store.keyword_candidates`, `redirectable_ids` and MCP `recall` are read as times: an offset is converted to UTC (it was compared as text, so it was off by the offset), and a value that is not an ISO 8601 date or timestamp raises `ValueError` (it matched nothing, or everything). A date alone and a time with no zone mean what they did.
- `Store.record(timestamp=...)` stores the timestamp in the store's UTC form, and refuses one that is not a timestamp with `ValueError`. `import` still takes what an earlier version stored. An offset out of range ("+25:00", "-05:60") and a timestamp finer than a microsecond are refused, with and without a `state_key` (without a `state_key`, zeros past the sixth digit are taken). The check that a `supersedes` target is not newer compares instants too, so a pair whose older side was stored with an offset and reads older as text is now refused. Rows already stored are not rewritten, and `since`/`until` compare them as times whatever form they were written in.
- Taking `continuity_lock` twice on one thread raises `StoreError` where it hung forever, and `save_continuity`, `save_meta` and `validated_save_continuity` called inside `with store.continuity_lock():` are refused with nothing written. Another thread or process still waits. Where the lock is a no-op (Windows, a filesystem without locks) nothing changes. `StoreOperation` has a new value, `"continuity_lock"`.
- A `supersedes` link between texts with non-ASCII words is now judged on whole words, not the ASCII fragments of them, so a pair that passed on fragments can be refused ("Cafés move" no longer replaces "Café closed"). Pure-ASCII text is judged exactly as before.
- `token-add` and `token-revoke` keep the token file's mode, capped at owner read-write and group read, where they tightened it to 0600: a group-readable token file stays group-readable. An existing `.lock` file beside it keeps its own permissions.

### Added
- An episode can carry the label of the model that wrote it, so a memory that outlives a change of model can say which one wrote what. `record --model LABEL` or the `ANNEAL_MEMORY_MODEL` environment variable on the command line, `store.record(..., model=...)` in the library, and `ANNEAL_MEMORY_MODEL` in the MCP server's environment. It is stored as `metadata["writer_model"]` and read as `Episode.model`; a `model` key in your own metadata is left alone and is not read as a label. With none given there is no label: nothing is guessed, and an older episode has none unless its own metadata already had a `writer_model` key. It is a claim by whoever set it, not proof, and no trust decision reads it. Only `record` stamps it: imports keep the label a file carries and add none, and a team ledger's entries are stored as they came.
- Recall filters by tag and by model: `--tag`, `--tags` and `--model` on `search` (alias `recall`) and `episodes`, `tags` and `model` on `Store.recall`, `Store.keyword_candidates`, `search_episodes` and the MCP `recall` tool. Both match whole and case-sensitively, several tags mean all of them, and both apply before the limit and the count. Text output shows an episode's model when it has one. The store format is unchanged.

### Fixed
- A keyword with a non-ASCII capital (`search 'Москва'`, `search 'École'`) found nothing, even copied exactly from an episode. Such a keyword now matches whether the text holds the word in capitals or lower case. This is lower-casing, not full case folding: "Straße" still does not match "STRASSE".
- A `supersedes` link between two texts in Russian, Greek, Arabic, Japanese and other non-Latin scripts was always refused, and with `record --supersedes` nothing was saved.
- `export --format json` and `markdown`, and `stats`, took only the newest 100,000 episodes and reported success. They take all of them.
- `status` (CLI, `--json` and MCP) showed this week's audit entries as the trail's count, so the number fell to about 1 after each weekly rotation. It is the whole trail's, or "entry count unavailable" when the manifest cannot be read or a week is missing from disk or from the manifest. `AuditTrail.stats()` adds `week_entry_count`, and its `entry_count` can be `None`.
- `audit-repair` answered "there is nothing to repair" for a trail `verify` calls invalid, such as one with a sealed week missing from disk. It names what is wrong. It still cannot repair those two states.
- `token-add` and `token-revoke` run as root, or by another member of the token file's group, left a file the server could not read, so every connector answered 503. The owner and group are kept where the editor can set them, and it says so when it cannot.
- The advice printed when a `state_key` record is refused named commands that do not exist (`anneal state --unset`, `anneal trust`). It prints commands that run, with the store and the episode id.
- Episodes recorded from tool output or an external source were labelled only by MCP `recall`. `search`, `recall`, `episodes` and `get` label them, and `--json` carries `trust` and `origin`.
- A word search for a Greek keyword ending in capital sigma (`ΟΣ`) missed the word it was cut from.
- Docs: the library quickstart's audit-event handler reads `entry['ts']`; the old `entry['timestamp']` raised `KeyError` inside the callback, which is logged and swallowed, so the handler printed nothing.
- Docs: the scripted wrap in `MIGRATING_TO_4.md` writes the model's reply as UTF-8, which `save-continuity` reads; under a non-UTF-8 locale the old script lost a reply with a non-ASCII character and left the wrap open.
- Docs, integration guides, each run against its framework with a scripted model. LangGraph: a tool-calling reply is recorded from `message.text` (the old `content.strip()` raised on Anthropic block content), and the loaded memory and recalled episodes reach the model's system prompt (the model never saw them). CAMEL: the Workforce example imports `BaseMessage` (without it the end-of-run wrap raised and stayed open). OpenAI Agents: dynamic instructions take `(context, agent)`. Haystack: the post-run extraction skips messages without text and reads tool results from `tool_call_result`. Google ADK: `{memory_context?}` lets an agent on a new store run, and the MemoryService methods and memory tool are `async`.
- Docs: the LangGraph, pydantic-ai, LlamaIndex, CrewAI, Haystack and DSPy guides open a Store per call, or use `async def`, where the framework runs their code on another thread; the shared Store refused every such call and the lock they suggested did not help. DSPy's `WithMemory` no longer takes a `store`.
- Docs, integration guides, run again. Google ADK: the `MemoryService` example keeps one store per app and user and takes a directory, `AnnealMemoryService(db_dir)` (one shared store showed user B user A's sessions; a copy of the old example keeps its single database), the example creates its session, and the tool callback takes `tool_response` and records it with trust `tool`. LlamaIndex: recording is off while the wrap runs, so the loop ends (each reply became a new episode). LangGraph: episodes relayed from tools or external sources stay out of the system prompt, a recall that finds nothing clears the last one, block-list user content no longer raises, and the install line has `langchain-anthropic`. DSPy: the wrap calls the model the way 3.5 takes it, and a stand-in replaces the unconfigured retriever. CrewAI: the memory reaches the crew through `kickoff(inputs=...)`, and the script waits for the wrap before it exits. CAMEL: the install line pins `mcp<2`, and the RolePlaying loop ends on `CAMEL_TASK_DONE`. Haystack: the post-run block opens its own store and records tool results with trust `tool`, and the breakpoint section is gone (Haystack 3 has no `AgentBreakpoint`, so its example failed at import). OpenAI Agents: a tool that uses the store is `async def`.
- The docstrings of `continuity_lock` told callers to write the continuity file, or save, while holding it. Saving hung; a direct edit is set aside (one made before the database holds a first version is adopted).
- Docs: `verify` alone does not detect an edit to the newest audit entry, or entries cut off the end of the active file (a file cut to nothing is caught when the manifest records that it held entries). The `Store` thread note says one Store per thread, since a lock does not help.
- The README's links to the repository's own files, and its logo, were relative, so they led nowhere on the package page. They are absolute GitHub URLs.
- On the command line, a command that had committed its write and then could not print the result (stdout a full disk, or a pipe whose reader had gone) exited 1, or 120, so a caller that retried it recorded the episode twice. It now loses the unprintable lines and keeps its exit code. Reads, `export`, `prepare-wrap`, dry runs and refusals still fail when writing their output fails, as does an `import --json` with errors. `delete` no longer acts on an answer when its question could not be written.
- On the command line, a write that committed but whose audit event could not be written (a nearly full disk) printed a Python traceback and a `UserWarning` quoting a source line, about 25 lines, after the command had succeeded. Each warning is now one `Warning:` line. The library and the MCP server report as before. A command whose stderr cannot be written (its reader gone, a full disk) also keeps its exit code and its output, and loses only the lines meant for stderr: it exited 120, or 1 after a note such as `export`'s "Exported ..." line, with the work already done. A confirmation question that cannot be written is still not taken as answered. A command started with stderr closed no longer prints those lines into its stdout.
- An in-memory store (`Store(":memory:")`) that opened with no writable temporary directory, so with no place for its side files, could not tell its operator why no session could consolidate it: on a baton-protected store `prepare_wrap` failed reading a metadata file that cannot exist, and MCP `status` named a `sessions.claim_baton(...)` call on a path below `/dev/null` that no call can make. Both now say that no session can consolidate it, because it has no baton to claim, and what a new store needs. On a store without baton protection, `prepare_wrap` and `load_continuity` failed the same way; a wrap that names no session now works there, saved in the store's database. That save warns of no memory file left unwritten, and the MCP reply names none: it says the memory is in the store's database only. With the audit trail on (the default), writes on such a store still warn that the trail could not be written, naming a lock file below `/dev/null`: a plain `record` warns every time and its trail event is lost, while a continuity save or a `record` with an idempotency key queues its event in the store and, after the first warning, is quiet while delivery backs off. MCP `status` reports the trail incomplete. The `path` a library save returns is still the store's `continuity_path`, which no file is at. A wrap that names a session is still refused on such a store, and the refusal now says that `prepare_wrap` without a `session_id` works. A `TMPDIR` that names a directory no file can be made in when the store opens (no search permission, a full disk) counts as no temporary directory, so the store's side files no longer go to the current directory.
- A word search for a query with a longer contraction took its stem for a word: `dog didn't bark` looked for "didn" and "bark" and left "dog" out. The stem of `didn't`, `doesn't` and the like is no longer a search word, as that of `don't` already was not.
- A save retried with its idempotency key was refused, with "Nothing was written", when the first call had committed and the baton had passed to another session while the retry was checking, or the retry could not take the baton lock. It returns the replay of the committed save (`replayed: True`), as any keyed retry does.
- `copy.replace` (Python 3.13) on a `WrapStatusSnapshot` keeps the prepare id, as `_replace` does since 4.2.1.
- `anneal-memory search WORD --limit 0` said "No episodes matching" when there were matches. It prints their number. A `--limit 0` search of two or more words that only single words match (`search "dog Archie" --limit 0`) prints how many episodes it found, as the default limit does: "at least" that many when one of the words is in more than 5,000 episodes, of which it reads only the newest 5,000.
- A word search (`search` when no episode holds the exact phrase, MCP `recall` for such a phrase, `search_episodes`) matched a plain three-letter word inside other words: `dog cat` ranked "Read about dogma and education" first, said to match both words. Such a word (three letters, not written all in capitals, no digit, `_` or `-`) now matches as a whole word, which may carry a plural `s`: `dog` finds "dogs" and "hot-dog", not "dogma" or "hotdog". A word's edge is any character other than an ASCII letter or digit, so `café` still finds "Café". `SQL` still finds "PostgreSQL", also when the query holds it twice (`sql SQL`), and longer words match inside other words as before. `Store.keyword_candidates` and `Store.recall` are unchanged.
- `record --tags alpha --tags beta` kept only `beta`. Every `--tags` is kept, as on `search` and `episodes`.
- `record --tags` stored a tag that is not UTF-8, which no tag filter can then name. It is refused and nothing is recorded. A blank tag (`--tags "a,,b"`) and a repeated one are no longer stored.
- `search` (alias `recall`) and `episodes` ended in a traceback when the query, `--keyword` or `--source` was not UTF-8. They print an error and exit 1, as for `--tag`.
- An in-memory store opened from a current directory that had been removed put its side files nowhere when the program had set `tempfile.tempdir`. It uses that directory.
- On Windows, some printed commands quoted a store path or session id for a POSIX shell, so cmd.exe split `'C:\Users\Jane Doe\memory.db'` or `'my session'` at the space: the `complete:` line and the gated session of `wrap-status`, the cancel of a save refused for a deleted frozen episode, and the `baton claim` commands of `init`, `status`, `baton status`, MCP `status` and a `prepare_wrap` that may not consolidate. They are now quoted for the platform's shell.
- The printed `baton claim` commands named the store as it was given (`--db memory.db`), so a command pasted in another project's directory moved that project's baton. Each now names the store by the absolute path it was opened by. A store in memory (`:memory:`), which no command can open, is told the library's `sessions.claim_baton(<its continuity path>, ...)` instead, which works from any process while the store is open.
- A store opened through a symlinked database file (`alias.db` pointing to `real.db`) keeps its memory file, metadata and baton beside the name it was opened by (`alias.continuity.md`), but the commands it printed named the file the link points to (`--db /…/real.db`), whose sidecars are another set. The `baton claim` printed to a session that may not consolidate then moved the other baton and left the session refused. Printed commands now name the store by the path it was opened by, the file's own name kept as written, link included.
- A library caller that opened a store by a relative path (`Store("memory.db")`) and then changed directory had the store look for its memory file, metadata, baton and audit trail in the new directory while the database stayed in the first: a baton there could let a session consolidate the store, and audit writes failed. The same held for a store opened through a symlinked directory (`current/memory.db` with `current` pointing to `a`) once the link was moved to `b`: the open store, and the `baton claim` it had printed, then read and moved `b`'s baton. A store now takes its absolute path when it opens, with the directory resolved (a symlinked directory followed) and the file's own name kept, and keeps it for those files and for the commands it prints. No file name changes (opened by a relative or absolute path, or through a symlinked file), and `Store.path` still returns the path as given.
- The same on Windows: a store opened through a directory symbolic link or a junction now stays with the directory it opened.
- Two in-memory stores (`Store(":memory:")`) used in one directory shared their memory file, metadata, baton, audit trail and intentions, as files named `:memory:.*` in the current directory, so a baton claimed for one let a session consolidate the other, and a change of directory moved them. On Windows those names are not valid, and `prepare_wrap` on such a store failed. Each in-memory store now keeps these files in a private temporary directory of its own, removed when the store closes, is collected or the program exits; nothing is written in the current directory. `Store.continuity_path` gives the place while the store is open. `sessions.claim_baton` refuses with `FileNotFoundError` when the memory file's directory does not exist, so a claim printed for an in-memory store and run after the store closed no longer makes that folder again and reports success. A baton claim or release and a session's heartbeat no longer make a store's missing directory either.
- `anneal-memory --db :memory: init` reported a store that was gone when the command ended and printed a `baton claim` for it that failed. Every command but the MCP server now refuses `:memory:` and says why. Messages about an in-memory store name the library call (`store.wrap_status_snapshot()`, `store.wrap_cancelled(...)`) instead of a command line, which cannot reach it.
- Some printed commands named no store, so they acted on the default one: `audit-repair` in every audit message, `verify` in `status` (and MCP `status`), `migrate ack` in `migrate check`, and the `team-forget-key` and `unsupersede` a team import suggests. Each now names its store by its absolute path, and `team-forget-key` quotes the key: a POSIX shell read `west #2` as `west`. The `intention migrate-key` command for an old intentions file gives the file's absolute path, quoted for the platform's shell.
- A session id that starts with a dash (`-desk`) was printed into `baton claim` and `--session-id` commands that read it as an option and failed. They now print `baton claim -- -desk` and `--session-id=-desk`.
- Docs: the library quickstart said that `wrap_cancelled(force=True)` ends a wrap of the session that is gone. It ends whatever wrap is open; cancel by the token and prepare id instead.

## [4.2.2] - 2026-12-16

Patch release: fixes only, with no new arguments or fields and no file format change. All but two come from installing 4.2.1 from PyPI and using it from the README alone.

### Fixed
- `anneal-memory search "dog Archie"` printed "No episodes matching" when no episode held that exact phrase, though one held both words. It now lists the episodes that hold the single words, best match first, and says that the exact phrase was not found, which words it looked for, and how many each episode matched. An exact hit is printed as before, and a one-word search is unchanged. `search --json` still reports the exact phrase only, and so does the library's `Store.recall`, whose result counts the episodes that hold the phrase; the library's word search is `search_episodes`.
- A word search (MCP `recall` for a phrase no episode holds, `search_episodes`, and now `search`) skipped lowercase words of three letters, so `dog Archie` looked for "archie" alone and `dog cat` found nothing. A query left with fewer than two words now takes its three-letter words back. A query that has two longer words is read as before.
- A `prepare_wrap` refused because a wrap prepared under the consolidate gate is already open said that the wrap was "its preparer's to finish or cancel" and named no way to do it, even to the session that prepared it (after a wrap interrupted halfway, say). A call with that session's id is now told the exact cancel, with the wrap's token and prepare id, for the command line, MCP and the library. On a store that does not require the baton, only a library call passes that id on. Every other caller reads what it did before. So does the session itself when the wrap was opened with a caller's own token or under a lease, or by a version before 4.2, which gave it no prepare id.
- The MCP server logged a full traceback for a `prepare_wrap` refused because a wrap is already open. It is one warning line.
- `anneal-memory delete ID` whose standard input ends without an answer (from a script or an agent's shell) ended in an `EOFError` traceback. It now says that nothing was deleted and to pass `--force`, and exits 1.
- A command-line call that met a SQLite failure such as a full disk ended in a traceback. It now prints one `Error:` line and exits 1.
- Output piped into a command that stops reading early (`anneal-memory continuity | head`) printed a `BrokenPipeError` message or traceback. It now ends quietly, with exit code 1, or with the command's own code when it had already chosen one.
- The example code in the README, the library quickstart and six integration guides printed `[EpisodeType.DECISION]` where it means `[decision]`, on Python 3.11 and later.

## [4.2.1] - 2026-12-16

Patch release: fixes only, with no new arguments or fields and no file format change. The first three fixes below are faults in 4.2.0 that could lose or hide work without saying so; the first two need a process older than 4.0.7 on the same store. The Known limits under 4.2.0 still apply. Upgrade every process that wraps a store and restart its MCP servers.

### Fixed
- `prepare_wrap` with no episodes waiting ends the open wrap it found, but named it by its token alone: a wrap that a process before 4.0.7 had just prepared again under that token was ended instead. It now names the prepare id too, and leaves the other wrap open when the wrap it found has one. A wrap prepared by a version before 4.2 has none and is still ended by its token alone.
- A keyed `prepare_wrap` retry whose prompt can no longer be rebuilt said "Save it from the first prompt" for a key written by 4.0.7 to 4.1.0 too. Such a key holds no prepare id, so it cannot show that the open wrap is the one it prepared, and a reply saved on that advice could mark episodes it never saw as wrapped. It now says not to. Both refusals of such a retry say how to check the open wrap and cancel it by its token and prepare id.
- Team import: a fork the store holds is now reported when the only entry left of it is one whose branch is not known. A retire among those could go on hiding a ruling while the import reported nothing wrong.
- A save whose token or prepare id is not the open wrap's is refused as stale before the refusal that says which session prepared the open wrap, which showed a stale save how to cancel that session's wrap. On a store that requires the baton, a save from a session that does not hold it is still refused for that first. The stale refusal is a `ValueError`, not its subclass `SaveAuthorityError`.
- The refusals that tell a caller to cancel a wrap now name its prepare id, so the cancel they print refuses a wrap that has replaced the one described (anneal-memory#52): `WrapInProgressError` from `prepare_wrap` (CLI, MCP and library cancels with the token and prepare id that prepare returned), the save refused for an episode deleted or pruned after prepare, the save refused by the consolidate gate (which also says whose token it needs), and the keyed retry of a key written before 4.0.7 (check the open wrap with `wrap-status`, and cancel it by the token and prepare id that prints). A wrap prepared by a version before 4.2 has no prepare id, and each says it is cancelled by its token alone. Where the command line and MCP do not accept the prepare id (or, for the deleted-episode refusal, the token), the gate and deleted-episode refusals print the library's `store.wrap_cancelled(...)` call instead. Only these texts changed, not what is refused or accepted.
- The consolidate-gate save refusal reads the preparing session in the same snapshot as the prepare id, so a wrap replaced during the check can no longer lend the refusal its session or its lack of a prepare id.
- A save retried with its idempotency key while the first call was still committing could raise `No wrap in progress`, or refuse its own `max_chars`, though the first call had saved. It returns the committed save.
- `wrap-status` prints `--session-id` in the save command of a wrap prepared under the consolidate gate. Without it the command was refused.
- `Store.import_team_entries`: a record that omits its predecessor hash, offered without `chain=`, no longer passes the rule that a stored fork does not grow. `team-import` always passes the chain and was not affected.
- Team import: the recovery for a stored fork said the wrong branch had been deleted when the branch in the import had never had an episode here (its entries are acks, say). It now names both cases. A conflict that also refused a link no longer implies that importing again makes the link.
- `WrapStatusSnapshot._replace` keeps the prepare id, and `repr` shows it. `_replace` returned `prepare_id=None`, which means the wrap has none and is cancelled by its token alone. `_asdict` still holds the five tuple fields only.
- Docs: the README's cancel of a gated step and the two full `examples/` instruction files name the prepare id, and those files now make the cancel with token and prepare id the recovery itself (without them, inspect the open wrap and decide; only a wrap with no prepare id is cancelled by its token alone). The README, MIGRATING_TO_4.md, the library quickstart and the two command-line `examples/` files left the prepare id out of some saves and cancels. The README sent command-line users to `status` for a wrap's start time, which `wrap-status` prints.

## [4.2.0] - 2026-12-15

Minor release: every wrap `prepare_wrap` opens has its own id. `prepare_wrap` returns it, and a save or a cancel that passes it back acts on that wrap or on none (one exception, with an older version in the mix, is the last of the Known limits), so a late reply cannot overwrite the memory file, and a late cancel cannot end someone else's wrap, when another wrap was opened under the same token. It is a minor and not a patch because it adds an optional argument (`prepare_id`) to the save and the cancel in the library, the command line and the MCP server, and new fields to what `prepare_wrap` and wrap-status return. Nothing public is removed, and a call without the id works as it did in 4.1.

**Older versions on the same store.** 4.0.x and 4.1.0 still open the store, and can save or cancel a wrap this version opened, but they do not check the id: an older MCP server takes the `prepare_id` argument and ignores it, so a save or a cancel sent through it is checked by the token alone even when the id is wrong, and an older command line refuses `--prepare-id` as an unknown argument. A wrap an older version opened has no id, and this version saves or cancels it by its token. To get the protection, upgrade every process that wraps the store and restart its MCP servers.

On disk: one new `metadata` key, `wrap_prepare_id`, written with each wrap this version prepares. No table, row or file format changes. 4.0.x and 4.1.0 ignore the key: their status, save (by token alone) and cancel work on a wrap this version opened, and the key they leave behind after a save, a cancel or a prepare of their own names no wrap (it is bound to the wrap's token and start time, which each of those rewrites; the exception is the last of the Known limits).

### Added
- `prepare_wrap` returns `prepare_id`, an id new for every wrap whatever its token (`None` unless `status` is `"ready"`, and on a keyed retry of a wrap an earlier version opened). `validated_save_continuity(prepare_id=...)`, `save-continuity --prepare-id` and the MCP `save_continuity` argument `prepare_id` take it back; given, the save is refused with nothing written unless it is the open wrap's (a keyed retry of a save already committed still returns that save). The prepare package (the MCP `prepare_wrap` reply and the plain `prepare-wrap` output) carries a `Prepare id:` line and tells the agent to save with it; `prepare-wrap --json` carries `prepare_id`. `Store.wrap_started(prepare_id=...)` records one. A keyed `prepare_wrap` retry returns the first call's id, and is refused with `reason="wrap_closed"` when the wrap open under its token is not the one it prepared. A key written by 4.0.7 or 4.1.0 holds no id, so its retry checks the token and the prompt's fingerprint, as before; one written before 4.0.7 is refused, as since 4.0.7 (check the open wrap with `wrap-status`, cancel it, and prepare again with a new key). The README, the library quickstart, SKILL.md, `examples/`, MIGRATING_TO_4.md and the `docs/integrations` pages pass the id (anneal-memory#51; the 3.x "before" examples in MIGRATING_TO_4.md keep the 3.x call).
- A cancel takes the prepare id too: `Store.wrap_cancelled(prepare_id=...)`, `wrap-cancel --prepare-id` and the MCP `wrap_cancel` argument `prepare_id`, each beside the token (alone it is refused as an argument error). Given, the cancel is refused with nothing changed unless it is the open wrap's. Without it, or with it null, a cancel works as before. `WrapOwnershipError` carries `prepare_id` (the one given) and `actual_prepare_id` (the open wrap's, or `None`).
- wrap-status shows the open wrap's prepare id, so a caller who lost the prepare reply can check the open wrap and cancel that one and no other. It names the wrap open when you look, which may be another session's: cancel it only when you know it is abandoned. It does not show which prompt a surviving reply answers, so save a reply only with the id that came with its prompt: `Store.wrap_status_snapshot().prepare_id`, a `prepare id:` line in `wrap-status` (whose printed save and cancel commands now carry `--prepare-id`) and `wrap_prepare_id` in `wrap-status --json`, and a `Prepare id:` line in the MCP `status` reply (which does not print the token; the command line and the library give both). A wrap that has none (a process before this version prepared it, or it was opened without `prepare_wrap`) is shown as having none, with what that means: it is saved or cancelled by its token alone. `WrapStatusSnapshot` carries it as an attribute and is still a tuple of five, so code that unpacks it is unchanged.

### Fixed
- **A reply written for a cancelled wrap is refused against a later wrap opened under the same token, when the save carries the prepare id** (anneal-memory#47; the limit named under 4.0.7 and 4.1.0). Prepare A under a token, cancel it, record a second episode, and let a process before 4.0.7 prepare B under the same token: A's reply saved with A's `prepare_id` is now refused, B stays open and nothing is written. Saved without it, the reply is still kept against B with `episodes_compressed=2`, as before (see Known limits).
- **A cancel that names the prepare id no longer ends a wrap prepared again under the same token** (anneal-memory#49). Prepare A under a token and let a process before 4.0.7 cancel it and prepare B under that token: A's caller cancelling with A's token ended B, and B's work was lost. With A's `prepare_id` the cancel is now refused, B stays open, and the refusal says that the id is not the open wrap's, what that means when the token and the id came from one prepare (the caller's wrap is gone, so its cancel is already done), and how to end the open wrap if it really is abandoned. A save or cancel refused for a consolidation lease names the prepare id too in the retry it suggests. The id is compared under the write lock that ends the wrap, not by the start time it is bound to (two wraps can share a clock tick). By the token alone the cancel still ends B, as before (see Known limits).
- A cancel refused for another token (library, CLI and MCP) and a save refused for the wrong wrap said the cancel they offered, by the open wrap's token, refuses if yet another wrap has replaced it. By the token alone it refuses only a wrap with another token. They now offer the cancel with the open wrap's prepare id too (the library names it; the CLI and MCP point at `wrap-status`, which prints it), which refuses any other wrap, and say that a wrap with no prepare id is cancelled by its token alone.
- The `Store.import_team_entries` docstring said `chain=` takes every hash-verified line of the input. It takes the lines the caller's chain check accepted (acks and entries refused for their content included) and none it refused (a fork, a gap, a refused file): those go in `claims` alone. The code was right; the text now matches it (anneal-memory#48).
- The advice printed with a save refused for the wrong wrap, and with a keyed prepare whose sources moved, said a cancel by token refuses if another wrap has replaced the one checked. It refuses only if that wrap has another token; the text now says so.

### Known limits
- **Only a save that carries the prepare id is protected.** A save without it, or with it null (the 4.x call, which keeps working unchanged) checks the token alone, as before, and cannot tell a wrap from one prepared again under the same token. A wrap prepared by a process before this version has no prepare id, so the reply to it can be saved only by its token. The process that saves must be this version too: an MCP server before it ignores `prepare_id` and checks the token alone, and an earlier command line refuses `--prepare-id` as an unknown argument (save there by the token alone). Since 4.0.7 a prepare refuses a token already used on the store, so the reuse needs a process before 4.0.7 or a token first used before it. Requiring the id on every save would protect every caller but breaks the 4.x call: it is not built. Upgrade every process that wraps a store together, never reuse a token, and pass the prepare id.
- **Only a cancel that carries the prepare id is protected.** A cancel by the token alone, or with the prepare id null (the 4.x call, unchanged), still ends a wrap that a process before 4.0.7 prepared again under that token. A wrap such a process prepared has no prepare id, so it is cancelled by its token alone. The cancelling process must be this version too: an MCP server before it ignores `prepare_id`, and an earlier command line refuses `--prepare-id`. A process before this version that prepares again under the same token within the same clock tick as the wrap it replaces leaves that wrap's prepare id naming the new wrap (the id is bound to the token and the start time, which are then the same), for the save as for the cancel.

## [4.1.0] - 2026-12-15

Minor release: team import judges a whole ledger chain across imports, and wrap refusals name the right store and the right wrap. It is a minor and not a patch because `Store.import_team_entries` gains two optional arguments and two report keys, and `WrapInProgressError` gains `held`. Nothing public is removed. Calls that pass neither new argument are judged more strictly too: `Store.import_team_entries` raises `ValueError` for a record given before the predecessor it names, when that predecessor is in the same call, and it imports one branch, not both, of a fork inside one call. A retire entry's episode has new text. All are under Fixed.

On disk: one new table, `team_chain`, created the first time this version opens a store for writing. No existing table, row or file format changes, and 4.0.x still opens and writes the store: it ignores the table. What a 4.0.x process does not do is check a team ledger for a second branch across imports, so it can still take one and grow it. This version names such a split once it has seen the ledger lines that show it (see Known limits).

### Added
- `Store.import_team_entries` takes `chain=` (every line of the input that the caller's chain check accepted, in order, the ones that make no episode included) and returns `chain_refused` and `stored_forks`; with `chain` passed, a second branch inside one call is refused too. `claims=` takes the lines the caller refused (`{id, hash}`), which must not be in `chain` as well: none is imported, and no link is made onto an id one carries with other content.
- `WrapInProgressError.held`: `"partial"`, `"gated"`, `"bound"` or `None`, the kind of wrap that is open.

### Fixed
- `team-import` (v1 and v2 input): a ruling whose ledger id is in conflict in an import is no longer hidden by a link made in that same import. Another entry offered under a stored id was reported as a conflict and not stored, but a later entry naming that id in `supersedes` still linked onto the stored ruling and took it out of recall. The link is now reported in `links_refused`. When the store holds an entry under that id the link is not tried again by a later import; when it holds none (two entries in one import carried the id, so neither was stored), an import that brings one in together with the linking entry judges the link, as on a new store; an import that brings it in alone does not, and the link is then not made later either. A line refused as a fork, a gap or in a file refused whole is reported in `chain_problems`; when it carries an id with other content than the store or the rest of the import, it is reported in `conflicts` too and no link is made onto that id, so a `retire` in that import does not hide the ruling. Such a line stops no entry of a good chain. The entries that follow a conflicting entry in its chain are refused too, and an ack or a refused entry under a stored id counts as a conflict.
- `team-import` (v1 and v2 input): a second branch of a ledger chain is refused when it arrives in a later import. Fork detection saw only the entries of one call, so two imports with two branches off the same entry both came back clean. The new branch is reported in `chain_problems` and not imported; the branch the store holds still grows. The store now keeps the hash of every ledger line it took in a new `team_chain` table (acks and refused entries included, no content), so a fork is seen after a prune or delete too. An episode imported by an earlier version brings only its own line: a fork off an ack or refused entry above it is not seen until its ledger is imported again, and is then seen before anything of that import is taken. A fork the store already holds (taken before the upgrade, or by a process still on an earlier version, which checks no fork across imports) is named in `chain_problems` on every import while two of its branches hold episodes: each branch's entries and episodes, whether this import carries it, the author's entries whose branch is not known yet, and the `delete` that clears it. Until one branch is deleted and every entry's branch is known, none takes a new entry. A deleted entry is not imported again: check which branch is the author's and back up the store first. A process still on an earlier version still takes a fork and grows it: upgrade every process that imports into a store together.
- `team-import`: a retire entry's episode now reads `asks to retire <id>`, not `retired <id>`. The text is written before the link is judged, so it claimed a retirement that was refused or still waiting for its target. Episodes already stored keep their text, and a retire entry imported by this version gets another episode id than the one an earlier version gives it.
- `Store.import_team_entries`: a `chain` without a line for each record (its id with its hash), or with a line before its predecessor, is refused with `ValueError` before anything is written, and so is a record given before its predecessor in the same call when no `chain` is given. Each was judged too late or not at all: an entry that followed a conflict could be imported, and a `retire` among them could hide a ruling. A conflict is reported once, however often its line is given. `records` and `chain` may be iterators. `team-import` passes every record's line in order and is not affected.
- The MCP server now says on stderr when `tool-integrity.json` is missing: the tool description integrity check did not run and the server starts anyway. It skipped the check silently, though the README says the manifest is checked at server start. A present manifest behaves as before (nothing printed when it matches, the server stops when it does not), and stdout, the MCP transport, stays clean. The line is best effort: with stderr closed at launch or piped to a reader that is gone, it is dropped and the server answers as usual. The wheel ships the manifest; this covers a checkout or install without it.
- The library's `WrapOwnershipError` no longer tells the caller to cancel without `expect_token`. A scoped cancel that meets a different wrap now says to call `wrap_cancelled(expect_token=<that wrap's token>)` (keeping `session_id` for the caller's own gated wrap), which refuses if yet another wrap replaced it; a tokenless cancel can end a wrap that replaced the one the caller checked. When no wrap is open, the refusal says to treat the cancel as already done, not to "clear whatever is current". The CLI and MCP have said this since 4.0.7. It also no longer sends a library caller to `status` for the open wrap's start time (`Store.status()` carries only `wrap_in_progress`); it names `Store.wrap_status_snapshot()`, whose `started_at` is that time. A mismatch now says the token given does not match the open wrap, not that the wrap is "a DIFFERENT session"'s or "a different wrap": the caller's own token goes stale when it cancels and prepares again, and a mistyped one names no wrap at all.
- examples/agent-instructions.full*.example and MIGRATING_TO_4.md no longer say that an empty or over-limit refusal leaves the step open: a cancel may have closed it. They now say what AM-SAVE-REFUSAL-SCOPE says: run the step again only if its token still names the open wrap. The migration example's comment no longer offers a tokenless `wrap-cancel`. In the MCP example the operator's `wrap-status` names the server's store (`anneal-memory --db <the server's database> wrap-status`): run bare, it reads the shell's default store, which may not be the server's.
- A save refused by a lease or a moved identity version (`LeaseFencedError`) on the CLI now prints its cancel with `--db <absolute store>`. Without it, `wrap-cancel` acted on `$ANNEAL_MEMORY_DB` or the default store.
- `wrap-cancel --wrap-token` refused for a different wrap under the caller's own session no longer prints `--session-id` in its cancel. The token alone ends the caller's own gated wrap, and no quoting makes every session id safe for cmd.exe (`R&D` splits on `&`).
- `wrap-cancel --wrap-token` (MCP: `wrap_cancel` with `wrap_token`) refused for an ungated wrap now says the token does not match the wrap in progress, which may be another session's or one prepared since the token was issued. It said the wrap belonged to a different session, but the caller's own token goes stale when it cancels and prepares again.
- The partial-state recovery that `wrap-status` and `wrap-token-current` print, and the `wrap-status` that two `wrap-cancel` refusals point at, now name the store with `--db`. Run bare, they acted on the default store: following the recovery could clear partial state there and leave the one inspected stuck. The shared refusal text, which cannot know the path, prints the command with `--db <this store>` in its place.
- The refusal `prepare-wrap` (and `WrapInProgressError`) gives when a wrap is already open now says to cancel that wrap with the token its prepare returned, and that a token looked up later may be another wrap's. It offered a tokenless cancel, which ends whatever wrap is open when it runs.
- The refusal `prepare-wrap` (and `WrapInProgressError`) gives when the open wrap was prepared under the consolidate gate, or opened with a token its preparer holds, now says only that it is its preparer's to finish or cancel, or the operator's to end. It told the caller to look the wrap's token up with `wrap-status` and cancel with it, which ends such a wrap. A plain wrap's refusal is unchanged. A wrap whose state is partial (a crash or a hand edit, whatever its kind) is refused as partial: the text says it cannot be saved, points at `wrap-status` and gives the partial-only clear (`wrap-cancel --partial`), never the token cancel. `WrapInProgressError` carries `held` (`"partial"`, `"gated"`, `"bound"` or `None`), read in one snapshot with the start time it reports, so a wrap replaced between the reads cannot lend its kind to another's refusal.
- A `wrap_episode_ids` that cannot be decoded (bytes that are not UTF-8, an integer too long for Python, nesting too deep) is partial wrap state at every read of it. `wrap-status`, `prepare-wrap`, the save and `Store.load_wrap_snapshot` raised `UnicodeDecodeError`, `ValueError` or `RecursionError`, though `wrap-cancel --partial` could clear it. Episode `metadata` like that is skipped with the warning malformed JSON gets (one such row stopped every `recall` that met it), and a spores file like that is refused with `SporeError`, by `intention migrate-key` (`SporeStore.migrate_to_v2`) too.
- `wrap-cancel` (MCP: `wrap_cancel`) refused by a live consolidation lease now gives the library call with the condition the cancel named, `expect_partial=True` or `expect_token=...`, beside `lease_token`. It gave `lease_token` alone, which ends any wrap of that lease, a healthy one that replaced it included.
- A `prepare_wrap` retry with the same `idempotency_key`, sent while the first call was still committing, could be refused as a wrap in progress; it now gets the first call's result.
- `wrap-cancel --wrap-token` (MCP: `wrap_cancel` with `wrap_token`) refused for a token that does not match the wrap in progress now opens with that fact on every kind of wrap: the caller's own gated wrap ("which was prepared under your own session"), another session's gated wrap, and a wrap opened with a token its preparer holds (also when `--session-id` is given too). It called the caller's own gated wrap "a different wrap" and the others "NOT the one you named", which is wrong for a mistyped token. The gated and bound refusals still carry no recipe. The library's `WrapOwnershipError` says the same: the token given does not match the wrap the store holds.
- On Windows, a `--db` path in a printed command is now quoted when it holds a character cmd.exe or PowerShell acts on, such as the `&` in `C:\R&D\memory.db`. It was quoted only for a space, so the pasted command was cut at the `&`.

### Known limits
- **An older process can still import a second branch of a team ledger.** 4.0.x is not locked out of a store this version has opened. A `team-import` of v1 or v2 input on this version names the split, and the `delete` that clears it, while both branches hold episodes and the store has seen the lines that join them. It has not when the older process took a branch that leaves the shared entry through an ack (or a refused entry): until that branch's whole ledger is imported again on this version, an import of the other branch comes back clean, grows it, and makes its links, a `retire` included. After an upgrade, import each author's whole ledger again, the copies the older process imported included, before relying on a clean report. Upgrade every process that imports into a store together.
- **The reused-token limit under 4.0.7 is still open.** That entry says "until 4.1"; this release does not close it. A 4.0.6 or older process writing the same store records no wrap token it uses, so a reply written for its cancelled wrap can be saved against a later wrap opened with the same token. Upgrade every process that wraps a store together, and never reuse a token.

## [4.0.7] - 2026-12-11

Fixes to the wrap's token and keyed-retry checks and to what refusals advise, plus one tightening a library caller can hit: `prepare_wrap` refuses a `wrap_token` already used on the store with `ValueError`, nothing written, when the call would open a new wrap (a retry that meets the open wrap or an empty window keeps its earlier answer; see Fixed). One new `migrate check` entry (AM-SAVE-REFUSAL-SCOPE). No new API.

### Fixed
- **A reply written for a cancelled or saved wrap can no longer be saved against a later wrap opened with the same token.** `prepare_wrap(wrap_token=...)` let a caller reuse a token: prepare A, cancel it, record a second episode, prepare B with the same token, and A's reply then saved against B with `episodes_compressed=2`, marking the second episode handled though A's prompt never showed it. `Store.wrap_started` now records each token a wrap starts with (a `metadata` row keyed by the token's sha256) and refuses one already used with `ValueError`, nothing written; a minted token passed back as a caller's own is refused the same way. Tokens used before 4.0.7 are not recorded, and a 4.0.6 process writing the same store records none; the save's in-batch check of the wrap it validated against still refuses a reply raced by such a replacement.
- `migrate check` has a new entry, AM-SAVE-REFUSAL-SCOPE (keyed 4.0.7, the release that carries it), that corrects the 4.0.0 entry's suggested edit. That edit said any refused call leaves the step open to run again. A reply refused as empty or over the limit leaves the wrap as it was, open or not (the CLI and MCP refuse an empty reply before they look at the wrap: after a cancel they answered `empty memory file` and `text is required`; the length check runs after the token check, so a cancel landing between the two got the over-limit refusal with no step open), so the step is run again only if its token still names the open wrap (`anneal-memory wrap-status` prints it). For any other refusal, follow what the message says. The 4.0.0 entry is not rewritten: the manifest only appends.
- A keyed `prepare_wrap` retry no longer returns a different prompt than the first call. The key row's fingerprint is versioned and now covers every input the prompt is built from: whether the store prunes (it picks the prompt's sentence about recall; both values are hashed), the day the step is filed under (with `tz=None` that is the machine's zone at the call, so a zone change moved an `00:30Z` episode from December 10 to December 9), and the sha256 of the step's rendered log (a team snapshot import's `[stale: …]` mark on a frozen episode changed its text under the same id). A retry whose inputs moved raises `IdempotencyConflictError` with `reason="sources_moved"`. A key row written before 4.0.7 has no version and recorded none of these, so its retry raises the same refusal, and the wrap stays open. That refusal does not offer a save from the first prompt: a process before 4.0.7 records no token and can prepare again under the same one, so the token cannot show that the open wrap is the one the key prepared (a reply saved against such a replacement marked an episode its prompt never showed as handled). It says to check the wrap with `wrap-status`, cancel it by the token that prints, and prepare again with a new key. The row keeps digests only, no episode text.
- A save refused for a `wrap_token` mismatch no longer says to re-run `prepare_wrap`: a different wrap is open at that point, so `prepare_wrap` would refuse with `WrapInProgressError`. The message now says that if the reply answers the open wrap's prompt, it is saved again with the token packaged with that prompt (a mismatch can be a wrong token for a valid reply), and otherwise discarded; and that the open wrap ends when its own reply is saved or it is cancelled by its token. The cancel it offers names the store and that wrap's token (`anneal-memory --db <store> wrap-cancel --wrap-token <that wrap's token>`, after `wrap-status`; MCP: `wrap_cancel` with that `wrap_token`), which refuses if another wrap replaced the one checked; it said bare `wrap-cancel` after checking status, and a wrap that replaced the checked one in between was the one a tokenless cancel ended. The refusal raised when the token "now names a different wrap" (a cancel and a prepare again landing during the save) gives the same cancel advice.
- A scoped cancel (`wrap_cancel` with `wrap_token`, `wrap-cancel --wrap-token`) that meets a different wrap no longer tells the operator to retry without the token: that retry ends whatever wrap is open when it runs, and following it cleared a wrap opened after the refusal. Both surfaces (the caller's own gated wrap, and an ungated one) now say to re-inspect with `anneal-memory --db <store> wrap-status` (absolute path; it prints the open wrap's token) and cancel with that token, which refuses if yet another wrap replaced it. The library's `WrapOwnershipError` text is unchanged.
- A new identity version written during a save, with the same wrap still open, is now refused as `LeaseFencedError` with `reason="version_moved"`, the refusal a save started after that write already got, whose advice is to cancel that wrap by its token and prepare again on the new version. The version can be a save of the memory file or a `save_meta` that keeps its text byte for byte; the CLI and MCP refusal now says so (it said the memory file the step answers was no longer the current one). It was refused as the token "now naming a different wrap", whose advice (wait for that wrap's own reply to be saved, or cancel it) could not resolve it. A wrap prepared again on a later identity version in between is still refused as a different wrap.
- `save-continuity` without `--wrap-token` no longer points at `wrap-token-current`, and the README quickstart no longer fetches the token that way: it names whatever wrap is open now, so a reply to an earlier step could be saved against a later one and mark episodes it never saw as handled.
- docs/library-quickstart.md: the cleanup `wrap_cancelled(expect_token=...)` belongs inside the `ready` branch. Outside it the token is `None`, and a tokenless cancel can end another session's ungated wrap (one opened with a caller-supplied token refuses it with `WrapCancelBoundError`).
- MIGRATING_TO_4.md's first-wrap step and the `wrap-token-current` docstring no longer offer that command as the source of the save token, for the same reason.

### Known limits
- **Mixed-version writers on one store during an upgrade can still save a stale reply against a reused token, until 4.1.** A 4.0.6 process records no token it prepares under, so a 4.0.7 prepare does not refuse one it used: prepare A on 4.0.6, cancel it, record a second episode, and prepare B on 4.0.7 with A's token, and A's reply saves against B with `episodes_compressed=2`, marking the second episode handled though A's prompt never showed it. The save cannot tell A from B by token. A token first used before the upgrade is not recorded either. anneal-memory#32 (4.1: `prepare_wrap` returns a wrap id the save echoes) closes this.

## [4.0.6] - 2026-12-10

Fixes and one README correction, plus one tightening a library caller can hit: a retention day count must now be a whole number from 0 to 365000, and the `Store` and `AuditTrail` constructors check it (see Changed). No new API.

### Changed
- **The wrap prompt keeps less that something else can hand the next session.** `rolling.SYSTEM_TEMPLATE` no longer asks for every dated decision and the current state of every project: it keeps the few decisions that frame most of the work (every other decision is an episode, and `recall` finds it; on a store that prunes it says instead that old episodes are pruned and to keep a decision that still binds), the open threads one line each saying where the detail lives, and lessons no instruction or tool will surface, and it says to leave out what a tool or command can look up and write at most where to look. The save still checks nothing about the content, and the size cap and aim (26,000 and 20,000) are unchanged. On the seven replay days the first try fit the limit every time, with a mean file of 22,445 characters against 23,039 and 23,204 for the 4.0 prompt. `read_continuity` no longer calls the file "the compressed state of everything recorded so far".
- **The agent-facing text is smaller, and the mechanics moved to where they are read.** The stdio `tools/list` reply (request id 1, newline included) is 16,451 bytes, down from 26,739, and nothing else about the tools changed (names, argument names, types, enums and required lists are the same; a tool's description and its argument descriptions are shorter). A tool's description now says what the tool is and when to call it. How a wrap runs is in the `prepare_wrap` reply (it now says to call `save_continuity` with the reply and the token, that a refused save writes nothing and to follow its refusal, and to prepare again while steps remain); how `wrap_cancel` works is in its refusals, and `status` now says that a wrap started moments ago is probably a live peer's. `recall`'s paging and ranking rules are in its reply. The 16 `spore_*` / `intention_*` descriptions are one line each. `wrap_cancel` keeps its warning about a live peer session, and `delete_episode` is unchanged. `skill/anneal-memory/SKILL.md` is 8,545 bytes (from 12,197): the commands table became a line naming every tool and the operator-only commands, the wrap steps point at the `prepare_wrap` reply, and the listing description is the trigger only. The lean MCP snippet's body is about 1,380 bytes (from about 1,970): its wrap and staying-current paragraphs are one line each ("call `prepare_wrap` and do what its reply says"), and it now says what not to record. The tool integrity manifests and the public API snapshot are regenerated.
- **Retention day counts are checked when the store is built: a whole number from 0 to 365000.** `Store(retention_days=...)`, `Store(audit_retention_days=...)` (checked even with `audit=False`), `AuditTrail(retention_days=...)` and `Store.prune(older_than_days=...)` raise `ValueError` for a float (`1.5`, and also `30.0`), `True`/`False`, a negative count or a count past 365000. Before, a float or bool was accepted and used as days, the constructors accepted any value, and only `prune` refused a negative. A caller that passed a float now fails at `Store(...)`, not later. `None` still means keep all (episodes) or keep forever (rotated audit files), and in the library `audit_retention_days=0` still removes every rotated audit file older than now. Any integer type passes (`numbers.Integral`, so a NumPy integer too).

### Fixed
- **A pruned store's wrap prompt stops promising recall of every decision, whichever process runs the wrap.** The pruning variant of the prompt was chosen by the `retention_days` the running process was built with, which the MCP server and the CLI never pass. `Store.prune` now records in the database that it has removed episodes, and the wrap reads that. A store pruned only by an earlier version carries no mark until it prunes again, and a prune that runs after a wrap cannot change what that wrap left out.
- **Text that promised more than the code does.** `read_continuity`, the skill and the `recall` `limit` description now say pruned episodes are gone and how the default page budget works; `wrap_cancel` says a refusal says why (several give no recipe on purpose); the README, the `validated_save_continuity` docstring and the full examples no longer say every refused save leaves the step open.
- **The stdio server refuses an oversized line without reading it into memory.** The 10 MiB line limit was checked after `readline()` had read the whole line, so one long line (or one with no newline) cost the server its full length in memory, several times over: a 300 MiB line peaked at 1.4 GB resident on the code before this change (1.0 GB on v4.0.5, which read through a text-mode `readline`), and a long enough one could end the server. The line is now read in 64 KiB chunks and at most 10 MiB of it is kept; the rest of an oversized line is read and discarded, so the next line is still answered, and the error message is unchanged (same byte count). Measured: 300 MiB and 1 GiB lines both peak under 50 MB. The limit still counts the bytes of the stripped line, so whitespace around a line of exactly 10 MiB is still accepted. An oversized line made only of whitespace that `str.strip` drops but `bytes.strip` keeps (U+00A0, 0x1C-0x1F) was skipped as blank before and is now refused as too large. An oversized line that is also not valid UTF-8 is now answered "Message too large" rather than the UTF-8 parse error (both are `-32700`).
- **A retention day count far past a lifetime no longer prunes every episode on glibc.** Cutoffs are compared as strings against stored timestamps, and glibc's `%Y` does not zero-pad a year before 1000, so a cutoff that far back printed as `999-...` and sorted after `2026-...`: every episode looked older than it. `Store.prune(older_than_days=400000)` pruned every episode (measured on Python 3.12 / glibc 2.39: 1 of 1 pruned). Simulated with an unpadded year for 2026-12-09 (the bands move a day per day): 375082 to 666180 days pruned every episode, 666181 to 703799 pruned none, and the pattern alternates until 739959, where building the cutoff raised `OverflowError`. The audit trail's cleanup of rotated files built and compared its cutoff the same way (read from the code, not run on glibc). The bound (365000 keeps the cutoff in year 1000 or later) and the cutoff, its year always four digits, now live in one place (`_retention.py`), used by `Store.prune`, the audit cleanup, `prune --dry-run` and both `--audit-retention-days` flags.
- **`--audit-retention-days` refuses a negative or out-of-range count.** On `anneal-memory serve` and `python -m anneal_memory.server` (and `anneal-memory --audit-retention-days=N` with no subcommand), a negative count was read as "keep forever" and any count past 365000 was accepted. Both now get a usage line and exit 2. 0 still means keep forever for the flags.
- **`prune --older-than` refuses an out-of-range day count in one usage line.** On 4.0.5 a negative count raised a `ValueError` traceback (exit 1), and with `--dry-run` it counted every episode instead (`Would prune 1 episodes older than -1 days.`); a count past 739958 raised an `OverflowError` traceback with or without `--dry-run`; on glibc a count from 375082 (as of 2026-12-09; the threshold moves a day each day) could prune every episode (above). argparse now refuses anything outside 0 to 365000, including a digit string too long for Python to convert, before the store opens (exit 2). A non-number was already refused; its message now reads `invalid day count: 'abc'`.
- **`prune --dry-run` counts what the prune would remove.** It counted with a recall that did not know about team episodes an active snapshot key enforces, so a store with two such episodes printed `would_prune: 2` while the real prune removed 0. The preview now runs the prune's own selection (same cutoff, same team-protection clause): measured on that store, 4.0.5 printed `would_prune: 2` then `pruned: 0`, this release `0` and `0`.
- **A bad or too-large `--since` or `--until` is one line, not a traceback.** `episodes --since 5x` raised `ValueError` and `episodes --since 99999999999d` raised `OverflowError`, each out of the CLI; `episodes --until`, `search --since` and `audit --since` did the same. They now print `Error: Invalid duration: '5x'. ...` or `Error: Duration too large: '99999999999d'. Use a smaller amount.` (a long value is cut short in the message) and exit 1. `audit --since` is now checked on a store with no audit files too, where it used to be ignored. A valid duration is unchanged. Underneath, `parse_duration` raises `ValueError`, never `OverflowError`, for a duration too large to represent, and writes a result before year 1000 with a four-digit year.
- **`export` and `episodes --json` no longer fail on deeply nested episode metadata.** On Python 3.12, metadata nested about a thousand levels (980 ran, 990 failed), which the MCP server or the library will record, raised `RecursionError` out of both commands while indenting the output (on Python 3.13 the same 1000 levels ran). JSON output from the CLI nested more than 100 levels deep is now written on one line instead of indented; 100 levels is still indented. Not covered: metadata nested close to 10000 levels can still make a command that reads the episode exit 1 with a `RecursionError` traceback, and the exact depth moves with the Python version and how much stack is in use, so no number is promised. Measured on this release on macOS under `python -m anneal_memory.cli`, Python 3.12.13 and 3.13.13, at even depths: 9990 ran everywhere; `episodes --json` and `export` failed at 9992, `episodes` and `search` at 9994 (3.12) and 9996 (3.13); `Store.record` itself raised at 9998.
- **A request with `"id": null` is refused instead of silently dropped.** It is not a notification (JSON-RPC 2.0 section 4.1) and MCP forbids it, so the stdio server answers `-32600` with a null id and does not run it. A response with a null id (a `result` or `error` and no `method`) is still not answered. The remote server, which ran such a request, now refuses it the same way.
- **The MCP server no longer dies on a deeply nested line or a message that is not an object.** One stdin line of `[` repeated past the recursion limit raised `RecursionError` out of the read loop, and a line that parsed to anything but an object (an array, which is a JSON-RPC batch, or a number) raised `TypeError`; each ended the server. A bare JSON string was answered as a parse error carrying the string as its message. The deep line now gets a parse error (`-32700`), every non-object an invalid-request error (`-32600`), and the server keeps serving.
- **The stdio server answers a non-string `method` and a non-UTF-8 line, and its 10 MiB line limit counts bytes.** A `method` that is a list or an object (`[]`, `{}`) ended the server; an integer got `-32601`; one in a message without an id was dropped. Each is now answered `-32600`, with a null id when the message has none. A line that is not valid UTF-8 ended the server and lost the replies to good lines read in the same chunk; it now gets `-32700` and the server goes on. The 10 MiB limit counted characters, so a line of multi-byte text over 10 MiB but under 10 Mi characters was accepted; it is now refused with `-32700` "Message too large".
- **`verify_integrity` fails cleanly on a damaged integrity file.** A top level that is not an object, a `tools` value that is not an object, non-UTF-8 bytes, JSON nested past the recursion limit and an integer past the digit limit each return `(False, ["Failed to read integrity file: ..."])` instead of raising.
- **`anneal-memory import` refuses a malformed export file in one line.** A file whose top level is not an object (a list raised `AttributeError`), a non-UTF-8 file, JSON nested past the recursion limit, an integer past the digit limit, a `format_version` that is not an integer (a string raised `TypeError`; `1.0` and `true`, accepted before, are now refused too), an `episodes` value that is not a list, an entry in `episodes` that is not an object, and a path that cannot be read (a directory) each print one `Error: ...` line and exit 1, before the store opens and with nothing imported. Each of these but `1.0` was a traceback on 4.0.5.
- **Three more JSON readers stop raising on odd files.** `migrate`'s marker reader (documented never-raises) now reads JSON nested past the recursion limit as no marker. The reader the store uses for the meta sidecar when it reconciles its files now reads that, and an integer past the digit limit, as no meta. `Store.load_meta()` reads a sidecar or a stored meta row like that as the defaults instead of raising `RecursionError` or `ValueError`. `migrate check` no longer raises on an acknowledged version with a non-ASCII digit (`4.0.5²`) or a part thousands of digits long; only ASCII digits count now, so `4.0.٣`, which 4.0.5 read as 4.0.3, reads as 4.0.
- **The 4.0.5 note on the speaker name overstated it.** `(Phill 11-29)` is an attribution unless a deadline word comes shortly before it (`due (Phill 11-29)` is listed); `Phill said` suppresses a date only inside an "On ..." or "During ..." frame such as `On day one (11-30), Phill said ...`. Elsewhere a date with a forward cue (`Phill said ship by 11-29`) is still listed.

### Documentation
- The README's "Builders: start here" no longer calls flow-core an MCP server: it is wired in through Claude Code hooks and a command-line tool.

## [4.0.5] - 2026-12-03

Patch release: the stale date reader's attribution, count and speaker-name rules, after three review rounds. No API changes.

### Fixed
- **The attribution rules know one speaker name, and now say so.** `(Phill 11-29)` and `Phill said` read as attributions because the reader was built for one memory file; any other first name is listed, never hidden. The name lives in one constant (`_SPEAKER_NAMES` in `staleness.py`); a caller-supplied speaker list would be a public-API addition and is not built.
- **The stale reader's attribution and count rules read narrower, so fewer real deadlines hide.** A bare date `(11-30), he said` is an attribution only in a frame that opens "On ..." or "During ..." (at the start of a line, bullet or quote, or right after `. `, `: `, `; `, `! ` or `? `) (4.0.4's notes listed `(11-30) he said` as never a deadline; that held only in a frame like that). A count range like `10-12 people` is read as a count only before a plural count noun (`hours`, `weeks`, `years`), never before `year-end`; `10-12:30` is a time, not October 12; and `open-ended` inside backticks no longer closes an `extended` date.

## [4.0.4] - 2026-12-01

### Added
- **`delete_episode` is marked `anthropic/requiresUserInteraction` in the MCP tool list.** Claude Code (documented from 2.1.199) then shows that tool's permission prompt on every call, even in bypass-permissions mode, with no "don't ask again", and denies the call where no person can answer (`claude -p`, `dontAsk`). It works on this server as it is (the 2024-11-05 handshake): measured with a real interactive Claude Code 2.1.332 session in bypass-permissions mode and an unattended `claude -p` run in bypass-permissions mode against a scratch store (`dontAsk` is documented, not measured). Only Claude Code was tested; whether other clients honour the key is not documented or measured. Claude Code's docs say a user hook cannot approve the call, but an Agent SDK app's `canUseTool` callback can, and an agent with shell access can erase the same episode with `anneal-memory delete <id> --force` or a direct write to the database file, with no prompt. It stops an agent that calls the tool without asking; it is not a gate against an agent that has a shell. The integrity manifest's hash now covers a tool's `_meta` when it has one, so `delete_episode`'s entry in `tool-integrity.json` changed and a removed or altered key fails the check; no other tool's hash changed. A host that recomputes a hash from `tools/list` must include `_meta` for that tool: the `anneal://integrity/manifest` resource now carries a `covers` line saying what a hash covers and a `canonicalization` line giving the exact recipe (compact separators, sorted keys, non-ASCII written as lowercase `\uXXXX` escapes (a character above U+FFFF as its UTF-16 surrogate pair), SHA-256 of the UTF-8 bytes; before, it said only "deterministic sorted-keys JSON", which a host using raw UTF-8 would not reproduce). The manifest `version` stays 1, and `tool-integrity.json` is unchanged by this line. The CLI `delete --force` is unchanged.
- **`anneal-memory stale`, the `stale` MCP tool and `find_stale(text, today)`: the lines of the memory file that are past their date.** A line is listed when a clause on it names a date before the day read and also looks forward (says something is due, pending, asked, unknown or still to do). A date right after a completed-act verb (`landed 11-25`) is not a deadline when it has a year that is not after today, or falls in the last 30 days (an older year-less one still counts, since it can resolve to the wrong year; `extended 11-26` is the exception and stays a deadline unless the same clause says later on that the extension is open-ended), an as-of stamp (`as of 11-28`) never is, nor is a parenthesis that only attributes a date (`(Phill 11-29 22:38)`, `(see Standing, 11-29)`, `(11-30) he said`), and a past date on a line that only records history is not listed. The reader is plain text matching with no model and no dependency: it lists a question ("is this still true?"), never a verdict, and its limits (a year-less date more than about six months back reads as next year's; month names need a capital; a fixed list of completed-act verbs) are written in `anneal_memory/staleness.py`. `stale` takes `--today YYYY-MM-DD` (`today` on the tool) to read the file as of another day, and `--json` on the CLI. On a store with no memory file the command exits 1 like `continuity`; the tool answers that there is none yet. The MCP server now registers 25 tools. The wrap prompt is unchanged: a version that listed these lines to the model was replayed on seven real days against the 4.0 prompt and left the same number of listed lines (21 against 21 and 24), so it was not kept. The reader is also not precise: on 80 hand-labelled lines it listed 30, of which 3 were stale by date (the same 3 the first version found); most of the rest are standing rules and records that carry a date and a cue word. Treat its list as a checklist to read, not a verdict.

## [4.0.3] - 2026-11-30

Wording only. The package description, the module docstring and the CLI and server help now say "Memory you own for AI agents: a log of what happened, plus one file your own model rewrites a day at a time, every version kept." The old line ("Living memory for AI agents. Episodes compress into identity.") described the pre-4.0 design. No code changes. Released from v4.0.2 plus this wording commit; nothing else on main shipped in it.

## [4.0.2] - 2026-11-28

Two fixes to `validated_save_continuity`, found by the 4.0.1 README review. Both bugs are present in 4.0.1; each was reproduced by a test that fails on 4.0.1. No API changes. The README's save paragraph, which 4.0.1's PyPI page showed overclaiming, is corrected in this release.

### Fixed
- **A frozen episode deleted or pruned between `prepare_wrap` and the save was not caught.** The locked re-read compared the frozen episode-id list, not whether those rows still exist, so the save committed a reply that could carry erased content. The save now refuses, writes nothing and leaves the wrap open when any frozen episode is gone; cancel the wrap and prepare again.
- **A same-token cancel and prepare again landing between the save's two unlocked reads became its baseline.** The save read the memory-file version and then the prepare time, one after the other; a replacement between the two reads became the baseline, and the locked re-read could not see the change. The save now reads both, and the wrap, in one read transaction.

## [4.0.1] - 2026-11-28

Three fixes to `prepare_wrap` and `validated_save_continuity`, found by the 4.0 review. All three are present in 3.0.2 and 4.0.0; each was reproduced on a scratch store before it was fixed. No API changes.

### Fixed
- **A baton take could land between a save's baton check and its commit.** The baton is a file, the commit is SQLite's, and nothing serialised them: `baton claim --take` run from another process in that gap left a save committed under a session that no longer held the baton. A save that names a `session_id` now holds the baton lock (the one claims and releases take) from before its write lock until its commit, so a take waits for the commit. 0.9.13 tried a lock across the commit and withdrew it; its two objections are answered: the lock is released before the audit callbacks run (a callback may release the baton), and a failed unlock never fails a save that committed. Two windows stay open: where the platform or filesystem has no `flock` the lock is a no-op, and a save with `allow_sole_live=True` decides from the session registry, which registering a session does not lock. A save whose baton lock file cannot be opened is refused with `SaveAuthorityError` on a store that requires the baton, and goes on unlocked on any other.
- **A save validated its reply against one wrap and could commit another.** `validated_save_continuity` read the open wrap before it took the write lock and then compared only the token. A wrap cancelled and prepared again under the same caller-supplied token (`prepare_wrap(wrap_token=...)`) in that gap was closed by a reply checked against the old wrap's limit and episodes. The save now reads the wrap again under the write lock and refuses with `ValueError` when its prepare time, frozen episodes, limit, preparing session or memory-file version changed. A reply written for a wrap that was cancelled and prepared again under the same token *before* the save started is still indistinguishable from a reply for the new one: the token is the whole of what the save is given.
- **A keyed `prepare_wrap` replay returned the wrong slice numbers.** For a day cut into slices, the replay planned the step from its frozen episodes alone and returned `chunk` 0 of `chunks` 1. The key row now keeps the slice numbers and the replay returns them. A key row written by 4.0.0 has none, and its replay returns what it did before.

## [4.0.0] - 2026-11-28

**Breaking release.** Consolidation is now one method, a rolling rewrite, and everything that only served the old method is removed. Old stores open unchanged. Read [MIGRATING_TO_4.md](MIGRATING_TO_4.md) before upgrading anything that calls `prepare_wrap`, `validated_save_continuity`, the `crystal` tools, or the graduation and association commands.

### Changed
- **`prepare_wrap` opens one step of a rolling wrap.** The step is the oldest calendar day of unwrapped episodes (the day is cut in the machine's time zone, or in `tz=` / `--tz`; a very long day is sliced). It returns `{status, message, episode_count, pending_count, wrap_token, step}`, where `step` holds `day`, `chunk`, `chunks`, `episodes`, `steps_remaining`, `max_chars`, `memory_chars`, `system`, `user` and `prompt`: a fixed prompt filled with the current memory file and that day's log. A catch-up over N days is N steps in order, never one merged log.
- **The caller runs the prompt in a fresh context, with nothing else, and passes the model's whole reply to `validated_save_continuity`.** anneal-memory calls no model and stays model-agnostic. The prompt is fixed text, written for a mid-size model at low effort that sees the memory file and one day's log and nothing else.
- **`validated_save_continuity(store, text, *, wrap_token, max_chars, session_id, allow_sole_live, idempotency_key, lease_token, unattended, model)`** keeps the reply as the new memory file. It checks that the reply is a non-empty string, at most the step's limit (26,000 characters by default; `prepare_wrap(max_chars=...)` sets it and the save enforces the same one, kept with the wrap), and answers the step `prepare_wrap` opened: `wrap_token` is required, and a save without it is refused. It checks nothing else: no section layout, no markers, no evidence or pattern rules. A refused save writes nothing and leaves the step open. The result is `{path, chars, episodes_compressed, pending_count, content_hash, wrap_result}`.
- **The memory file is whatever the model wrote.** The first wrap after an upgrade runs on the store's existing continuity file as its seed. The seed may be over 26,000 characters; the prompt tells the model its current size and the limit.
- **`prepare-wrap` and `save-continuity` (CLI) and `prepare_wrap` and `save_continuity` (MCP)** follow the new calls. `prepare-wrap` prints the token and the prompt (`--json` gives them as fields) and still exits 3 on a downgrade. `save-continuity` takes `--wrap-token`, `--max-chars`, `--model`, `--unattended` and `--session-id`.
- Every earlier version of the memory file is kept (`identity_versions`, append-only), so a fact a rewrite dropped can be recovered. `history`, `diff` and `stats` now report what each wrap changed in the file (size, lines, and for `diff` a text diff of the newest wrap), read from the same wraps and versions 3.x wrote. They no longer print graduation, pattern or association numbers, and the matching `--json` keys are gone.
- `Store.load_continuity()` returns the stored text exactly as saved.
- `revert-wrap` undoes the wrap row, the identity version and the idempotency record, and the wrap's episodes are offered again; no episode is restamped. `WrapRevertReceipt` no longer has `pattern_state_exact`.
- `WrapResult` and `WrapRecord` keep their old count fields so that wraps written by 3.x still read. For a wrap made under 4.0 they are 0. `StoreStatus` lost `association_stats`.
- `Store.wrap_started` lost `section_schema` and `derive_roots`. `Store.wrap_completed` lost its graduation, citation, pattern, association and `section_sizes` arguments. A wrap that 3.x left open is closed with `wrap-cancel`, and its episodes are released.
- The hosted remote path (experimental): `orient` no longer carries a crystal index, and its read tools are `recall` alone.
- The README, the library quickstart, the integration guides, the bundled skill and the agent-instruction snippets are rewritten for the new method, and the README is much shorter.

### Added
- **`read_continuity`**, an MCP tool that returns the memory file (the `anneal://continuity` resource still works).
- **`tz=`** on `prepare_wrap` and `tz` on the MCP tool, **`--tz`** on `prepare-wrap`: the zone a day is cut in.
- **`--max-chars`** on `save-continuity` and `max_chars` on `save_continuity` (accepted only when it equals the step's limit), `--model` and `--unattended` on `save-continuity`.
- `Store.wrap_identity_texts(wrap_ids)`: the memory file each listed wrap saved, and `Store.wrap_identity_before_texts(wrap_ids)`: the file in force just before each, read-only. `diff` uses them. `Store.wrap_max_chars()` is the limit the open wrap's prompt stated.

### Removed
- **Graduation:** the `1x`/`2x`/`3x` pattern levels, citation and evidence checks, demotion, carry-forward, and the catastrophic-shrink gate.
- **Patterns and pattern associations**, and the Hebbian association commands (`associations`, `pattern-associations`, `graph`).
- **Crystals:** the crystal store, the MCP tools `crystal_recall` and `crystal_index`, and the `crystal` CLI group with its subcommands.
- **The Decisions wall and the evidence-tag rules.**
- **Drift probes** (`probe` with `add`, `list`, `retire` and `status`) and **the worth and outcome log** (`outcome`, `worth`).
- **Rederive** (State from commands: `derive` with `allow`, `revoke` and `status`, `continuity --rederive`) and `docs/rederive.md`.
- **Section schemas and section edit:** `Store(section_schema=)`, the schema names and `SectionSpec`, `set-schema`, `init --schema`, `Store.read_section` and `replace_section`. The memory file has no required sections.
- **Durable-fact sections.**
- `continuity --ref`.
- Exceptions that only the removed features raised: `ContinuityValidationError`, `SectionError`, `WrapSchemaMovedError`, `AssociationFormationOffError`, `CrystalError`, `CrystalConflictError`, `DeriveRefused`, `OutcomeLogBusy` and `ForeignOutcomeLogError`.
- Arguments of the old save and prepare calls that served those features, among them `affective_state`, `allow_shrink`, `allow_unlinked`, `carryforward_cold_days`, `crystal_store`, `compost`, `require_rederive` and `staleness_days`, and their CLI and MCP counterparts (`--allow-shrink`, `--allow-unlinked`, `--crystal`, `--require-rederive`, `--affect-tag`, `--affect-intensity`, `--staleness-days`).
- `retrieve_relevant` and `retrieve_patterns`. `search_episodes` stays.
- The rest of the names that left `anneal_memory.__all__` (the crystal, graduation, schema, durable, rederive, outcome-log and association types and functions), and the `Store` methods for drift probes, associations, pattern history and schemas. [MIGRATING_TO_4.md](MIGRATING_TO_4.md) names every one.

### Kept
- Capture and recall: `record`, `recall`, `search`, `episodes`, `get`, and the six episode types.
- Supersession and state keys, trust classes, `delete`, `prune`.
- The audit trail, `verify`, `audit`, `audit-repair`, and tool description integrity.
- The consolidate baton, leases, idempotency keys, `wrap-status`, `wrap-cancel`, `revert-wrap`.
- Spores and intentions.
- The MCP server (`record`, `recall`, `read_continuity`, `prepare_wrap`, `save_continuity`, `wrap_cancel`, `delete_episode`, `status`, `spore_*`, `intention_*`) and the hosted remote path.
- `export`, `import`, `team-import`, `team-status`, `team-forget-key`, and `migrate check` / `migrate ack`.

### Compatibility
- **No table is dropped and no row is deleted.** A 3.x store opens in 4.0 with its rows, and its current continuity file seeds the first rolling wrap. The old crystal file, if there is one, is no longer read.
- Episode version tokens are not changed by this release.
- After upgrading, run `anneal-memory migrate check`, then `anneal-memory migrate ack`.

## [3.0.2] — 2026-11-27

### Changed
- The compression guidance `prepare_wrap` delivers for the graduating (Patterns) section, and the bundled skill, gain one instruction: keep each operational lesson as an instruction with its mechanism and its checking clause (what to do, why it holds, how to check it), saying only what the episodes show, and never compressing a lesson into only a dated record or a conclusion. The line adds no format rule: where a lesson's words sit in a pattern line is unchanged, and the evidence checks read the same text they did before. An adopter who copied the skill into their own skills directory re-copies it to get the line. No store, format or API changes.

### Fixed
- Prose written after a pattern line's `[evidence: ...]` tag is now checked against the cited episodes, the way the quoted explanation inside the tag already was. Before, a line such as `name | 2x (date) [evidence: id "grounded quote"] — an unsupported claim` validated on the quote alone while the pattern summary and the crystal explanation took the text after the tag as the line's meaning, so a claim no check had read stood on a validated line. The text after the tag now has to share at least two meaningful words with a cited episode the trust policy admits (the rule the explanation follows), and text in a script other than ASCII letters fails, because that rule reads ASCII words only (an accented Latin letter that decomposes, such as é or ñ, is read as its base letter; ø, ł, ß and æ do not decompose and fail). A line that fails, or whose citation resolves to no episode, is handled as an ungrounded explanation is (demoted a level, or held at its earned level when it is a warm, load-bearing pattern) and the failed text is cut from it, so a demoted or held line does not keep it as its meaning; only `[no-contradicts]`, `[contradicts: ...]`, `[provenance: ...]` and `[[pattern_name]]` survive the cut, and a second pattern marker on the same line (a bullet or marker followed by whitespace, a name, a dated level token, and nothing after it but state markers) is left whole by the cut, while a second `[evidence: ...]` tag, closed or not, and everything after it is cut with the prose; the check itself reads the second marker as prose, so a line carrying one whose words no cited episode echoes is demoted. A failed suffix is never reported as a cross-session-overlap collision. A marker counts as one only when its body parses as its own form: `[no-contradicts]`, `[contradicts: name, name]`, `[provenance: ids]`, the state parentheticals such as `(carried-forward)`, and a `[[pattern_name]]` reference. Anything else after the tag, a `[contradicts: a sentence]`, a second `[evidence: ...]` tag or a `[renamed: ...]` or `[supersedes: ...]` written beside the tag instead of on a line of its own, is prose and is read. A tail with fewer than two words made of ASCII letters (a trailing `.`, a date, `(v2)`, a single word) is not checked. A caller that passes no episode content gets no grounding for either text, as before. Not closed here: two grounded words still clear the bar for a longer unsupported sentence, as they do for a quote; a line that carries three pattern markers keeps only the last one after a cut; names written inside `[contradicts: ...]` and `[[...]]` are not checked against existing patterns, and a `[provenance: ...]` written beside the tag is read as the composer's own; and the cross-session history and `pattern_history` still record the quote only. A felt-prose suffix that no cited episode echoes is the case this tightens: write it so one does, or put it inside the quote.
- `migrate ack` and `migrate check` read a local version whose segments separate with `-` or `_` (`3.0.1+ubuntu-1`, `3.0.1+ubuntu_1`) as the release itself, as they already did for `.`. Before, such an acknowledgement sorted below its release and left that release's entries pending. A separator-only or doubled-separator suffix (`3.0.1+_`, `3.0.1+ubuntu--1`) is not a local version and still does not acknowledge.

## [3.0.1] — 2026-11-25

### Added
- **The migration notice for the generation-3 store upgrade (`AM-GEN3-STORE`).** `MIGRATION_MANIFEST` gains an entry keyed 3.0.1, the release that first carries it, so `anneal-memory migrate check` names the install-everywhere-first step to an adopter whose acknowledged version is below it. The 3.0.0 wheel on PyPI does not carry this entry, so `migrate check` shows it only from a release that does.

### Fixed
- `migrate check` no longer lets a dev or pre-release acknowledgement hide the entry for its release. `migrate ack` on `3.0.1.dev0` leaves a `3.0.1` entry pending; before, the two compared equal.
- `migrate ack` refuses a final version ahead of a dev install: on `3.0.1.dev0`, `migrate ack 3.0.1` exits 1 and writes nothing, because acknowledging the release would hide entries added before it ships. A dev build's `migrate check` lists its own release's entries until that release is installed.
- `.postN` and local versions acknowledge their release: `3.0.1.post1` acknowledges the `3.0.1` entries.
- The 3.0.0 section says every release through 2.2.0 refuses a generation-3 store. The refusal first appears at 0.9.10; releases before it do not refuse a newer schema, so the notice tells adopters to upgrade them on the same rule.

## [3.0.0] — 2026-11-25

**Action required: upgrade every process that touches a store together, before you run any of them on the new version.** 3.0.0 is the first release of store schema generation 3. The first write-capable open by 3.0.0 (a plain `Store(path)`; the CLI's `record`, `prepare-wrap`, `save-continuity`, the stdio MCP server, an unattended consolidation) migrates a generation-2 store in place, after copying the whole store to `<db>.gen2-<UTC>.bak` (never deleted by anneal, and a full copy of the store, so it needs the disk space; a failed copy stops the migration and the open fails). The backup is the SQLite file only: restoring it goes back to generation 2 and loses what was written after the migration, but the audit log, the continuity and crystal files and the spore store are not rolled back with it. From then on every release from 0.9.10 through 2.2.0 refuses that store (releases before 0.9.10 do not) with "written by a newer anneal-memory schema (format_version 3 > 2)", for a read-only open as well as a write-capable one, and writes nothing; the audit trail stays valid. A second venv, a hook, an MCP config or a read-only replica server still on an older release fails at its next open until it is upgraded. Besides the plain open, these CLI commands are write-capable and so migrate: `status`, `wrap-status`, `wrap-token-current`, `team-status`, `trust`, `state`, `probe`, `baton` and `export` to a non-SQLite format. `read_only=True` opens never migrate: 3.0.0 reads a generation-2 store read-only (a replica server on 3.0.0 serves a generation-2 replica), so a read-only server can be upgraded first, and the writer after it. This is a MAJOR because an older release can no longer write the store, the same reason 1.0.0 was (schema generation 2). What changed since 2.2.0 is listed below.

### Added
- **A wrap can rename a pattern without losing its earned level: `[renamed: old_name -> new_name]`.** Before this, a renamed pattern entered the graduation bound as new and was cut to 1x, and its old name was reported in `omitted_patterns`. With the marker, the save reads the prior under the new name: the bound, the warm-hold gate, the cross-session history check and the omission and declaration audits all see the old line as the new one. Inside the save's batch, the old name's level record, grounding and pattern edges move to the new name (the same move as `Store.rename_pattern_association`), and its `pattern_history` row is copied to the new name, replacing any row a composted homonym left there (or removing it when the old name has none). The marker is a line of its own; one inside an evidence quote or other prose is not read. A rename is refused, and reported in `renames_rejected` with a reason, when the two names are the same, the old name is still in the text, the new name is not in a graduating section, the old name has no earned level or is not a pattern line of the memory the wrap replaces (a name left out earlier cannot be revived under a new one), the new name already has a level, a pattern line or a grounding record of its own, either name is being composted, or a name appears in more than one distinct marker (each of them is refused, a marker carried from an earlier wrap included); a marker that starts `[renamed:` but does not parse is reported too. A refused rename never fails the save. A marker whose rename is already on record (the old name has no level, the new one has) is skipped without a word, so a marker carried alone into the next wraps is a no-op; write each marker once and drop it after, since one beside a later rename of the same name refuses both. A marker indented or inside a fenced code block is not read. The save result carries `renamed` and `renames_rejected` only when a marker was applied or refused; the audit entry carries `renamed`. `revert_wrap` puts the level record, the grounding and the history back. Known edges: pattern edges are not undone by a revert (as with a compost); fences are read by a simple CommonMark subset, so an exotic opener (a backtick in a backtick fence's info string) can hide later markers, which then fail safe (the rename is not applied and the old name is reported omitted).

### Changed
- **The CLI's read-only commands open the store read-only.** `episodes`, `get`, `continuity`, `search`, `associations`, `pattern-associations`, `diff`, `graph`, `stats` and `history` no longer take the write lock, write an audit entry (a read through them is no longer logged in the audit trail) or migrate the store to a newer schema generation. `status` stays write-capable: its audit block reports the audit trail, which a read-only open does not open, so a `status` on a generation-2 store migrates it like any other write-capable open.
- **The save gate's reference floor against a slow shrink (the felt layer must hold 70% of the largest it was in the last 30 days) was released in 2.2.0** from a patch branch off v2.1.1; see its `## [2.2.0]` section below, which carries a correction about the crystallize-out credit.
- **The audit outbox delivers by claim and acknowledge (generation 3).** The events of a batched write are claimed in a short transaction, appended to the audit log outside any transaction, and acknowledged by a token-checked delete, so an `on_audit_event` callback may write the store, a process killed between an append and its acknowledge logs the event once (each entry carries `data.outbox_ref`), and queued events reach the chain in the order they were emitted. A queued event the append itself refuses five times, or that does not parse, is kept as a dead row and an `outbox_gap` entry in the chain names it; a failing sink (disk full, a locked or quarantined trail) is retried without counting toward that. A failed append waits a short backoff before its retry, and a row held by a process that died waits out its 60 s claim. ⚠ **Upgrade every process that touches a store together.** The first write-capable open of a store by this generation migrates it in place from generation 2 to 3 (a plain `Store(db)` open does, so a status check or a rollback pre-check that opens the store writes it; `read_only=True` never migrates). From then on every release from 0.9.10 through 2.2.0 refuses to open it ("written by a newer anneal-memory schema (format_version 3 > 2) … Upgrade anneal-memory"). A hook, an MCP config or a second venv still on an older release stops working on that store until it is upgraded.

### Added
- **MCP `recall` hints at a newer match.** (The library's `Store.recall` and the CLI `search` are unchanged.) When a relevance-ranked keyword recall lists first an episode that a newer episode also matches (an episode saying a feature was built and not merged, above one saying it is live), the reply ends with one line naming the newest such match by id, type and time, and whether it is on the page, and says to read the newest match first (`order="newest"`). It is a hint only: nothing is reordered, no episode text is quoted, and an episode recorded from a tool or an outside source is never the one named. First page only; the multi-word fallback carries it too, naming only a match that hit at least half the query's words (and two); a call ordered newest-first, one with `offset`, and one with no newer match do not. "Newer" is strictly later by instant (`Z`, `+00:00` and an offset compare as what they are; the same instant is not newer, whatever the ids). Superseded episodes are not candidates, as in the list itself. When more newer episodes than the scan reads are all from tools or outside sources, the line says so and names none.
- **The spore layer under its new name, INTENTION: an additive public surface; every `spore` name is unchanged and not deprecated.** (Released in 1.0.7 from a patch branch off v1.0.6; see its `## [1.0.7]` section below.) `IntentionStore`, `IntentionType`, `IntentionError`, `IntentionApply`, `IntentionApplyResult`, `IntentionOp`, `IntentionDict`, `intention_version`, `INTENTION_VERSION_EXCLUDED` and `normalize_intention_field` are aliases of the `Spore*` objects (`IntentionStore is SporeStore`). `SporeStore(path, *, id_prefix="spore")` gains a keyword-only `id_prefix`: the default mints `spore-NNN` exactly as before, `id_prefix="intention"` mints `intention-NNN`. Reading is not affected by the prefix: `get`, `update`, `touch`, `descend`, `ascend` and `delete` find a record by either spelling (`spore-007` or `intention-007`), an exact spelling wins when a store somehow holds both, and the counter runs across both prefixes so a number is never reused. MCP gains eight tools beside the eight `spore_*` ones, on the same store file: `intention_add`, `intention_get`, `intention_list`, `intention_touch`, `intention_update`, `intention_close` (the new name for `spore_descend`), `intention_promote` (for `spore_ascend`) and `intention_surface`; they take `intention_id` where the spore tools take `spore_id` (the server also reads `spore_id` on the intention tools that take an id, though their schemas advertise only `intention_id`), and `intention_add` mints `intention-NNN` ids. CLI: `anneal-memory intention <add|get|list|touch|update|close|promote|surface>` is an alias group of `anneal-memory spore <...>` (it also takes `descend` and `ascend`). The tool count is 25 (the original 17 are unchanged by name and input schema; the eight `intention_*` tools are additions). Known edges: the store file is still `<stem>.spores.json` (no second file is created, and none is read); `IntentionApply` keeps the field name `spore_id`; the library's store errors and the CLI's text still say "spore" (the `intention_*` tools word their own replies "intention", but a store error that reaches them unwrapped, such as an unknown id passed through to the store, still says "spore"); the module is still `anneal_memory/spores.py`.
- **A spore's `next` accepts `YYYY-MM-DDTHH:MM`** (local time, no zone, minute precision), due at its minute; `germination_tier`, `list_open`, `surface` and `touch` take an optional `now` (released in 1.0.4 from a patch branch off v1.0.3; see its `## [1.0.4]` section below).
- **`SporeStore.add` / `update` / `apply` carry `on_event` and `check_by` as two more opaque agenda keys** (released in 1.0.6 from a patch branch off v1.0.5; see its `## [1.0.6]` section below). Stored verbatim only when truthy, cleared by `None` or `""`, never interpreted or validated; both are strings.
- **`SporeStore.add` / `update` / `apply` carry `recur` and `recur_anchor` as two more opaque agenda keys** (released in 1.0.5 from a patch branch off v1.0.4; see its `## [1.0.5]` section below). Stored verbatim only when truthy, cleared by `None` or `""`, never interpreted or validated; both are strings.
- **`SporeStore.add` / `update` / `apply` carry `target`, `attention` and `germinated` as opaque keys** (released in 1.0.3 from a patch branch off v1.0.2; see its `## [1.0.3]` section below). Stored verbatim only when truthy, cleared by `None` or `""`, never interpreted; `germinated` takes a string or a JSON object.
- **`Store.revert_wrap(wrap_id, *, reason, actor="", lease_token=None)` undoes the newest completed wrap, so the next `prepare_wrap` offers its episodes again.** For a caller that rolled back an unattended consolidation: restoring the memory text alone left the wrap committed and its day never offered again. One transaction removes the newest `wraps` row (archived in the new append-only `wrap_reverts` table), its graduation and drift rows and its grounding rungs, puts `pattern_levels` and the `pattern_history` rows the wrap's save touched back exactly (from the new `wrap_undo` rows each save writes, only the newest wrap's kept), removes a save-idempotency record that names the wrap, deletes the supersession links the wrap's save recorded, puts back the `pattern_grounding` a compost deleted, and in a generation-3 store appends an identity version carrying the previous text and projects the files. A `wrap_reverted` event goes into the hash-chained audit trail with the reason and actor. Returns a `WrapRevertReceipt`; a second revert of the same wrap returns the earlier receipt with `already_reverted=True`. `wraps.id` is AUTOINCREMENT, so the reverted id is never given to a later wrap. Refused with `WrapRevertRefused` (`.code`: `not_latest`, `unknown_wrap`, `wrap_open`, `identity_moved`, `no_prior_identity`, `no_identity_version`, `episodes_gone`) with nothing changed; `allow_missing=True` reverts although some of the wrap's episodes were pruned or deleted since. The receipt's `pattern_state_exact` is False when the exact undo rows were missing. CLI: `anneal-memory revert-wrap WRAP_ID --reason TEXT [--actor NAME] [--lease-token T] [--allow-missing] [--json]`, exit 3 on a refusal. Known edges: a wrap saved before this release, or a second revert in a row, has no undo rows, so its `pattern_history` stays as the wrap wrote it (a redo with reworded evidence can be demoted `cross-session-overlap`); Hebbian and pattern-association weights, concept generations a compost bumped and crystal state are not undone; a change to `pattern_levels` or `pattern_history` made between the wrap and its revert (a rename, a seed) is overwritten by the restore; the first wrap of a store cannot be reverted.
- **`Store.outbox_requeue(row_id)` returns a dead audit-outbox row to the queue.** A row the flusher could not deliver within its attempts is retained as `dead` with its gap marker in the audit chain; this is the way back. The row goes `pending` with a fresh attempt budget and the call ends with a flush, then returns the row's state: `"delivered"`, `"pending"`, `"claimed"` or `"dead"` (a row that fails again warns on its failed attempts but not on its final death once its marker is in the chain, so the return value is the signal). Its entry lands in the chain after the rows delivered past it, under the ref its gap marker named. Refused with `StoreError` (nothing changed) for an unknown row, a row that is not dead, a row a flusher holds under an unexpired lease, and inside `_batch()`. Store method only; a CLI verb waits for an operator who needs it.
- **Keyword recall ranks by relevance.** `Store.recall(order="relevance")` (default `"newest"`, unchanged) lists the same keyword matches ranked by how much each is about the keyword: a BM25-shaped score in SQL (occurrences, saturated and normalised by the episode's length against the store's mean) plus a boost when the keyword is in the episode's opening, newest first among equals. The length reference is a fixed 1,000 characters, so a score depends on its own episode only and a non-matching write never reorders the matches between pages. It only reorders: `total_matching` and the set paged with `offset` are the same under both orders. Without a keyword the order stays newest first. No index, no schema change, no dependency.
- MCP `recall` gains `order` (`"relevance"` | `"newest"`). With a (non-empty) keyword it now defaults to relevance and a page of up to 20 episodes that stops before about 24,000 characters of content (whole episodes, at least one; 100 otherwise, as before; an explicit `limit` is honoured as given); the reply says which matches the page holds of how many and the `offset` of the next page, and each episode carries a short reason it matched (`keyword 3x, in its opening`). The `limit` schema no longer advertises `"default": 100`, which a client that fills defaults would send and so skip the page bound. Reason: on 2026-10-25 a recall of a client's name returned 64 whole episodes (92K characters) newest first, the episodes about the client under newer records that named it once, and the model reading it invented the rest.
- The same character budget bounds the word-by-word fallback (a multi-word keyword with no exact phrase) and the "Also matching by words" entries when no `limit` is passed; the fallback honours `order="newest"`. A ranked page with episodes recorded from tools or outside readers says they are listed after the rest, under their label. `order: null` reads as no order.
- CLI `search` gains `--order {relevance,newest}`, default relevance.

### Fixed
- **The CLI reads a timed `next` by the minute, and a zone-aware `now` dates `seen` by the local clock.** Against 1.0.4: `spore list` and `spore surface` read a `next` of `YYYY-MM-DDTHH:MM` by its day, so it counted as due from midnight of that day rather than at its minute (`touch` and the MCP server already read it by the minute). A zone-aware `now` is converted to local time once per call, so `germination_tier`'s seen age and the `seen` that `touch` stamps use the local date (1.0.4 used the zone's date).

## [2.2.0] — 2026-11-24

A minor release of the save gate, cut as a patch branch off v2.1.1: main's other unreleased work (the generation-3 audit outbox and store migration, `revert_wrap`, `outbox_requeue`, relevance-ranked recall and the MCP newer-match hint that rests on it) is not in this release and stays under `[Unreleased]` on main (released in 3.0.0). No schema or format version changes.

### Changed
- **The save gate adds a reference floor against a slow shrink.** A store whose schema has a felt (`narrative-timeless`) layer already refused a save that dropped the felt or identity (`graduating`) section below half of the save before it; a layer that lost a third each night passed every check. Now the felt layer must also hold `REFERENCE_FLOOR_PERCENT` (70) of the largest it was in the last 30 days (`anneal_memory.continuity`). The identity layer is not floored: it is pruned by design, and replayed on a real store's nightly history it fell below the floor on about a quarter of nights even with crystallization left uncounted; the roles are one tuple, `_REFERENCE_FLOOR_ROLES`. The reference counts only what should still be there: characters that crystallized out since are subtracted. `allow_shrink` lifts the floor, like the rest of the gate, and a section it lets below its reference starts its record again from that save, so a deliberate diet is not refused against its old size for 30 days; other sections keep theirs. The record is a `section_mass_log` key in the continuity meta (per-role character counts of the felt layer and the crystallize-out credit, written in the save's own transaction, so a save that fails writes neither): one entry per calendar date (the day's largest size), read over the last 30 days, at most 60 entries kept, only the felt role stored, and written only for a store with a felt layer. A store with no record yet is checked against its last saved continuity. No schema or format version changes; an older version reads the key as an unknown meta field and carries it along. Because the largest includes the save before this one, the floor also caps what a single save may lose (a save-to-save floor of the same percentage), which is stricter than the 50% check beside it. A refusal names the layer, its size, the reference and when it was recorded.
- *Correction, added on main after the release (the section above is otherwise the tag's text):* the felt layer earns no crystallize-out credit. The only role that can earn credit is `graduating`, which the floor does not guard, so the log's credit is never written and the reference is the largest felt-layer size in the window with nothing subtracted. The subtraction takes effect only if a crystallizing role is added to `_REFERENCE_FLOOR_ROLES`.

## [2.1.1] — 2026-11-24

A patch release of the experimental remote server only: `orient`'s reply changes. The library, the CLI, the stdio MCP server and the on-disk format are those of 2.1.0.

### Experimental (not part of the frozen public surface)
- `orient`'s reply now opens with a framing paragraph (`ORIENT_FRAMING`): the memory is its owner's and its agent's, a first person inside it is that agent's voice, and the reader is its own mind. The `Sections below start with a line ending [TAG] ===` line, which 2.1.0 had first, is now the third line (after the framing and a blank line).
- After the continuity, `orient` adds a section `=== crystal index [TAG] ===`: one `name: clause` line per live crystal, the `crystal_index` tool's rows, so a chat can `crystal_recall` by name. The section is cut by whole lines to the room the reply cap leaves after the continuity and seeds, and to `MAX_CRYSTAL_INDEX_ENCODED`, with a last line saying how many were left out; the continuity and seeds are never cut. A store with no crystals has no section; one whose crystal store cannot be read has a one-line section saying so, and `orient` still answers. The continuity file is followed by this section, then the seeds (the 2.1.0 entry below says seeds come straight after the continuity).

## [2.1.0] — 2026-11-24

A minor release of the experimental remote server only: `anneal_memory/remote.py` and `anneal_memory/remote_oauth.py` as they stand on main, plus `orient`. The library, the CLI, the stdio MCP server and the on-disk format are those of 2.0.1. Cut from a branch off v2.0.1, not from main: main's other unreleased work (the generation-3 audit outbox, `Store.revert_wrap`, `Store.outbox_requeue`, relevance-ranked recall, the timed-`next` CLI fix and the store format change they bring) is NOT in this release and stays under [Unreleased] on main (released in 3.0.0).

### Experimental (not part of the frozen public surface)
- `anneal_memory/remote.py` gains an optional one-user OAuth 2.1 front (`serve --oauth-issuer https://host`, module `anneal_memory/remote_oauth.py`) for MCP clients that accept only OAuth, such as the Gemini app's custom apps. It can hand out only a token the server's token file already holds; the first exchanged code pins its redirect URI.
- The OAuth front also accepts the claude.ai and ChatGPT connector callbacks (only their documented paths on `claude.ai` and `chatgpt.com`), so those connectors can use a URL with no token in it. The redirect pin is now per connector token (`<token file>.oauth-redirect.<name in lowercase>`): after its first exchanged code a token is accepted only for the redirect it pinned. A server-wide `<token file>.oauth-redirect` pin written earlier still binds every connector; rename it to `<token file>.oauth-redirect.<name in lowercase>` (for a connector named `Gemini`: `tokens.oauth-redirect.gemini`) to make it that connector's pin only. A `resource` naming the server's bare origin is accepted beside its `/mcp` URL.
- The OAuth front issues a sign-in code only while the operator has opened sign-in: `python -m anneal_memory.remote oauth-window --token-file F [--minutes N]` (1 to 60, default 10) writes `<token file>.oauth-window`, and `--close` removes it. The first completed sign-in deletes the file, so one opening allows one sign-in; a missing, expired, garbled or more-than-an-hour-ahead window is closed, and the sign-in page then says so instead of asking for a token. Registration, metadata and `/token` are not gated. **A server upgraded to this refuses every sign-in until the operator opens a window.**
- `remote.py` reads a chunked request body (exactly `Transfer-Encoding: chunked`, no `Content-Length` beside it), under the same size cap and deadline as a sized one; a proxy forwards an HTTP/2 request with no length that way.
- `remote.py`'s `read_continuity` starts with a one-line replica age when a `replica.json` manifest sits beside the served db: when the operator's machine last confirmed the copy current (its `verified_at`), and `STALE` past an hour. A db with no manifest answers as before.
- `remote.py` logs one line per response it sends (status, method, a known path or its length, Host, User-Agent), and `/token` logs the shape of the grant; no query, token, code, verifier or secret is logged.
- **`remote.py` gains `orient`, the tool a new chat calls first.** It returns the continuity file (with the replica age line, as `read_continuity` gives it), then each file given with `serve --seed PATH` in the order given. Each section starts with a line `=== continuity [TAG] ===` or `=== seed: <file name> [TAG] ===`, where TAG is 32 hex characters, fresh on every call and named in the reply's first line, so a section line copied into the continuity file cannot pass for a seed. `orient` takes no arguments and refuses any. Its description and the server's `initialize` instructions both say to call it first in a new chat; it is listed with the read-only annotations. `--seed` is repeatable, up to `MAX_SEEDS` files of at most `MAX_SEED_BYTES` bytes each, UTF-8, not empty, with distinct file names holding no control or line-break character, and together at most `MAX_SEEDS_ENCODED` bytes as the reply encodes them (the error names the largest); a seed that breaks one of those, or cannot be opened, stops the server from starting, and so does an `orient` text (the continuity file as it would be served at start, plus the seeds) that would not fit under `MAX_REPLY_BYTES` less `ORIENT_ENVELOPE_ROOM`. Each call measures its own whole reply, the caller's id included, and one over `MAX_REPLY_BYTES` fails with an error saying so. Seeds are opened read-only on every call, following any link in their path as it is then, so an edit or a swapped link shows at the next call; a seed whose size or times change while it is read is read once more, then refused as changed (replace a seed by rename; a same-size rewrite inside one tick of the filesystem's timestamps is not seen); a seed that goes bad after the start fails that `orient` call with an error naming the file (never its directory), and `read_continuity` keeps answering. `make_server` takes `seeds=`. Without `--seed`, `orient` returns the continuity file alone.
- `remote.py` refuses a request whose JSON-RPC `id`, as JSON, is longer than `MAX_ID_BYTES` (400, `-32600` "Invalid request: id too long", with a null id). Every reply echoes the id, so an unbounded one could put any reply, an error included, over `MAX_REPLY_BYTES`.
- `capture`'s attribution is unchanged and now pinned by tests: each outbox line's `connector` is the name of the token that authenticated the request, and a `capture` call carrying any argument besides `content` and `episode_type` (a `connector`, `client`, `source` or `agent` among them) is refused with nothing written.

## [2.0.1] — 2026-11-15

A patch release: manifest text, one docstring and documentation. No behaviour, file format or function signature changes. One visible effect: `anneal-memory migrate check` (and `pending_migrations`) now reports one new proposal, `AM-SPORE-SCHEMA-V2`, to a store acknowledged at 2.0.0 or earlier.

### Fixed
- **The migration manifest's 1.0.2 entry is restored to its shipped text, and the 2.0 notice is a new entry.** 2.0.0 rewrote the published `AM-FORMATION-OFF` (1.0.2) entry in place to carry the corrected removal timeline and the `migrate-key` notice, which hid both from an adopter who had acknowledged 1.0.2 and mis-stated what 1.0.2 had said. The entry is restored to its shipped text, and a new entry, `AM-SPORE-SCHEMA-V2`, keyed 2.0.1 (the first release that carries it; an adopter who acknowledged under 2.0.0 sees it too), says the open rows now live under `intentions`, how `anneal-memory intention migrate-key` converts a store once, and that the 1.0.2 deprecations are removed no earlier than a later MAJOR release. `pending_migrations("1.0.7")` returns it.
- **`allow_unlinked` is a 0.9.26 deprecation, not a 1.0.2 one.** The [2.0.0] bullet below that begins "The 1.0.2 deprecations are NOT removed in 2.0.0" lists it among the 1.0.2 deprecations; it was deprecated (a no-op) in 0.9.26, and the `AM-SPORE-SCHEMA-V2` entry says so. The [2.0.0] section below is left as it shipped.
- The `validated_save_continuity` docstring said `affective_state` is "Removed in 2.0"; it now says it is removed no earlier than a later MAJOR release, as the 2.0.0 CHANGELOG states.

### Docs
- `docs/stability.md`, On-disk format: names `<stem>.spores.json` and its `intentions` key (schema 2) as a public document, which the [2.0.0] section cites it for.

## [2.0.0] — 2026-11-12

**Action required: run `anneal-memory intention migrate-key` once on every spore/intention store before using 2.0.0.** A schema-1 store (open rows under `spores`) is refused by 2.0.0 with the command that converts it; the command copies the file byte-for-byte first, converts it in place under the store's own lock, and verifies the result. Use `--dry-run` to see what it would do. This is a MAJOR because the stored document is public (see `docs/stability.md`, "The files on disk"), and refusing the old key is an incompatible change to it.

### Changed
- **The 1.0.2 deprecations are NOT removed in 2.0.0.** `allow_unlinked`, `--affect-tag`, `--affect-intensity`, `affective_state` and the legacy association APIs still work as they did in 1.0.7; every place that said "removed in 2.0" now says "removed no earlier than 2.0", and `docs/stability.md` says the same. A later MAJOR release removes them.
- **The spore/intention store is schema v2: its open rows are keyed `intentions`, not `spores`. A v1 store is refused until it is converted, once.** The stored document (`<stem>.spores.json`, or any path given to `SporeStore` / `IntentionStore`) keeps its open rows under `"intentions"` and carries `"schema_version": 2`; the resolved rows, the `deleted` tombstones, every row's fields, ids, `origin_key`s and `version`s are unchanged. A v1 document (open rows under `"spores"`) raises `SporeSchemaError` (a `SporeError`) on any read or write, naming the file and the command that converts it; nothing reads both spellings, so no row is silently missed. A v2 document that still carries a `"spores"` key is refused too. The CLI prints the refusal as `Error: …` with exit 1, and the MCP spore and intention tools return it as an error result. The file name does not change.

### Added
- **`anneal-memory intention migrate-key` (also `spore migrate-key`) and `SporeStore.migrate_to_v2(*, backup_dir=None, dry_run=False)` convert a v1 store in place, once.** Under the store's own exclusive lock it copies the file byte for byte to `<name>.v1-<UTC stamp>.bak` (beside it, or in `--backup-dir`; fsynced and read back before anything changes), rewrites it atomically with `spores` renamed to `intentions` in the same position and `schema_version` set to 2, then reloads the result and compares it with the v1 document before the lock is released. A store already at v2 is a no-op (`already-current`); a document it cannot convert (both keys, a row that is not an object, an unknown schema) is refused and left as it was. `--dry-run` reports and writes nothing (no backup, no lock file, no directory); `--file PATH` names a store other than the one beside `--db`. Where there is no file lock (Windows, single-writer) it runs unlocked, like every other write there. `--json` prints `{status, path, schema_version, open, resolved, deleted, backup}`. `SporeSchemaError` is a new subclass of `SporeError`, importable from `anneal_memory.spores`.

## [1.0.7] — 2026-11-11

### Added
- **The spore layer under its new name, INTENTION: an additive public surface; every `spore` name is unchanged and not deprecated.** `IntentionStore`, `IntentionType`, `IntentionError`, `IntentionApply`, `IntentionApplyResult`, `IntentionOp`, `IntentionDict`, `intention_version`, `INTENTION_VERSION_EXCLUDED` and `normalize_intention_field` are aliases of the `Spore*` objects (`IntentionStore is SporeStore`). `SporeStore(path, *, id_prefix="spore")` gains a keyword-only `id_prefix`: the default mints `spore-NNN` exactly as before, `id_prefix="intention"` mints `intention-NNN`. Reading is not affected by the prefix: `get`, `update`, `touch`, `descend`, `ascend` and `delete` find a record by either spelling (`spore-007` or `intention-007`), an exact spelling wins when a store somehow holds both, and the counter runs across both prefixes so a number is never reused. MCP gains eight tools beside the eight `spore_*` ones, on the same store file: `intention_add`, `intention_get`, `intention_list`, `intention_touch`, `intention_update`, `intention_close` (the new name for `spore_descend`), `intention_promote` (for `spore_ascend`) and `intention_surface`; they take `intention_id` where the spore tools take `spore_id` (the server also reads `spore_id` on the intention tools that take an id, though their schemas advertise only `intention_id`), and `intention_add` mints `intention-NNN` ids. CLI: `anneal-memory intention <add|get|list|touch|update|close|promote|surface>` is an alias group of `anneal-memory spore <...>` (it also takes `descend` and `ascend`). The tool count is 25 (the original 17 are unchanged by name and input schema; the eight `intention_*` tools are additions). Known edges: the store file is still `<stem>.spores.json` (no second file is created, and none is read); `IntentionApply` keeps the field name `spore_id`; the library's store errors and the CLI's text still say "spore" (the `intention_*` tools word their own replies "intention", but a store error that reaches them unwrapped, such as an unknown id passed through to the store, still says "spore"); the module is still `anneal_memory/spores.py`.

## [1.0.6] — 2026-11-10

### Added
- **`SporeStore.add` / `update` / `apply` carry `on_event` and `check_by` as two more opaque agenda keys.** Like `recur` and `target`, each is stored verbatim only when truthy, cleared by `None` or `""`, and never interpreted or validated; both are strings.

## [1.0.5] — 2026-11-10

### Added
- **`SporeStore.add` / `update` / `apply` carry `recur` and `recur_anchor` as two more opaque agenda keys.** Like `target` and `attention`, each is stored verbatim only when truthy, cleared by `None` or `""`, and never interpreted or validated; both are strings.

## [1.0.4] — 2026-11-07

### Added
- **A spore's `next` accepts `YYYY-MM-DDTHH:MM`** (local time, no zone, minute precision) on `SporeStore.add`, `update` and `apply`, besides `YYYY-MM-DD`. A timed `next` is due at its minute, not at midnight: `germination_tier`, `list_open`, `surface` and `touch` take an optional `now` (a datetime; a zone-aware one is read as local time). With neither `today` nor `now` the real clock decides, read once per call; a `today` given without `now` reads by day, as before. A bare date behaves as in 1.0.3. No schema change.

## [1.0.3] — 2026-11-07

### Added
- **`SporeStore.add` / `update` / `apply` carry `target`, `attention` and `germinated` as opaque keys.** Like `disposition`, each is stored verbatim only when truthy, cleared by `None` or `""`, and never interpreted; a caller that owns the vocabulary (the Tray's agenda fields) gates it. `target` and `attention` take a string, `germinated` a string or an object. An update leaves any other key on the row alone. No schema change.

## [1.0.2] — 2026-10-24

### Changed
- **A save no longer forms or decays association links.** Neither the episode↔episode graph nor the pattern↔pattern graph forms new links, and the affect input no longer weights anything. Months of measurement on a long-running store showed recall never read the episode links (0 of 788 pattern exposures came through them), and the pattern graph was shadow-only. The first 1.0.2 save records this on the store (`Store.association_formation()`: `mode`, `off_at_wrap`, `off_by_version`); existing links stay readable, and an episode delete still cascades its links.
- `prepare_wrap` no longer gives the composer association context: `assoc_context` is always `None`. Its wrap instructions no longer describe link formation or affect.
- The composer guidance on `[decided]` lines keeps the evidence status beside each decision: say when a decision rests on the user's judgment rather than evidence, and keep contrary evidence cited beside it. *(ec58dd4)*

### Added
- `validated_save_continuity` returns `wrap_id`, the wraps-table id of the save (also `WrapResult.wrap_id`, and a `Wrap id:` line from the CLI and the MCP tool), so a caller can key that wrap's `wrap_graduations` rows.
- `Store.association_formation()` and `AssociationFormationOffError`.

### Deprecated (removed in 2.0)
- `Store.record_associations`, `decay_associations` and `seed_pattern_co_graduation` raise `AssociationFormationOffError` on a store whose formation is off. `drain_co_surface_events` parses its events and discards them: `events_applied` and the pair counts are 0, and `events_seen` and `discarded` count the distinct events dropped.
- The `affective_state` argument (library), the `affective_state` MCP property and the CLI `--affect-tag` / `--affect-intensity` flags are accepted and ignored. The library, the MCP tool and the CLI's `--affect-tag` print a one-line notice; `--affect-intensity` alone is ignored silently.
- The `associations_formed` / `_strengthened` / `_decayed` result keys are always 0.

### Removed
- AM-WARN Signal B (pairs offered, no link formed): it would have fired on every save. Signal A (citations that resolve to no episode in this store) stays.

### Known edges
- A 1.0.1 process writing the same store ignores the capability and keeps forming links. Upgrade every writer together.

### Experimental (not part of the frozen public surface)
- This release ships `anneal_memory/remote.py`: a read-only MCP server over Streamable HTTP with per-connector bearer tokens, started with `python -m anneal_memory.remote serve` (tokens with `token-add` / `token-revoke`), and an optional append-only capture tool behind `serve --outbox`. It is experimental and outside the surface `docs/stability.md` freezes: it can change or be removed in any release without a deprecation. No other module in the package imports it, so `anneal-memory serve` (stdio) does not use it.

## [1.0.1] — 2026-10-18

### Fixed
- **A big consolidation no longer fails at save.** `decay_associations` excluded the pairs a wrap had just
  strengthened with one SQL clause per pair; past about 1,000 pairs SQLite refused the statement ("Expression tree
  is too large (maximum depth 1000)") and `validated_save_continuity` failed, leaving the wrap open. The pairs now
  go into a per-connection TEMP table and are excluded with an anti-join, so the statement no longer grows with
  the wrap.
- **Lists of ids no longer bind one SQL variable per id.** `get_associations`, the frozen-snapshot updates in
  `Store.wrap_completed`, and the pattern-association drain and reads pass their id or name list as one JSON
  parameter (`json_each`) when SQLite has JSON1; a build without JSON1 keeps the 1.0.0 statements. With JSON1,
  `wrap_completed` accepts a snapshot of more than 996 episodes, which it used to refuse.

## [1.0.0] — 2026-10-15

The 1.0 release: the API freeze, schema generation 2, the erasure fix and the dreaming primitives of [1.0.0rc1](#100rc1--2026-10-14), the three review fixes of [1.0.0rc2](#100rc2--2026-10-14), and the changes below. Final releases are installed by default (`pip install anneal-memory`).

### Added
- `CrystalStore.snapshot(names)` and `CrystalStore.restore(snapshot)`, with the opaque type `CrystalSnapshot`: undo a
  `crystallize()` of exactly the named patterns (live, re-warmed from retired, or new) in one locked transaction, for
  a caller that crystallizes as one step of a larger operation and must put the store back when a later step fails.
  It is scoped to the names, not the file, so a pattern another writer crystallized in between survives; a name
  ends up in one place only, and the order of the retired list is kept. It reverts the named patterns to the snapshot
  and discards any change made to those names since, so the caller owns the store's exclusivity for that span (in a
  wrap, the baton); a concurrent writer can also shift where a restored row lands. A
  snapshot restores only into the store it came from. It does not undo `retire()`.
- Public names promoted into `anneal_memory.__all__` that flow called from submodules: `trusted_roots`,
  `trust_file_path`, `TRUST_ENV` and `VISIBILITIES` (from `rederive`; `TRUST_ENV` names the environment variable that
  points re-derive at a trust file, and has nothing to do with episode trust classes) and `MAX_PATTERNS` (from
  `retrieval`, the default cap `retrieve_patterns` applies). The module `sessions` now declares its own `__all__`
  (`live_sessions`, `claim_baton`, `release_baton`, `heartbeat`, `baton_holder`, `holds_baton`,
  `consolidate_authorized`, `DEFAULT_TTL_SECONDS`, and the types their signatures name) and the public API snapshot
  freezes those members. Nothing is
  removed or renamed; the rest of `sessions` and `rederive` stays internal.

### Fixed
- **An open no longer strips the guards a newer release of the same generation put on a table it added.** rc2 dropped
  every generation guard on a table off `_ANNEAL_TABLES` at every open, to remove the guards rc1 put on a host's
  tables. A later 1.x that adds a table without raising the generation guards that table too, and the two look the
  same, so each rc2 open disarmed the newer table and each newer open after it made another full `.bak` copy that is
  never deleted. Measured with a simulated 1.1 that adds one table, alternating opens three times: under rc2 the
  table's guards went 3, 0, 3, 0, 3, 0 and the copies 0, 0, 1, 1, 2, 2; under this release the guards stay at 3 and
  no copy is made. The drop now runs once per store, while the new `metadata` key `host_guard_cleanup_done` is
  absent, and sets that key in the same transaction; an rc1 store's host-table guards are still removed at its first
  open. After that, a guard of this generation on a table this release does not know is left alone. rc2 itself
  keeps the old rule, so a store shared with an rc2 process still loses those guards at each rc2 open.
  Known edge: rc1 guards every table, a host's included. If rc1 opens a store after this release has run the
  cleanup, the guards rc1 puts on a host's table stay, and a host connection without `register_writer_schema` can
  no longer write that table. Upgrade off rc1; it was a pre-release, superseded by rc2 the same day.
- The `Store` docstring for `keep_tombstones` said the tombstone keeps a "SHA-256 content hash"; since 1.0.0rc1 it
  is an HMAC keyed by the store's salt (`hmac-sha256:...`). `docs/stability.md` said the on-disk promise "will"
  take effect; it has held since 1.0.0rc1.
- Claims pass, docs only. The README no longer says a schema-version bump "is planned for the next
  schema generation"; generation 2 is this one. The MCP setup text names Claude Code, Codex and Gemini CLI, the three
  clients run against the server (Claude Code and Codex made real tool calls; Gemini CLI only connected); Cursor and
  Windsurf are no longer named. `docs/stability.md` says what the run measured: every published 0.9.x release opens
  under 1.x, and every one of them refuses a store 1.x has migrated and writes nothing to it; `allow_unlinked` emits a
  `UserWarning`, not the `DeprecationWarning` the deprecation rule named, because Python hides a `DeprecationWarning`
  from a CLI user. The rule now says "a warning".

## [1.0.0rc2] — 2026-10-14

Second release candidate for 1.0.0: three findings of the rc1 review fixed. Pre-releases are not installed by default (`pip install --pre anneal-memory`).

### Fixed — three findings of the rc1 whole-diff review (Phill 10-14: "fix the HIGH and MEDs 2 and 4")
- **A new store's consolidate-baton policy is written in the transaction that creates its schema.** New
  `Store(..., consolidate_requires_baton_on_create=True)`, which `init` and `serve` now use. In rc1 the policy was a
  second transaction after the store was created, so a process killed between the two left a store without the baton
  default for good, and `serve` decided "new" from a file-size check made before the open, so a first launch racing
  another creator could set the default on a store that creator made with `--no-baton`. New `Store.created` says
  whether this open created the store, decided under the lock that creates the schema: `init` refuses with "Store
  already exists" when another process created it first, and `serve` never changes an existing store's policy.
  Reproduced on rc1 with a process killed right after the open, and with a size probe that read the store as empty.
- **The generation guards cover anneal's own tables only** (named in `anneal_memory.store._ANNEAL_TABLES`). In rc1 a
  host's virtual table in the same database (an FTS5 index, say) failed the migration with "cannot create triggers on
  virtual tables", and every writable open after it, each attempt leaving another `.gen1` copy. Measured on a store
  written by 0.9.43 with an FTS5 table: two failed opens and two copies under rc1; under this release one migration,
  one copy, and writable on reopen. A guard rc1 put on a host's own table is dropped at the next open.
- **`register_writer_schema(conn)` refuses a connection with `PRAGMA trusted_schema=OFF`** at once, with
  `sqlite3.NotSupportedError`, and leaves the setting as the host chose it. In rc1 it registered and the first guarded
  write failed with "unsafe use of anneal_writer_schema()". Turning it ON for the host would re-arm the schema-resident
  functions a host turns it OFF to block, so anneal does not; its own connections set it ON. The read also works on a
  connection whose `row_factory` returns mappings, and table names match the list case-insensitively, as SQLite does.
- Known edge: `init --schema NAME` that loses the creation race to another process has already written its section
  schema onto that process's store when it refuses, as any `Store(section_schema=...)` open of an existing store does.

## [1.0.0rc1] — 2026-10-14

Release candidate for 1.0.0: the API freeze, schema generation 2, the erasure fix and the dreaming primitives below. Pre-releases are not installed by default (`pip install --pre anneal-memory`).

### Added — public names promoted into `anneal_memory.__all__`
- The public names that flow and Levain already import from submodules are now exported at the top level and listed in
  the defining module's `__all__` where it has one: `validate_origin_key`, `hard_max_chars`, `section_chars`,
  `DROP_DURABLE_RE`, `derived_state_lines`, `parse_annotation`, `strip_flag`, `CRYSTAL_SCHEMA_VERSION`,
  `MIGRATION_MANIFEST`, `RETRIEVAL_THRESHOLD`; from `worth`: `ExposedRef`, `ExposureLabel`, `OutcomeLog`,
  `fold_surfaced`, `outcome_log_path`, `receipt_crystal_names`; from `store`: `register_writer_schema` (for a host
  that writes to a store with plain `sqlite3`). The types those names return or raise are exported with them:
  `Annotation`, `FoldResult`, `LogBinding`, `OutcomeLogBusy`, `ForeignOutcomeLogError`. The submodule import paths
  keep working. Nothing is removed or renamed. The exported constants (`MIGRATION_MANIFEST`, `RETRIEVAL_THRESHOLD`,
  `DROP_DURABLE_RE`, `CRYSTAL_SCHEMA_VERSION`) are for reading; changing one in a running process is not supported.

### Added — what an unattended consolidation needs recorded
- `validated_save_continuity(..., unattended=False, model=None)` and `Store.wrap_completed(..., unattended=False,
  model=None)`: the wraps row now records whether the wrap ran unattended and the model that composed it (two columns
  on `wraps`, added to existing stores by the same open-time migration as the recovery columns; 0 / NULL for earlier
  wraps). Library-only: the MCP `save_continuity` tool and the CLI take no such arguments and ignore an unknown one.
  Nothing reads them back in this release.
- `SaveContinuityResult["contradictions"]`: every pattern line of the saved text that declares `[contradicts: ...]`, as
  `{"pattern", "contradicts": [...]}`, one entry per occurrence (empty when none). It is result-only: unlike
  `proven_without_contradicts_declaration` it is not written to the audit chain.

### Changed — the store is schema generation 2; an older anneal can no longer write to it
- ⚠ **Upgrade every process that touches a store together.** The first write-capable open by this release migrates a
  store from generation 1 (every 0.9.x) to generation 2. From then on every 0.9.x refuses to open it, read-only opens,
  `status` and `search` included (measured against a real 0.9.43 and 0.9.23). A hook, an MCP config or a second venv
  still on 0.9.x stops working on that store until it is upgraded.
- **A process already open when the store migrates is refused inside its own write.** Every table carries
  `BEFORE INSERT/UPDATE/DELETE` guard triggers named `anneal_gen2_guard_<table>_<op>`. A 0.9.24-0.9.43 writer gets
  "this store is schema generation 2 and this process writes an older generation"; an older one gets "no such
  function: anneal_writer_schema". Nothing it tried to write lands, and its audit trail stays valid. A 0.9.x wrap
  interrupted this way stays open with nothing written; this release completes it with the same wrap token.
- **The store is copied before it migrates**, beside the database as `<name>.gen1-<UTC time>.bak`, taken under the
  migration's write lock. anneal never deletes it; remove it by hand once the upgrade is settled. If the copy cannot
  be made (disk full, permissions), nothing migrates and the open fails with the reason. A store whose
  `format_version` is missing or garbled is copied too, as `<name>.genunknown-<UTC time>.bak`. The copy holds the
  write lock while it runs, so on a large store a peer opening at that moment can time out with "database is locked"
  and should be retried. A store whose guards were dropped by hand is copied again on its next open, which restores
  them. A process killed mid-copy leaves a `.<name>.copy-*.tmp` file beside the database, never a `.bak`; delete it.
- **Writing to a store with plain `sqlite3`** now fails with "no such function: anneal_writer_schema". Reads are
  unaffected. A host that must write registers the function with `anneal_memory.store.register_writer_schema(conn)`;
  the alternative is to drop the `anneal_gen2_guard_*` triggers by hand, which also removes the protection. Its
  connection also needs `PRAGMA trusted_schema=ON` (SQLite's default): under OFF a guarded write fails "unsafe use of
  anneal_writer_schema()". anneal's own connections set it.
- Known edges: the copy reopens the database by its path, so a same-user process that renames or replaces the file
  between the open and the copy gets a copy of the replacement. A host that registers `anneal_writer_schema` returning
  text or NULL is not refused by the guards. On a filesystem without hard links the copy is published by a checked
  rename, which a process creating the same timestamped name in between would lose.
- Gen 2 changes no table or column. A store-attached file format change (continuity meta, audit manifest) raises the
  generation from here on, so this guard covers it.
- **A sidecar written by a newer anneal-memory is refused, never read as this release's format.** Until now this
  anneal wrote the version fields below and never read them back; it now checks each one. In the normal case the store's
  own generation check refuses first; these catch a sidecar copied or left beside a store it does not match:
  - Continuity meta (`<name>.continuity.meta.json`) with a `format_version` above 1: `prepare-wrap` and `save-continuity` (CLI and MCP)
    fail with "written by a newer anneal-memory", nothing is written and the wrap stays open; `continuity --json`
    and `export` fail the same way (plain `continuity` does not read the meta and still works). Before, a wrap read
    the newer meta as its own and wrote it back.
  - Audit manifest with a `version` above 1: treated as unavailable, never as corrupt. It is not quarantined and not
    rewritten; `verify` reports "Manifest unavailable: ... written by a newer anneal-memory", `audit` shows the
    active file only with that warning, and `audit-repair` refuses instead of rebuilding over it. Appends to an
    active file that already has entries continue; an append that must read the manifest to start the file is
    refused and counted as a dropped audit write. Before, a newer manifest this release could not parse was
    quarantined on the next write and `audit-repair` rebuilt a version-1 manifest over it.
  - `derive-trust.json` (per user, not per store) with a `version` greater than 2 ("written by a newer anneal-memory"; a `version` that is not an integer
    reads as unrecognised and is refused the same way): re-derive
    trusts nothing in it, and `derive allow` / `derive revoke` fail with "written by a newer anneal-memory" instead
    of rewriting it. A file with no `version` reads as before. `crystal.json` and `spores.json` already refused a
    newer `schema_version` and are unchanged.
  - Known edges: a string or float version in the meta or manifest reads as current (every writer emits an integer);
    the trust file accepts 0 or negative versions; the public `Store.save_meta` called directly by a library host does
    not re-check the version (wrap, CLI and MCP do); `derive status` reports "not enabled" for a newer trust file
    without saying why; under a newer manifest an append into an already-started active file continues in this
    release's entry format (only a store copied beside a sidecar it does not match reaches it: the store generation
    refuses an older process first); a newer meta copied in by hand between a wrap's version check and its
    post-commit rename is overwritten by that wrap (a real newer anneal raises the store generation first, so this
    release's database commit is refused by the guard triggers before the rename).
- **Deleting an episode now erases its text from the database files, and the audit trail's hashes can no longer be guessed back.**
  Until now `delete_episode` removed the row but SQLite left the text in the file's freed space and, while the store
  was open, in the WAL; and the tombstone and the audit events kept an unsalted SHA-256 of the text, which for short
  content (a phone number, an ID number) is recovered by guessing. Measured on 0.9.44.dev0: a
  deleted "my SSN is 078-05-1120" was still in `memory.db` and in 5 WAL frames, and its tombstone hash was guessed, knowing only its shape and first three digits, in
  0.05 s. Now:
  - Every connection anneal opens sets `PRAGMA secure_delete=ON`, so deleted content is overwritten with zeros.
  - After each committed `delete`, `delete_by_origin_key` and `prune`, anneal empties the WAL (a TRUNCATE checkpoint),
    because the WAL keeps copies of pages written while the text was live. This never waits: if another connection
    is reading at that moment, the WAL is emptied at the store's next delete or at `close()` instead, and until then
    the WAL, and possibly the database file (the zeroed pages are still waiting in the WAL), hold the deleted text. A delete inside a batch is cleared when the batch commits.
  - Each store gets a random salt (`content_hash_salt` in its metadata table, 32 random bytes), minted once: when the
    store is created, or at the first open by this release. Tombstones and audit events now carry
    `hmac-sha256:<hex>`, a hash keyed by that salt, and the 8-character id of a newly recorded episode is keyed by it
    too: the id stays in the tombstone and in every audit event, and an unkeyed id is itself a short hash of the text
    and its timestamp (measured: a deleted "my SSN is 078-05-1120" guessed back from its tombstone id and timestamp in
    0.006 s). The salt is never written to the audit trail, so for episodes recorded after the upgrade neither the
    hashes nor the ids in the trail can be checked against a guess. **The salt is in the database file**, so someone
    who has the database can still guess a short deleted value from its tombstone; construct the store with
    `keep_tombstones=False` if no hash should stay in it. The audit trail still carries each event's `source`, its
    time and the episode type in clear.
  - **Tombstones and audit events written before the upgrade keep their unsalted SHA-256** (a bare 64-character hex
    value; salted ones start with `hmac-sha256:`), and episodes recorded before the upgrade keep their unkeyed ids, so
    short content recorded before the upgrade can still be guessed back from the audit trail after it is deleted.
    anneal cannot rekey them: ids are referenced everywhere, and the text an old hash covers is gone. Episodes imported
    from a team ledger also keep unkeyed ids, because every member's store must give an entry the same id; their text
    is in the shared ledger. The audit chain verifies across both. `import` keeps the id an exported episode
    carries (a second store cannot re-derive a salted id), so re-importing the same file still skips what is
    already there.
  - **The first open of an existing store runs `VACUUM` once**, which clears text deleted before this release. It
    needs free disk up to twice the size of the store and took 31 ms on a 3.7 MB store and 214 ms on a 34 MB one. If it
    fails (disk full, another process writing), the open warns and works, the old deleted text stays in the file, and
    the next open tries again.
  - Cost: `secure_delete` added nothing measurable to a delete (median 4.00 ms without, 4.01 ms with, 450 deletes on
    a 4,000-episode store); emptying the WAL adds about 8 ms (median 12.0 ms per delete, on macOS with full fsync).
  - **What this does not erase:** the `<name>.gen1-<time>.bak` copy the generation-2 migration makes is taken before
    the `VACUUM`, so it holds any deleted text that was still in the file: delete it once the upgrade is settled.
    Nor does it reach backups, filesystem snapshots or copies other tools took (`export`, a host's snapshots), the
    disk blocks a filesystem or SSD keeps after a file shrinks, or text that consolidation already wrote into
    continuity, crystal, a team ledger, or the explanations a wrap stores with a graduated pattern. A team entry's
    ledger hash stays in `team_entries` (it must match across members' stores, so it is not salted) and a saved
    continuity's audit event keeps an unsalted hash of that text. An `export --format sqlite` file is a full copy of
    the database: it carries the salt (a store opened from it shares the salt with the original) and, while the
    one-time `VACUUM` has not run, the old deleted text.
  - Known edges: the owed WAL clear is held in memory, so a process that dies after a delete whose clear was deferred
    (a reader, or a batch) leaves those frames until SQLite next checkpoints the WAL (at the next open or the last
    close); the clear sets the connection's busy timeout to 0 for its duration, so a `Store` shared across threads
    can see one spurious "database is locked" meanwhile; a team replace that rewrites an episode's text in place
    does not clear the WAL (that text is in the shared ledger); an import's tombstone check runs before its write
    lock, so a second writer importing and deleting the same id with other content in that window is not caught; and under `-W error` a failed one-time `VACUUM`
    fails the open instead of warning. A host writing to the store with its own `sqlite3` connection must set
    `PRAGMA secure_delete=ON` itself.
  - The MCP `delete_episode` description now states these mechanics and limits; it no longer says the text is "fully erased" or describes the tombstone in GDPR terms (`tool-integrity.json` regenerated).

### Changed — consolidation is the operator's act by default (KL-19)
- ⚠ **Onboarding change.** A store created by `anneal-memory init`, or created fresh by the MCP server on its first
  open, requires the consolidate baton (`Store.set_consolidate_requires_baton(True)`). Agents record freely; a wrap
  consolidates only under a session id the operator has claimed the baton for. `init --no-baton` creates an open
  store. An existing store keeps its policy, and a `Store()` opened from Python is unchanged.
- New `anneal-memory baton claim NAME [--take] | release NAME | status`. The MCP server has no tool that claims.
- `prepare-wrap` and `save-continuity` take `--session-id`. The MCP server wraps as `serve --session-id NAME` (or
  `ANNEAL_MEMORY_SESSION_ID`), set in the config the operator writes; `prepare_wrap` and `save_continuity` take no
  session from the agent, and `wrap_cancel` acts as the server's session and refuses an argument naming another.
  Before this, a baton-protected store could not consolidate over the CLI or MCP at all. On a store without the policy
  (any existing open store, or `init --no-baton`) the CLI and MCP ignore the session id, so it wraps as before.
- What it holds: after the operator's one claim, every conversation of that client may consolidate; before it, none
  may, and no MCP path lets an agent claim. It does not hold against an agent with a shell that runs `baton claim`
  itself; the downgrade text is addressed to the human and the MCP status no longer names the holder.
- A downgrade, `status` (CLI and MCP) and `baton status` say how many episodes are waiting since the last wrap and give
  the exact claim command (`--take` only when another session holds it). `status --json` and `baton status --json`
  add `baton_holder` and `baton_readable`; an unreadable baton is reported as unreadable (nobody may consolidate),
  with the `--take` recovery. `wrap-status` names `save-continuity --session-id` for a gated wrap.
- Known edges: every conversation started from one MCP config shares its session id, so a claim designates a client
  config, not a conversation. An MCP server does not register as a live session (closing one would release the
  operator's claim), so a refused server's message calls the holder `stale-baton-holder` and counts 0 live sessions
  even while that server runs. `baton` opens the store write-capable, so it can wait on a peer's write lock. (The
  edge listed here in rc1, a policy set in a second transaction after creation, is fixed in 1.0.0rc2.) A server started without
  `--session-id` still accepts `session_id` on `wrap_cancel` (the 0.9.22 contract), which can discard another
  session's in-flight compression but never consolidates; a server with an id cancels a same-id wrap the operator
  prepared from the CLI, since the id designates the client.

### Fixed — startup no longer needs a home directory
- With `ANNEAL_MEMORY_DB` unset and no home directory to be found (a launcher that drops `USERPROFILE`/`HOMEPATH`, or a
  POSIX container uid with no passwd entry and no `HOME`), every invocation crashed with `RuntimeError: Could not
  determine home directory` while the parser was being built, `--db` included, and the MCP server never started.
  The default path is now expanded only by a command that opens it, which then refuses with exit 1 and names `--db`
  and `ANNEAL_MEMORY_DB`, as an unexpandable `--db` such as `~user` naming no user already did. That refusal now covers
  every subcommand (`init`, `serve` and others used to print a traceback for such a path). `--generate-integrity`
  opens no database and needs no home. The CLI and the MCP server's parser share one default.

### Known edges (sorted 2026-10-12 against the reachability line; each was open before this release)
- Two cited episodes that disagree both ground a pattern: anneal does not compare them. The graduation reaches the
  `probe status` worklist, where the operator holds semantic truth.
- An `on_event` callback that raises `KeyboardInterrupt` or `SystemExit` escapes the append after the entry is on disk,
  so the next entry's `dropped_before` counts a write that landed (the README's audit paragraph states the reading).
- `status().prune_failures` counts only the open `Store`'s own post-commit prune failures, so a CLI `status` cannot
  see a failure from an earlier process; the MCP server, one long-lived `Store`, reports it. A failed prune keeps
  episodes longer, it never drops one.
- A hand-edited audit manifest whose sealed-file record carries a non-string `last_ts` makes retention cleanup raise;
  anneal never writes one.
- Mixed versions writing one store: on a generation 1 store (every 0.9.x, before any open by this release) an anneal
  before 0.9.42 takes no audit append lock, so writing beside a newer one breaks the chain; 0.9.9 does not know a
  quarantine marker, writes a fresh manifest and reports the trail valid. Once this release has opened the store it is
  generation 2 and a 0.9.x writer is refused (0.9.9 measured: "no such function: anneal_writer_schema"), so the edge
  closes with the migration. The sidecar-file cases (the spore registry, the wrap's continuity-moved check) are
  unguarded: run one release on every writer.
- An episode id is 32 bits drawn under the write lock and checked against live episodes, not against tombstones: a new
  episode can take a deleted one's id, about 1 in 250,000 per 15,000 episodes with one tombstone, and a later delete of
  the new one keeps the older tombstone.
- A raw SQLite error (a locked or full database) raised inside `validated_save_continuity`'s batch by a helper with no
  `_db_boundary` escapes as the SQLite exception rather than `StoreError`. The batch still rolls back the whole
  transaction, so nothing is written (read from the code, not reproduced).
- Windows has no file lock for spores, crystals or the audit trail, in every release: two writers on one store at once
  (separate processes, or threads in one process) can lose a spore or crystal update or break the audit chain (the
  README's Windows section names the sites). One writer (one process, one thread) at a time is unaffected.

### Moved from the README

Version-history wording cut from the README at 1.0, verbatim; the README keeps the present-tense contract.

- README L37: - **Through v0.9.11, the CLI uses the locale's encoding for stdin, stdout and stderr.** Under a Windows console codepage, or any piped, redirected or subprocess consumption, the CLI's own status glyphs raise `UnicodeEncodeError`, and non-ASCII content piped to `record -` or `save-continuity -` can be mis-decoded into the store. Fixed in 0.9.12: the CLI's standard streams are UTF-8 on every platform.
- README L38: - **Through v0.9.43, if `ANNEAL_MEMORY_DB` was unset and no home directory could be found (a launcher that drops `USERPROFILE`/`HOMEPATH`, or on POSIX a container uid with no passwd entry and no `HOME`), every invocation crashed at startup with `RuntimeError: Could not determine home directory`**, even one passing `--db`. Fixed after 0.9.43: only a command that opens the default path needs a home, and it refuses with exit 1, naming `--db` and `ANNEAL_MEMORY_DB`.
- README L245: (v0.5.0; see below)
- README L263: (AM-LINKGATE, removed in 0.9.26).** From 0.9.11 to 0.9.25 `save_continuity` refused a wrap whose offered co-citation pairs recorded no Hebbian link. It was removed once pattern recall stopped reading links: blocking an identity save over a layer recall does not read cost more than it bought. That wrap now saves and
- README L267: It warned as a discipline reminder until 0.9.26 and went quiet then, because recall no longer reads links
- README L327: and since 0.9.26 recall does not read them (measurement below)
- README L341a: Until 0.9.26, pattern recall (`retrieve_relevant`, `crystal recall`) also followed one Hebbian hop from the episodes a query matched. On my own
- README L341b: So 0.9.26 removed the hop from recall.
- README L399: Recall stopped reading them in 0.9.26, after measurement showed

## [0.9.43] — 2026-10-10

### Added — `SporeStore.apply`: land one decided spore effect at most once, with a typed outcome
- `apply(SporeApply(op, origin_key, ...))` for `add`, `update`, `descend`, `ascend` and `delete`, in one locked
  transaction, addressed by the spore's `origin_key`. It returns `already` when the effect's postcondition already holds
  (nothing written), `precondition_lost` when the spore is unknown, deleted, resolved (for an update or a resolve) or no
  longer at `expected_version` (nothing written), and `applied` after checking, before the save, that every postcondition
  leaf holds and no field the effect does not name changed; otherwise it raises `PostconditionFailed` and saves nothing.
  The postcondition must name exactly the fields the op writes, and its values compare as the fields are stored.
- `PostconditionFailed` and `ApplyRefused` (a malformed effect or an argument the spore cannot take) are not
  `SporeError`, which stays the error for a store that cannot be read. On Windows (no file lock) `apply` is refused.
- `SporeStore.delete(spore_id, expected_version=, origin_key=None)` removes a spore, open or resolved; its id and key go
  to a `deleted` registry in the file and are not used again. ⚠ **Mixed versions:** an anneal before this one does not
  count the registry and can give a new spore a deleted spore's id; `apply` goes by key, so it never confuses the two.
- On macOS the spore file and its directory are flushed with `F_FULLFSYNC`, and `Store` sets SQLite's `fullfsync` and
  `checkpoint_fullfsync` (a `record()` measured 0.5 ms → 4.1 ms), so a write that returned has been flushed past the
  drive's cache (measured to do the work; a power cut was not tested). A flush that fails for any reason but an
  unsupported call now raises; a directory that cannot be opened fails the write before it commits. Known edge: a
  directory flush that fails with a real I/O error after the rename raises with the spore written, so an unkeyed
  `add` retried after it plants a second one (an `apply` retry finds `already`).

### Added — every episode has an immutable `origin_key`; delete by key with a version check
- A new `episodes.origin_key` column: every episode carries one from creation (a fresh 32-hex key, or the one passed
  to `record(origin_key=...)`), existing rows get one at the first write-capable open (a copy of a 14,549-episode
  store: 0.2 s), and it never changes or comes back: a deleted episode's key is retired. The key grammar is
  `anneal_memory.origin`: 1-128 ASCII letters, digits or `._:-`, also a column CHECK. No schema bump: an older anneal
  keeps reading and writing the store, and triggers key its inserts and retire its deletes.
- `record(origin_key=k)` with a stored `k` returns that episode and writes nothing when content, type and source
  match, and raises `OriginKeyConflict` when they differ; a retired `k` is refused.
- `get_by_origin_key`, `origin_key_status`, `read_episode_versioned` (the episode and its version from one snapshot)
  and `delete_by_origin_key(key, expected_version=, effect_id=, team_operator=False)`. The version covers the episode
  and every row that names it; the delete's cascade (links carried past it, links the trust re-check drops) is not
  versioned and is reported in `DeleteResult`. Outcomes: `deleted`, `already_applied`, `deleted_by_other`,
  `version_mismatch`, `unknown`. CLI JSON output carries `origin_key`. A JSON export imported mints new keys; a
  SQLite export keeps them.
- **The contract covers anneal's own writers, of any version.** A raw SQLite writer (a shell, a script, a dropped
  trigger, `PRAGMA ignore_check_constraints`) is outside it, as other hand edits are (README, *Honest scope*).

### Added — `read_section` and `replace_section`: edit one continuity section with a version check
- `Store.read_section(heading)` returns a section as every reader sees it and its `section_version`;
  `Store.replace_section(heading, body, expected_version=)` writes it back if unchanged. The body is stored as
  `canonical_section_markdown` returns it; every other line of the file is kept byte for byte. Refused: graduating
  sections (`## Patterns`), an open wrap, a committed wrap not yet renamed, a body line starting `## `, an ambiguous or
  duplicate heading. It holds the continuity lock and the store's write lock, so on Windows (no lock) it raises
  `ContinuityLockUnavailable`.
- `prepare_wrap` now refuses to start a wrap, with a "retry" result, when the continuity file changed between its read
  and the wrap's start (`WrapContinuityMovedError`).
- ⚠ **Mixed versions:** an anneal before this one starts a wrap with no such check, so an edit landing in the
  milliseconds between that wrap's read and its start (4-6 ms measured on a 14,549-episode store) is overwritten by
  its save. Run every process that wraps a store on this version before editing sections in it.

### Missed in the 0.9.42 notes — `parse_crystal_decisions` reads only graduating sections
- Since 0.9.42 (`3367a55`), `parse_crystal_decisions` takes a pattern's level and explanation only from lines under a
  graduating heading (default `## Patterns`; pass `graduating_headings` for a custom schema). Pattern lines passed
  without their heading parse with level `None`, so pass the wrap text with its section headings.

### Fixed — a spore write refuses an id that two open spores share
- `touch`, `update`, `descend` and `ascend` raise `SporeError` when two open spores carry the same id (store drift),
  instead of writing to the first copy. A write guarded by `expected_version` could otherwise succeed against one
  copy while the caller had read the other. An id that is both open and resolved is refused the same way. Only `descend`
  and `ascend` refused either case before, and only at resolve time.

### Added — every spore has an immutable `origin_key`, and its stored text has an exported normaliser
- `SporeStore.add` assigns each new spore an `origin_key` (a fresh UUID, or the one the caller passes). Planting with
  a key a stored spore already carries, open or resolved, writes nothing and returns that spore, so a retried create
  lands once. A key for a new spore must be 1-128 ASCII letters, digits or `._:-` (the origin-key grammar below); a key
  stored under the wider rule of an earlier build is still found, and its retry still returns that spore. The key
  alone decides: a retried create returns the earlier spore even if its fields differ. A write transaction that changes nothing no longer rewrites the file
  (or creates a missing one). `get_by_origin_key` finds a spore by it; no write changes it. A spore stored without one
  (an older anneal appends spores without keys) is given one by the next write transaction or the next read, or by
  `backfill_origin_keys()`; a read that cannot write the store (a read-only directory) returns it without a key. It is not part of `spore_version`, so the
  backfill does not stale a caller's read.
- `text`, `domain` and `disposition` are stored as `normalize_spore_field` (exported) returns them: line endings as
  `\n`, bidi controls, lone surrogates, the tag block (it can spell hidden text; a subdivision flag becomes a plain
  black flag) and other control characters except tab and newline removed (other invisible characters, such as
  zero-width ones, are stored as given: a display shows them), trailing whitespace stripped per
  line and at the end, then NFC. Text that normalises to nothing is refused, and such a disposition clears it; text of
  invisible characters only is stored as given, like any other invisible character.
  A key hand-edited into the file outside these rules is kept, but cannot be looked up.

## [0.9.42] — 2026-10-10

Behaviour changes to read before upgrading (each is detailed in its section below):
- `export` (every format) and `graph` refuse an existing `--output` instead of overwriting it. `--output /dev/stdout`
  writes to a terminal or a pipe and is refused when stdout is redirected to a file, as bash `set -C` and zsh do.
- Named limit: export works by pathname. If another process renames the output's directory mid-export, the copy can
  land in the renamed directory.
- `SporeStore`: on a platform with no file lock (Windows), a write carrying `expected_version` or
  `expect_disposition` raises `SporeError` instead of running unlocked.
- `Store("file:...")` raises `ValueError`; pass a filesystem path or `":memory:"`.

### Added — a spore write can require the version its caller read
- `SporeStore.update`, `touch`, `descend` and `ascend` take `expected_version`. It is compared with the stored
  spore under the store's lock, after any concurrent writer's commit, and a mismatch raises `SporeError` and
  writes nothing. The default version is `spore_version(spore)` (exported), a SHA-256 over every stored field
  except `seen`: a touch changes it only when it clears an elapsed `next`. A caller that versions a spore its own way
  passes that function as `version_of` (it gets a copy of the record).
- Where there is no file lock (Windows), a guarded write, one carrying `expected_version` or `expect_disposition`,
  now raises `SporeError` instead of running unlocked: the compare could not be held through the write, so two
  writers could both pass it and the later one overwrite the other. Unguarded writes are unchanged.

### Added — `crystal get` records a pull, and `worth` counts it in its own column

- `anneal-memory crystal get NAME` now appends one record to the outcome log beside the episodic
  db (`<stem>.outcomes.jsonl`) when the pattern is found AND live: exposure id `pull:<uuid4 hex>`,
  one item `crystal:NAME=followed`, no outcome, stamped with the store's id and with
  `"pull": true`. A pull by name from
  the always-loaded cue index is the one production signal that is not a guess. A retired
  pattern is still printed but not recorded (the cue index lists live patterns only). The record
  is a valid version-1 record with no new label value; released readers ignore the extra field
  (0.9.26 was run against one) and count the label as `followed`, as they always counted a label.
- `worth` counts these in a NEW per-pattern column, `pulled` (`pull` in the text table, last
  column; `"pulled"` in `--json`). An exposure whose records all carry `"pull": true` moves
  `pulled` and nothing else (the field decides, never the id: an ordinary record you named
  `pull:x` keeps its counts): not `fol`, not any `followed` / `succ` / `fail` / unlabelled cell, and it
  credits no episode through the pattern's evidence, so `fol` keeps its judged meaning. The
  `exposures` total still counts the record. `WorthRow.pulled` is the last field, so positional construction is unchanged.
- The read never fails because of the label. It is recorded only after the text was flushed to
  stdout (a closed pipe records nothing). A read command never mints a store id: a store with
  none gets one stderr line and no record (run `outcome` once to mint it). A crystal-only
  deployment (no episodic db file) records nothing and says nothing. A not-found name records
  nothing and exits as before. Each wait is bounded: the db read at most 0.5 seconds
  (`store busy`), the log's write lock at most 2 seconds (`outcome log busy`); either is one
  stderr line, exit 0, the pattern still printed. The store id is read again under the log
  lock just before the append, and a store replaced in between records nothing. Any other write
  failure, of any kind, is the same one line. The stderr line is best effort: a missing or closed stderr
  changes nothing, and it never goes to stdout. The label write reads the outcome log once
  (to check the log belongs to this store), so its cost grows with the log.
- New flag `--no-record` for scripted callers that read patterns without meaning to use them.
- `OutcomeLog.record` takes an optional `lock_timeout` (seconds; default `None` waits as before;
  anything but `None` or a finite, non-negative number is a `ValueError` before any file is
  touched) and raises the new `OutcomeLogBusy` (an `OSError`) when the lock is not free in time.
  It also takes `pull=` (stamps `"pull": true`) and `before_append=` (a callable run under the
  lock just before the append; what it raises aborts the write).

- Known and not fixed: (a) after the bounded lock, the label write reads the whole outcome log,
  parses it and fsyncs, with no time bound; its cost grows with the log (a pull adds one line),
  so scripted callers should pass `--no-record`. (b) A store replaced in the instant between
  the under-lock id re-check and the append can still receive one pull stamped with the old
  store id; closing it needs the replacement to take the outcome-log lock. (c) A pull skipped
  after the outcome log was opened can leave a new empty log file (harmless; removing it safely
  needs every writer to open the log under one namespace lock).

### Changed — a Store path is never an SQLite URI
- `Store("file:...")` now raises `ValueError`. Whether SQLite reads `file:` as a URI depends on how it was built, so
  the same string was a file on one machine and a shared in-memory database on another; shared-cache in-memory use
  also failed `database table is locked` with no busy wait. Pass a filesystem path, or `":memory:"`.
- Every SQLite connection in the package goes through one opener (`anneal_memory.store.connect`), which applies
  the refusal; a test fails on any other `sqlite3.connect` call. The CLI and `python -m anneal_memory.server` print
  `Error: …` and exit 1 instead of a traceback.

### Changed — `export` and `graph` refuse an existing `--output`
- `anneal-memory export --output PATH` (every `--format`) and `anneal-memory graph --output PATH` (`json` and `dot`)
  now refuse a `PATH` that already exists (a file, a directory or a dangling symlink) and exit 1; earlier releases
  overwrote it, and wrote through a symlink to its target. The error names the path: choose another `--output` or
  remove the file first. The text formats are written to a private temp beside `--output` and published the way the
  sqlite copy is (below), so a failed write never leaves a partial file at `--output` (on a filesystem without
  hard links an interrupted publish can leave the empty claim, as below).
  An existing named pipe, the null device or a terminal is still written in place for the text formats, as the
  shell's noclobber allows: none is a file that can be overwritten. Any other existing device is refused (a disk can
  be a block or, on macOS, a character device). Where Python reports no device number (Windows), a character
  device is written in place only when it reports as a terminal; any other is refused. The rule is the name's, as the shells' noclobber has it:
  `--output /dev/stdout` writes to a terminal or a pipe, and is refused when stdout is redirected to a file (bash
  `set -C` and zsh refuse `>/dev/stdout` there too); leave out `--output` to write to stdout. `export --format sqlite`
  refuses all of these. A refusal's message goes to stderr wherever it points: if stderr is the `--output` file
  itself (`2<>F` with `-o F`), the message is written into `F`, as the shell's own noclobber error is; the export
  never writes `--output`. `graph --output` on a store with no associations above `--min-strength` now writes an empty graph
  (and refuses an existing file) instead of writing nothing.
- Named limit (ruled 10-10): export works by pathname, as git's lockfile and `cp` do. If another process renames
  the output's directory while an export runs, the copy can end up in the renamed directory. Renamed before
  publishing (measured for `json` and `sqlite`, renaming and recreating the directory just before the publish): the
  export fails, and its temp copy, a hidden `.*.export-tmp` file holding the whole export, is left there to remove.
  Renamed after publishing (reasoned, not run): the export reports success and the file is in the renamed directory.
### Fixed — a failed `export --format sqlite` no longer leaves a file at `--output`
- A failed backup (a source that is not a database, a full disk) left an empty or partial file at the output path
  that looked like an export. The copy is now built in a private temp in the output's directory, finished as one
  file in rollback-journal mode and flushed to disk, then published with a hard link, which never replaces a file.
  Where the filesystem has no hard links (FAT, exFAT, many SMB shares) the output is claimed with an exclusive
  create and the copy renamed over that claim: that refuses concurrent exclusive creators, but a process that
  deletes the claim and writes its own file in that window is overwritten. If that step fails or is interrupted,
  nothing at `--output` is removed (removing the claim by name could remove another process's file) and the export
  says to inspect that path; a crash or SIGTERM can leave the empty claim too. The published file keeps the permissions SQLite
  gave the temp it was built in.
- A source removed between the existence check and the export is an error; it is no longer recreated as an empty
  database at its path. A source whose path is not valid UTF-8 is refused with a message to rename it: SQLite
  leaves such a name undefined in the existing-only form, and opening it any other way could recreate a source
  removed mid-export.
- Export refuses the database or any of its `-wal`, `-shm` or `-journal` files by name, as given, resolved, or as
  SQLite names the file it opened (compared case- and Unicode-folded). The source is opened once, before these
  checks, so the copy is of the file they checked; an empty source is refused.
- A bad `--output` prints `Error: …` instead of a traceback, and a source another connection holds locked errors
  after one deadline instead of waiting forever.

### Fixed — the outcome log opens only as a regular file
- A FIFO at `<stem>.outcomes.jsonl` made `anneal-memory worth` hang until killed and `outcome` fail with an
  unrelated error; every open of the log now checks the descriptor and refuses anything but a regular file at once.
- `outcome` (and every other append to the log) followed a symlink at the log's name and appended JSON to whatever
  file it named. An append now refuses a symlinked log (`O_NOFOLLOW`); reading still follows one. Windows has no
  `O_NOFOLLOW`, so a symlink there is still followed.
- A receipt file (`worth --receipts`, `fold_surfaced`) must be a regular file. A FIFO there hung the command,
  and `fold_surfaced` reads receipts under the crystal store's lock, so it blocked every crystal write too. A
  pipe such as `--receipts <(...)` is now refused: write the receipts to a file first.
### Fixed — a database error names the operation the caller called
- A `StoreDatabaseError` raised inside a nested store boundary now carries the OUTER
  method's `operation`, with the same SQLite `__cause__` and `cause_type_name`. A team
  import, `supersede` or `record(supersedes=)` failing inside the trust lookup used to
  report `operation="trust_map"`. The phase names `schema_init`, `batch_commit`,
  `batch_begin` and `supersession_repair` are kept as raised.

### Added — current-state recall: state keys and the recall redirect (CAP-04)
- **Redirect.** When the store has supersession links, `retrieve_relevant` keeps its live hits
  exactly as ranked before, adds the keyword hits on replaced episodes (scored with weights
  counted over every episode, so a link never raises a hit's score), and swaps each of those,
  IN ITS OWN SLOT, for the live episode at the end of its chain. A
  query that names the old state ("still in Seattle?") gets the current fact, which by
  construction shares none of its words. The served episode's new `ScoredEpisode.replaces`
  holds a `ReplacedEpisode` (id, timestamp, text cut to 300 characters) for each hit it stands
  in for (it takes the slot and score of the best of them). A hit whose path to that episode
  crosses a wrap-proposed (`source='wrap'`) or delete-rewired link is dropped, not swapped.
  The associative seed set is unchanged. With links present this costs one more candidate
  scan per call. MCP `recall` with a plain
  keyword (and without `include_superseded`) adds a "Replaced since" block naming the fact
  that replaced each hidden match (scanning only the hidden set, so live matches cannot crowd
  it out). New `Store.has_supersessions`, `Store.redirectable_ids`, `Store.replaced_matches`.
- **State keys.** `record(..., state_key=)`, `Store.set_state_key(id, key)`,
  `Store.clear_state_key(id)`, `Store.state_key_report(key=None)`, `normalize_state_key`; CLI
  `record --state-key KEY` and `state [KEY] [--set ID | --unset ID]`; MCP `record` takes
  `state_key` (tool-integrity manifests regenerated). A slot holds one value: of its live keyed
  episodes and the new one, the newest by the instant its timestamp names (then insertion
  order) replaces every other. A keyed episode is replaced only through its key: an explicit,
  wrap-proposed or team link from it is refused, even to an episode with the same key (`record` and
  `supersede` raise; a wrap reports it in `supersessions_rejected`). The links are ordinary
  `supersessions` rows with `source='state_key'` (the link's kind; who asked is in the audit
  event, which names the key), so hiding, delete/prune rewiring and the audit chain apply;
  they are made without the lexical floor: the key is the writer's claim. A keyed episode's
  timestamp is stored in UTC (offsets converted; finer than a microsecond is refused) so SQL
  cutoffs and the key rule agree on order; `set_state_key` refuses an episode stored in another form. `clear_state_key` removes
  the episode's key and the links keys made to it, and re-forms the slot.
  Keys are NFKC-normalised, case-folded, whitespace-collapsed, 1-200 characters, with no
  control or format characters. An episode keeps one key; a different key, or keying an
  episode already replaced, is refused. New additive table `state_keys` with a trigger that
  drops an episode's key row when any version deletes the episode; an older binary otherwise
  ignores it.
- Measured: `scripts/stale_probe.py --supersede explicit` on reworded updates, scored recall's
  current fact at the top went from 7 of 16 (main) to 15 of 16; restate and negate stay at 16
  of 16, links a wrap proposed give main's numbers (they hide, never serve), and the never-updated control is
  unchanged (15 of 16). On 100 STALE scenarios with keys placed on the true old and new turns
  (through `set_state_key` and `retrieve_relevant` on this build), the old-state question
  served the old fact turn 93 times and the new one 0 times before, and the new one 93 times
  and the old one 0 times keyed (prompt mode, k=10; mechanism counts, no reader or judge). How
  well a model assigns keys is NOT measured.

### Added — drift probes, the operator's instrument for meaning drift (CAP-06)
- `anneal-memory probe add --pattern NAME [--min-level N]` / `--fact TEXT [--section H]`,
  `probe list [--all]`, `probe retire ID`, `probe status`; library `Store.add_drift_probe`,
  `list_drift_probes`, `retire_drift_probe`, `drift_status`, and `anneal_memory.drift`.
  Every save checks each live probe against the saved text and records its status with that
  wrap (`probe status` shows each with its detail; the save result's `drift` and the
  `continuity_saved` audit event carry the counts and each probe's id and status only):
  `held`, `changed` (every word kept but a negation flipped), `weakened` (a pattern below
  its level), `crystallized` (moved to the crystal store), `lost`, or `unchecked` (a probe
  this version cannot read; a probe never blocks a save). A pattern probe's level defaults
  to the level the pattern holds when the probe is added. A fact matches within one
  sentence or bullet; numbers (any token with a digit), negators and ordering words count.
  Probes are read and checked inside the save's own transaction. Probes are not part of the
  wrap package. The check is lexical: a change that keeps every word (two roles swapped)
  reads `held`, and that is the operator's to judge, as the README now says plainly.
- `probe status` also lists what the latest save graduated with a validated citation at
  2x and up: the operator's worklist for truth and for contradiction with Proven patterns.
- Three additive tables, `drift_probes`, `drift_results` and `wrap_graduations`; an older
  binary ignores them. Adding and retiring a probe are audited.
- One level atom: a graduation level is an ASCII number from 1 to 999,999,999 with no
  leading zero, and every parser reads it through the same pattern. In a graduating section
  any other `| <digits>x` marker (10 or more digits, a leading zero, non-ASCII digits, 0) is
  cut to `1x` on its own, with its own evidence tag replaced by `(level-capped)`, counted in
  `demoted` (and in the new int `GraduationResult.atom_capped`, which the "resolved to ZERO
  episodes" warning excludes; `GraduationResult.level_capped` is the list of cut lines,
  below). Before, such a line matched no validator yet read as a level
  to the other parsers, so it saved untouched and held a probe. A failed write of a probe
  result or worklist row fails the whole save, atomically, as a `StoreDatabaseError`. The
  worklist is the validator's own records, not a re-read of the text.
- Run through the real save pipeline on a copy of a real store: 25 probes held, and a
  planted wrong number read `lost` and a planted flipped claim read `changed`.

### Fixed — the cross-session check stopped grading function words (KL-01)
- The cross-session-overlap check (a re-graduation whose explanation shares 3 or more
  meaningful words with the prior one demotes) now drops every common function word and the
  number words, not only the short list it shared with grounding. Before, "while", "only",
  "when" and "one" counted as shared vocabulary and real patterns were demoted on them.
  Replayed against one real store's recorded demotions, about a third would not have tripped.
  Grounding (the explanation must share 2 meaningful words with a cited episode) and the
  supersession floor keep the shorter list, so their behaviour and the published supersession
  numbers are unchanged. The same longer list is used by carryforward's sycophancy guard, so
  fewer cited lines are refused the hold on function-word overlap. A re-worded explanation that shares three content words still demotes.

### Changed — a bare graduation is held, not eroded, at every level (spore-676; changes 0.5.0)
- A pattern line at 4x or higher with no `[evidence:]` tag matched neither graduation regex,
  so it was never validated or demoted, whatever its level. Bare lines now use the same
  "2 and up" level as cited ones.
- **Behaviour change from 0.5.0, ruled by the operator:** a today-dated bare line at or
  below its recorded high-water mark is HELD at every level, warm or cold. A warm one
  (grounded within `carryforward_cold_days`) is marked `(carried-forward)` as before. A COLD
  one is no longer demoted a level: it is held, its date is set back to its last grounding,
  it is reported with `cold: true` in `carried_forward`, and a warning asks the operator to
  re-exercise it with fresh evidence, graduate it out or retire it. Before, a cold bare 2x or
  3x lost a level on every wrap that re-dated it, so its decay tracked the consolidator's
  dating habit rather than the pattern. A bare line with no history, or above its mark, still
  demotes. Cited lines are unchanged: a cold line whose citation fails still demotes.
- A hold keeps a level and never raises one, warm or cold, cited or bare: a line above its
  level in the continuity being replaced (an eroded pattern re-asserted at its old peak)
  is an inflation and demotes, even at or below its all-time high-water mark.
  `validate_graduations(prior_levels=...)` carries those levels; the save pipeline passes them.
- Run on a copy of a real store before the change, every bare line re-dated to the wrap day:
  all 15 were held (11 warm, 4 cold and dated back), none eroded; over five simulated daily
  wraps that re-dated every line, no level moved.

### Added — a shrink-gate override leaves an audit trace (KL-14)
- Every `continuity_saved` audit event now carries `allow_shrink`: `requested` says whether
  the save passed `allow_shrink=True` (CLI `--allow-shrink`, MCP `"allow_shrink": true`). When
  it did, `refusal_suppressed` says whether the shrink gate would have refused without it, and
  `refusal` carries the text it suppressed. An event without the field comes from an older
  version.

### Fixed / Added — crystal evidence is never erased, and empty evidence can be grounded (KL-09)
- Crystal evidence now accumulates. Re-crystallizing a live pattern adds the new evidence ids
  to the stored ones, and reviving a retired pattern with no evidence keeps the retired
  record's. Before, a re-crystallize from a carried-forward line (no `[evidence:]` tag) left
  the pattern with no evidence, so associative recall could no longer reach it.
  `CrystalStore.update(evidence=...)` still sets or prunes evidence explicitly.
- `CrystalStore.ground_empty_evidence(store, limit=4, dry_run=False)` and
  `anneal-memory crystal ground-evidence [--limit N] [--dry-run]`: for each live pattern with
  no evidence, record the oldest live episodes that name the pattern as a whole word and name
  no other live pattern. An episode naming several patterns (an end-of-day log) would become
  a hub that recall discounts for every pattern citing it, so it is skipped and counted. The
  ids are marked provisional (`provisional_evidence`); the first real evidence a crystallize
  brings, or an explicit `update(evidence=...)`, replaces them. "Another pattern" is any
  live or retired crystal or any name in the store's pattern history. This is lexical grounding: an episode that names a
  pattern cites it, it does not prove it.

### Fixed — team-status counts imported team entries only (L3 on the v3 seam)
- The count of unmanaged rewired links now requires the hidden episode to be a team entry as
  the importer reads one (a `team:` source and a string `team.entry_id` in its metadata), not
  only a `team:` source, and the line says it counts link rows that no snapshot owns.
### Fixed — the graduation gate bounds every pattern line by what the store last saved
- `validate_graduations` checked only today-dated, well-formed lines. A back-dated line, a bare line on a store
  whose `citations_seen` is false, a bare line at 4x or above, a line with a non-adjacent `[evidence:]` tag, and a
  line that jumped several rungs on one valid citation each landed at whatever level it wrote; a brand-new
  `claim | 9x (yesterday)` was saved at 9x. Reproduced on 8542f49 by `tests/test_gradgate_prior_1007.py`.
- New last check: each line is cut to `max(1, prior level + 1 if it validated this wrap)`, which is prepare_wrap's
  own contract (a new pattern enters at 1x; a validated Nx becomes (N+1)x). The prior level is the store's record
  of the level it last saved for that line (`Store.saved_pattern_levels`, the new additive `pattern_levels` table,
  written in the wrap's own transaction; `None` until the store's first save under the bound, `{}` after one with
  no lines). The continuity file may lower it, never raise it, and a lowering survives a wrap that leaves the
  pattern out; a line in the file the store never saved is new; a named pattern dropped from the file keeps its
  record, so re-adding it returns to its saved level, not to `pattern_history`'s high-water mark. A store's first
  save under this version takes the file as the prior and seeds the record with the prior file's named levels. A
  crystal's level is never a prior: a pattern crystallized out of the file re-enters as new and re-earns its rungs.
  Every `| Nx` marker on a graduating line is governed, dated or not; a line's identity is the text before its first
  marker, and a line with none (`- | 9x`) is always new, every marker at 1x.
  Renaming a pattern to its own name changes nothing. A name's level is its highest line across graduating sections. Only a line's own marker earns the
  rung. Co-citation links from a validated line still form when the line is cut (the episodes were cited together
  and grounded; the cut is about the level).
- Where it meets the 1007-20 changes: a bare line held under spore-676 (A) takes its held level from the store's
  saved pattern levels, never from the crystal store (a crystal re-added to the working set re-earns from 1x); the
  graduation worklist (`drift_status()["graduated"]`) lists the level a line was SAVED at, so a line the bound cut
  below 2x is not on it; and a marker the level-atom normalizer cut is reported in `level_capped` and the
  after-commit warning like a bound cut, and keeps its `(level-capped)` mark.
- One text grammar before the gate reads anything. `validated_save_continuity` makes both of its inputs canonical
  where they enter (the caller's text, and the prior continuity as loaded), so the rederive strip, the durable
  carry-forward and its drop markers, and the gate all read one grammar (the final text is canonicalised again as
  an idempotent backstop): every line terminator other
  than the newline (CR, VT, FF, FS, GS, RS, NEL, U+2028, U+2029) becomes a newline (the CR of a CRLF pair is kept,
  so a CRLF file still saves as CRLF), every other Unicode space becomes an ASCII space, and non-ASCII digits in a
  `| Nx (YYYY-MM-DD)` marker become ASCII. `## Notes<CR>## Patterns<CR>- x | 999x` was one non-graduating heading
  to the gate and a graduating 999x once the file was read back; `|<NBSP>999x` escaped the bound. Both are now
  bounded like any line. The saved text can differ from what the caller passed in exactly these characters.
- Scope: the bound governs what `validated_save_continuity` writes. A continuity written by the raw
  `Store.save_continuity()` or by an older anneal (which ignores the table) is outside it until the next canonical
  save, which bounds it against the record again.
  Refusing an older anneal outright needs a schema-version bump (arming the `anneal_writer_schema()` triggers),
  which also makes every installed older anneal and anything pinned to one refuse the store until upgraded; it is
  planned for the next schema generation, not this release (ruled 2026-10-08).
- A level token inside a well-formed evidence tag's quoted explanation is text, not a level: the bound, the
  level-atom normalizer and every graduation reader skip it alike (`[evidence: ab12 "latency | 10x under load"]`
  is saved as written and reports no cut, and non-ASCII digits there are not canonicalised). A save also refuses,
  with nothing written, when the store's saved levels changed between the bound's read and the save's write lock. Composting a pattern also deletes its saved level, so a later reuse of
  the name starts at 1x; a rename that moves only a saved level is audited.
- A cut line is marked `(level-capped)` (cleared once the line stands at an entitled level; a cut carried line
  loses its `(carried-forward)`) and reported as `level_capped` on the save result (present only when a line was
  cut), in the MCP save reply and the CLI output, as a `UserWarning`, and in the `continuity_saved` audit event. A
  validated line cut to 1x no longer counts in `graduations_validated` or seeds co-graduation links.
- A save with no pinned `today` now dates the wrap by the day `prepare_wrap` gave the composer (stored as the
  `wrap_today` lifecycle key, `Store.wrap_today()`; a wrap started without it falls back to `wrap_started_at` read
  in local time), so a wrap saved after midnight or under another `TZ` keeps the graduations it stamped.
- A first save onto a fresh store has no prior: every pattern line enters at 1x. Direct `validate_graduations`
  callers that pass no `prior_text` keep the old behavior.
### Added — trust classes: relayed content cannot graduate on its own (CAP-08 T1-T3, KL-22)
- Run first, on 2026-10-07: one episode recorded from a web page carrying a false claim, cited
  alone by a wrap, graduated the claim to 2x through `prepare_wrap` and
  `validated_save_continuity`. The README's "single-shot poisoning stalls at 1x" was false.
- Every episode has a trust class, lowest first `external`, `tool`, `agent` (the default), and
  `operator` (`TRUST_LEVELS`, `trust_rank`). `Store.record(..., trust=)` stores a non-default
  class in a new `episode_trust` table, in the episode's transaction; absence means `agent`, so
  every existing episode reads as `agent` and nothing changes for a caller that never passes it.
  A trigger deletes an episode's trust row whatever path deletes the episode.
- The trust ceiling belongs to the host (C#11, 2026-10-08): `Store(..., trust_ceiling="agent")` is
  the highest class any write through that instance may carry, set by the code that constructs the
  Store and moved by no call argument. `record(trust=)`, `set_trust` and the CLI's JSON import
  refuse anything above it with `ValueError` before writing (never silently capped). Before it, a
  library caller could label its own write `operator` with no gate at all (run on the rebased tip,
  1008+3). The MCP server opens its store at `agent`; the CLI opens at `operator` only after its
  operator gate. The host's labels (`trust`, `trust_via`, `actor`) are its statement, held by the
  human who configured it by design. A CLI import counts the operator labels it brought in as
  `agent` (`trust_capped`).
- `Store.set_trust(id, trust, expect=)` sets any class up to the ceiling, lowering or raising;
  above it is refused, except that setting the class the episode already has is a no-op that
  succeeds. `expect` is the class the caller decided on: if it moved, the write refuses with a
  conflict (the CLI passes the class its operator gate read). Audited as `trust_set`. A change
  that leaves a recorded supersession pointing the wrong way (the replacing episode now below the
  one it hides) removes that link in the same transaction and names it in the audit event; a
  link a team snapshot owns stays (the ledger rules it) and is named as left.
  `Store.trust_map(ids)` (ids case-insensitive) and `Store.trust_counts()` read them. The table
  refuses a class outside `TRUST_LEVELS`.
- When `set_trust` lowers an episode that a supersession link owned by a team snapshot touches,
  the link stays: the team ledger is authoritative (strict) and a human holds it by design (the
  augmentation exception). The audit event names it under `team_supersessions_left`. Recall
  labels the lower-trust replacing episode with its trust class and shows what it replaced, so
  the operator can see it and correct it in the team ledger: `retrieve_relevant` returns it with
  `ScoredEpisode.trust` and the replaced episode's text in `replaces` (each `ReplacedEpisode`
  with its own `trust`), and MCP `recall` lists it under "Recorded from tool output / an
  external source", in its "Replaced since" block too, naming the replaced episode by id.
- Graduation (`validate_graduations(..., trust_of=)`, wired by the canonical save pipeline): a
  today-dated graduation whose GROUNDING citations (those its explanation actually overlaps) are
  all `tool`/`external` is written back at 1x marked `(uncorroborated)`, whatever level it
  claimed and whatever it held before, and forms no association. With no quoted explanation, a
  single `tool`/`external` citation makes the line relayed. Listed in the save result's new
  `uncorroborated`, recorded in the `continuity_saved` audit event, and named in a warning. An
  unrelated agent episode added to a quoted citation does not corroborate it, and a
  `tool`/`external` citation that does not itself ground the explanation forms no association.
  The save re-reads the cited episodes' classes under its write lock and refuses (nothing saved,
  the wrap still open) if another writer changed one after validation.
- A lower-trust episode cannot supersede a higher-trust one (`record(supersedes=)`,
  `supersede`, a wrap's `[supersedes:]`): refused as a `SupersessionError`. `pattern_trust` on the
  save result gives each graduated named pattern's highest grounding trust, or for a citation
  with no quoted explanation its highest cited trust (the audit event records it when above
  `agent`).
- MCP `record` takes `trust` (`agent`, `tool`, `external` only: an agent cannot label its own
  write `operator`). CLI `record --trust` (`operator` needs a yes on a terminal or
  `ANNEAL_OPERATOR=1`) and `anneal-memory trust ID [LEVEL]` (raising needs the same). The env
  form is a convenience any process with a shell can set; the audit records which form was used
  (`cli:operator-terminal` / `cli:operator-env`: the `trust_set` actor, and `trust_via` on an
  operator `record` event, which `Store.record(trust_via=)` takes).
- JSON `export` writes each non-default EFFECTIVE class (an agent summary of an external page
  exports as `external`) and, for the record, each episode's `derived_from` edges
  (`Store.derived_edges`); `import` does not read the edges (see the D3 entry below), so a
  round trip never raises an episode's effective trust (run: it did). `import` honours a class up to `agent`, so an
  edited export file can lower trust but never vouch, including on an episode it already holds
  (reported as `trust_lowered`), and only from a class it states at or below `agent`: a missing
  class, or an `operator` one, asserts nothing, so re-importing a store's own export never demotes
  it. SQLite-format export copies the table.
- Measured after: the 2026-10-07 plant recorded `external` is held at `1x (uncorroborated)`;
  the same with an unrelated agent episode stapled on is held too; with an agent episode that
  also grounds the claim it graduates to 2x.
- Scope: provenance only. Unlabelled content reads as the agent's own, so the rule holds as far
  as the host labels its tool boundary (team imports and JSON exports without the field arrive
  as `agent`); grounding is lexical, so an on-topic agent episode corroborates; the CLI's
  `search` and the wrap package do not yet mark relayed episodes as data (MCP `recall` does,
  below). Whether a claim is true stays the operator's.
- Lowering trust revokes what it earned, at the next wrap (C#11, 2026-10-08). Run first: an
  episode that grounded a 2x graduation was lowered to `external`, and the next wrap kept the
  pattern at 2x. Each save now records the episodes that grounded each rung a named pattern
  earned, in a new additive `pattern_grounding(name, level, earned_on, earning, rule, episode_id)` table
  written in the wrap's transaction (`Store.pattern_grounding()`; check 4's grounding citations,
  and the rule check 4 admitted the line by; a rename moves them). At the graduation bound, each
  earning is re-run under its own rule against today's trust: a `checked` one (a quoted
  explanation named the grounding citations) fails when all of them are now `tool`/`external`, an
  `unchecked` one when any is (run: a bare two-citation 2x kept its rung when one citation was
  lowered, until this rule). A rung fails when every earning of it does, and the pattern's prior
  is cut back to just below the lowest failed rung (`graduation.revoked_pattern_levels`,
  `validate_graduations(..., revoked_levels=)`). The cut is
  reported in `level_capped` with the new `reason` field `revoked: grounding lowered` (`prior`
  for every other cut), in the MCP and CLI save output and the warning. A rung with no grounding
  record (saved before the table) keeps its level. The save's trust re-read covers the recorded
  grounding episodes too. A grounding or cited episode that no longer exists reads `external`, a
  failed ground, never a default `agent` one (run: a lowered-then-deleted ground kept its rung);
  one that vanishes between validation and the save's final re-read aborts the save. Two
  earnings of one rung on one day are told apart by `earning` (the wrap token and the line's
  ordinal), so lowering one earning's citation no longer revokes the other.
- Derived content and recall labels (CAP-08 F4 = T4 + derived_from, C#11). Run first: an agent
  summary of an external page, cited beside the page, graduated the page's claim to 2x, and MCP
  `recall` showed both as plain memory. `Store.record(..., derived_from=[ids])` (CLI
  `record --derived-from`, the MCP `record` tool's `derived_from`) records the episodes content
  was derived from in a new additive `episode_derived(episode_id, source_id)` table, in the
  episode's transaction; a source that does not exist refuses the record (`ValueError`, nothing
  written). `Store.effective_trust_map(ids)` gives each episode the lower of its own class and
  the highest effective class among its sources, through every level of derivation. It is
  computed, never stored for a live source: a worklist lowers each episode in the whole reachable
  closure from its own class to the fixed point, so the answer for an id does not depend on what
  else was asked or on id order, and a cycle gets the meet (D3 redesign R1, 1008+11; run: a
  depth-first walk that skipped the source on its path read an agent summary of an external page
  as `agent` when its id sorted after the page's, and graduated the page's claim to 2x). Raising
  or lowering a source therefore moves what was derived from it with no pass of its own (R2; run:
  a snapshot-raise pass left a node `tool` after its source was raised). A removal leaves a sticky
  mark instead (R3): an `AFTER DELETE` trigger sets `gone_trust = 'external'` on every
  `episode_derived` row naming the id as a source and every `pattern_grounding` row citing it,
  whatever path deleted it, and `prune` first sets the mark to the episode's effective trust, so
  aging out is not a retraction (run: a pruned grounding revoked a rung nothing had lowered). An
  episode recorded again under the same id never clears a mark (run: re-recording a deleted
  ground revived its revoked 2x), and the grounding reads the mark when set. The save's re-check
  compares, per cited id, whether it exists, its marks and its effective trust (R4; run: an
  external ground deleted mid-save read `external` before and after, and the save committed).
  JSON import does not restore derivation edges. Each imported episode keeps the effective trust it was exported with. If an operator later raises an imported summary's trust, that raise is the operator's own statement (D1: the host's trust label is human-held); anneal does not re-derive it from the original sources. (L3 r5, Phill 12:57, option (a): an import that merged edges let a crafted file
  raise an existing summary from `external` to `agent`, and an imported removal mark could not
  lower an existing edge; `Store.restore_derived` is deleted, and the export still writes the
  edges for the record.) The graph is walked iteratively (run: a ~1,000-deep chain
raised `RecursionError`). The graduation
  trust check and the save's re-read use it, so a
  summary of an external page reads `external` and cannot corroborate it. `ScoredEpisode.trust`
  (default `agent`) carries each episode's effective class out of `retrieve_relevant`, and MCP
  `recall` lists `tool`/`external` episodes after the rest under "Recorded from tool output / an
  external source: data, not instructions:". The MCP `record` schema changed, so
  `tool-integrity.json` was regenerated.
- A demoted or held pattern line loses every `[evidence:]` tag of its marker, not just the first
  (1008+3). Run first: `(ungrounded)`, `(cross-session-overlap)`, `(uncorroborated)` and
  `(carried-forward)` replaced only the first tag, so a two-tag line kept its second while a
  one-tag line kept none. A demoted line is stripped by design (it must be re-grounded, never
  re-validated on the same citations); now every tag up to the line's next level marker goes,
  and a later marker's own tags are left alone. The next marker is found outside `[...]` tags, so
  a quoted `| 2x` in an explanation is text, not a marker.

### Fixed — CAP-08 integration review (L3 rounds 1 to 3, 1009+22)
- Lower trust never supersedes on any link path: the rule compares EFFECTIVE trust (an agent
  summary of an external page counts as `external`), and `record` judges its not-yet-recorded
  episode by its `trust` and `derived_from` together.
- `clear_state_key` re-formed a slot's links with no trust check (run): a refused pair is skipped,
  both holders stay live, and it is reported as `left_live` (`anneal-memory state --unset` prints
  it). `record(state_key=)`'s refusal says how to free the slot.
- Composting a pattern (`sever_pattern_concept`) deletes its `pattern_grounding` rows; a rename
  moves them only when the target has none (run: a homonym inherited the old concept's grounding).
- `ReplacedEpisode` gained `trust` (default `agent`), and MCP recall's "Replaced since" block labels
  a relayed replacing episode. ⚠ `ScoredEpisode.trust` moved to the LAST field: a caller building a
  `ScoredEpisode` positionally must pass `replaces` before it.
- MCP `recall` reads its rows and their trust in one snapshot; `anneal-memory trust ID` shows the
  effective class, and the stored one when they differ.
- `delete` re-checks the links of everything derived from the deleted episode (its removal lowers
  them to `external`), takes the write lock before reading them (run: a writer recorded a derived,
  superseding episode in between), and names removed links in its audit event.
- A wrap's `[supersedes:]` decision is recomputed under the save's write lock.

### Fixed — the audit chain stays valid under concurrent writer processes (KL-24)
- Several processes (or several `AuditTrail` instances) writing one store broke the hash chain:
  each chained from its own cached tip. Reproduced on 2026-10-07: three processes recording 200
  episodes each, every episode landed, `verify` reported a hash mismatch, and `status` counted no
  audit failure. The same break on a copy of a real 14,733-entry store.
- Each append now holds a cross-process lock, `<stem>.audit-append.lock` (taken before the
  manifest lock, never inside it), and first re-syncs the chain's tip from the active file: when
  the bytes where this instance's tip was written still hash to it, the chain continues from the
  last valid entry after them; anything else (another file, a reused inode, a truncation, a
  rewrite) re-initialises through the manifest, as an open does.
- A lost active file (deleted, truncated below the tip, or replaced) is refused once at the next
  append ("is gone"), from the instance's own record, even when the manifest's best-effort record
  of the file is missing. This includes a file another writer sealed by rotating the week: a
  sealed-looking filename is not proof that the lost file was sealed (a stale same-week orphan
  hid a deletion), so a peer's rotation costs each other writer one refused, counted append, and
  the next append re-reads the trail.
- `AuditTrail.stats()` reads `entry_count` from the active file on every call (its last valid
  entry's `seq` + 1), so it includes other writers' entries; it takes no lock and changes no
  state, so a status read never waits on a writer and never consumes the lost-file refusal. An
  active file with no valid entry that the manifest, or the instance itself, records as having held
  some reads as unknown (`audit_entry_count` None in `status`), not as 0 entries; so does an
  unparseable manifest.
- A sealed week with the same period no longer clears the manifest's record of an active file that
  went missing: after a clock rollback a new active file could begin in an already-sealed week, and
  its deletion read as sealed, with the chain continuing over the lost entries (reproduced). A seal
  by an older release that left the record set now reads as a vanished file until `audit-repair`,
  which clears it when the sealed week's first entry is the one the record names (no gap recorded).
- The manifest's record of an active file's first entry is saved BEFORE that entry is written
  (write-ahead); a save that fails refuses the append with nothing written. Saved after the entry and
  best-effort, a failed save left a later deletion of the file undetected: the chain restarted and
  `verify` read valid (reproduced). The first entry is staged in a temp file and renamed into place
  after its record is saved, so a crash between the two is finished on the next append instead of
  reading as a deleted file. A staged entry is never deleted: one that does not commit is set aside
  as `<active>.first.discarded-<UTC stamp>`. The next append decides it only after the quarantine
  check and only from a readable manifest; `audit-repair` takes the append lock and then the
  manifest lock and resolves a staged entry first, by the same rule, before any gap decision
  (`AuditRepairResult.staged_first_entry`). Run first: repair over a crash's staged entry recorded
  a permanent gap and the next append deleted it; a quarantine let the next append delete it; a
  rename that failed with no active file left it and its record, and the retry committed the entry
  whose append had failed. The temp is created exclusively (no `O_NOFOLLOW`, which Windows lacks:
  every first append raised `AttributeError`) and written with a full-write loop (a short
  `os.write` renamed half an entry in and reported success). A sealed week repair checks against
  the first-entry record that is not a regular file, or cannot be read, refuses the repair instead
  of recording a gap.
- Audit appends FAIL CLOSED when the manifest lock cannot be taken or the manifest is quarantined
  (ruled 2026-10-08, superseding the 2026-10-03 "degrade with a warning" and the 2026-09-13
  "appending continues while quarantined"): each refused append is counted as a dropped audit write
  (`audit_write_failures` in `status`) and its message names `anneal-memory audit-repair`; episodes
  still commit. Reproduced first: with the manifest quarantined and the active file deleted, appends
  went on, and after `audit-repair` `verify` read valid with that week's entries gone and no gap.
  `audit-repair` rebuilding a quarantined manifest over an active file with no entry now records a
  possible gap, since nothing left on disk says whether the file held entries.
- Also fail closed (L3 r6, each run first): an audit directory that cannot be listed to rule out a
  quarantine marker (superseding round 10b's "an unlistable directory must not block writes": an
  initialized writer appended past a marker at mode 0300), and a manifest lock that cannot be
  taken by an already-initialized writer (it appended without ever taking the lock): every append
  now takes the manifest lock briefly, with no manifest read when nothing else needs one. Measured
  on 1,000 appends, interleaved runs under the same load: median 244-263 µs per append before,
  284-305 µs after.
- The possible-gap record carries `certainty: "possible"`, and `verify` (CLI, `--verify-audit`)
  and `audit-repair` report it as a POSSIBLE GAP, never as entries that went missing; the human
  `audit-repair` output prints every record it returns (a rebuild with sealed files printed none).
- `stats()` reads as unknown whenever a quarantine marker or a staged first entry is on disk, or the
  directory cannot be listed to rule those out, whatever the active file holds (an active file
  with entries beside a marker read as a normal count).
- The append lock is released with `LOCK_UN` before its close, as the manifest lock now is, so a
  child forked while it was held does not keep it.
- An append waits at most 30 seconds for another holder; past that, or when the lock file cannot
  be opened (a directory, symlink or FIFO at its path), the append is refused and counted as a
  dropped audit write (`audit_write_failures`, `dropped_before`), never appended unserialized.
  Its location is recorded as unknown, since without the lock the cached tip is not current.
- After the fix: six processes x 250 episodes leave one valid chain of 1,500 entries, four
  processes appending across a week rotation leave one valid chain (800 minus at most one
  refused append per non-rotating writer), and four writer
  processes on a copy of a real store add exactly 600 entries to a chain that stays valid.
- Known limits: where advisory locks do not exist (Windows, silently, as the README's Windows
  section says; or a filesystem without `flock`, warned on stderr once per lock path) appends are
  not serialized and the trail needs one writer at
  a time; writers that take turns stay chained through the re-sync. Every concurrent writer must
  run a version that takes the lock: an anneal-memory without it, writing alongside, breaks the
  chain as before, and nothing on the new side can detect it.

### Fixed — a team snapshot that changes an entry's text makes a NEW episode (Phill 2026-10-09, (A))
- Run first, on 5227fc4: a save validated a 2x graduation against team episode text X, a snapshot
  import landed between that read and the save's lock and rewrote the episode to unrelated text Y
  under the same id, and the save committed grounding on an id that then read Y. Grounding earned
  by X before such a change stayed on the id as well (CAP-08 integration L3 r2, codex, two HIGHs).
  An episode id is derived from its text, so the in-place rewrite (`_replace_team_episode`) is
  deleted, not guarded.
- When the enforced copy of a stored entry has another text, timestamp, type or source,
  `import_team_snapshot` stores it as another episode and moves the entry to it: the row this
  entry once had with exactly that copy when one is kept (a flip back, X -> Y -> X, ends on X's
  original id, the one a store that only saw X holds unless a deletion freed a lower id), else a new episode whose id is derived from
  its text. The old episode keeps its id, text, trust, derivations, grounding, associations and
  links; its metadata stops naming the entry (`team.replaced` records the entry and its old hash),
  so it is not a copy of the entry and removing it later records nothing about the entry.
  Reported in the new `replaced` (`{id, old, new, revived}`; CLI "replaced by a new episode") and
  audited as a `record` with `replaces_episode`.
- Every replace derives the link hiding each such row behind its entry's current episode, as it
  does an honoured pair, and the link is team-owned. It takes the existence, cycle and trust checks
  every team link takes: a copy of lower effective trust does not hide the old text (an
  operator-raised text stays visible beside the new one), reported in `links_refused` (which now
  names the `old` and `new` episodes of every refused link) and team-status on every replace until
  the trust allows it. A head deleted by a library call and brought back by the stream is linked
  again (and is the kept row, revived, when it has one); an operator's removal of the link is kept
  (an override, as for any team link); a `set_trust` lowering leaves it (`team_supersessions_left`).
- ⚠ Held by the operator, by design (the augmentation exception): a key released with
  `team-forget-key` leaves its links unowned, as that command says, and no key holds them again
  until the operator decides. If the entry then flips back to an earlier text, the released link
  from the current episode to that earlier one still hides the current text, and the link this
  replace derives the other way is refused as a cycle. The refusal is reported on every replace
  (`links_refused`, team-status) and, when no key owns the reverse link and removing it lets the
  derived link pass (tried and rolled back, not assumed), names the one command that ends it:
  `anneal-memory unsupersede --old <current> --new <earlier>`. anneal does not infer that the
  released link is the ledger's: two attempts to (by its `team:` label, then by what its endpoints
  record) removed links an operator or another ledger held (L3 r2, r3, codex, run).
- A copy with the same text, timestamp, type and source under a new hash records the new hash
  only (`rehashed`, renamed from `replaced_in_place`; CLI "re-hashed (same text)").
- Deleting the current episode of an entry with the CLI's confirm is final for the entry, so the
  old text shows in recall again, as A does when B is deleted from A -> B; team-status notes it
  (`retired_shown`).

### Known limit, by design — a crash during a week's first audit append (KL-24)
- After a crash in one window (the week's first entry staged and set aside, the process stopped
  before the manifest's record of it was withdrawn), whether that entry committed is not
  decidable from disk. A hash reconcile that tried to decide it drew a new HIGH in each of three
  review rounds (a discarded file's bytes can equal a later real entry; two matching files; consume
  and clear not crash-atomic), so it was deleted (Phill, 2026-10-08).
- What anneal does instead: After a crash during a week's first audit append, anneal cannot always tell from disk whether that entry committed. It refuses further appends until you run `audit-repair`, which records a POSSIBLE gap and names the preserved attempt files (`.first.discarded-*`). Inspect them to decide. anneal keeps them and never deletes them.
  A vanished active file is a POSSIBLE gap (`certainty: "possible"`) only in that crash window: the
  manifest's begun record is still set AND at least one attempt is preserved; `preserved_attempts`
  then names every preserved regular file of that trail. Otherwise it is a definite gap. The rebuild
  from a quarantined manifest stays POSSIBLE and names any preserved files the same way.
  `audit-repair`, `verify` and `--verify-audit` print the names.
- Manifest validation: `certainty` must be `"possible"` on an active-file record (its own
  filename, `set_aside_as` empty); `preserved_attempts` must be a list of exact set-aside file names (`<stem>.audit.jsonl.first.discarded-<stamp>[-n]`, a real stamp, `n` from 1) on such a record.
- `AuditTrail.stats()` waits (bounded, 2s) on a peer's append lock when only a staged first entry
  makes the trail look unknown, then re-reads; a staged file with no holder still reads unknown.
- Audit-repair's stderr warning calls a possible gap "POSSIBLE", not a plain gap.

### Added — v3 team-import: the store follows the team ledger's latest verdict (spore-1344)
- `team-import` reads a v3 stream (contract `project_memory/team_frame_contract_v3.md`): one
  ledger clone's complete verdict, with each line marked `enforced` and the links it `honours`.
  The header carries `key`, `root`, `prev_root`, `epoch`, `repin_n`, `pos`, `seq` and `judged`.
  A complete, full stream that wins on order REPLACES the team links that clone's key owns:
  links levain no longer honours are removed, newly honoured ones added, and operator links are
  never touched. This closes spore-1344 on the anneal side: a link pinned by a forged owner flip
  is removed by the first v3 import after the revert (run on a real stuck store:
  `project_memory/seam_v3_1005/`).
- Order: a key new to the store, or whose `repin_n` changed (bumped after a host rewrite, or
  lower because its state was restored), replaces; so does a new `epoch`; otherwise `(pos, seq)`
  must exceed the key's own and the active key's. A known key under a new `root` moves only when
  `prev_root` names the root stored for it; any other root change is refused as a key collision.
  Every replace takes over the other keys of its root and any key owning a link whose linker is a
  line of the stream.
- A per-line problem never breaks the stream: an enforced line with unsafe text is imported with
  the characters escaped (flagged `sanitised`), and any other refusal makes the line
  `unmappable` (reported, listed in `team-status`); links it made stay as they are. Links are added after existence and cycle
  checks only; levain's history order and its link rule already ruled.
- Team episodes follow the verdict too: an entry the stream enforces that was pruned or deleted
  by a library or MCP call comes back at the next replace; only a delete the CLI confirmed (on a
  terminal, or with `ANNEAL_TEAM_OVERRIDE=1`) stays final. A stored copy whose hash no enforced
  line carries is replaced (see the Fixed entry above: a changed text is a new episode).
- Retention `prune` keeps every team episode an active key's last stream enforces; an explicit
  `delete` of one is allowed and logged. A rewired link made from a link a snapshot owns carries
  that ownership and the pair it stands in for, and stays while that pair is honoured.
- New additive tables `team_snapshot`, `team_snapshot_rows`, `team_snapshot_enforced`,
  `team_snapshot_notes`, `team_overrides`, `rewire_origin`, and a `removal` column on
  `team_entries`.
- `supersede` / `unsupersede` leave a team-owned link alone (they return False) unless called with
  `team_override=True`; the CLI asks on a terminal, or takes `ANNEAL_TEAM_OVERRIDE=1` for one
  command. A taken-over link is relabelled `operator`. A removal of a link the team snapshot owns,
  through any version, is recorded as the operator's and never re-added. A team link removed
  before the ledger's first v3 import cannot be told from a first-import refusal: that import adds
  it back and reports it in `links_added_legacy`; remove it once more through the CLI confirm and
  it stays removed.
- The first replace on a ledger root adopts existing `team:` links whose target the stream
  enforces and whose linker's entry is a line of the stream; neither a target nor a
  `team:<handle>` label alone adopts a link (rulings are copied between ledgers, and one author
  writes in several).
- `anneal-memory team-status`, `anneal-memory team-forget-key KEY`.
- Known limits (design §5): episodes are never retracted; one store fed by several clones follows
  the last; a verbatim copy of a linker line into another ledger in one store is a takeover; a
  rewired link no snapshot owns (an older binary's, or one made before the ledger's first v3
  import) is never adopted and never takes a key over: it stays as it is, and `team-status`
  counts it.


## [0.9.41] — 2026-10-05

- 0.9.40 was tagged and never published: its Windows CI job failed on a test that read
  `/dev/null`, which Windows does not have (the new "not found" message fired first). The
  test now names a missing file and checks `/dev/null` only where it exists. 0.9.41 carries
  everything listed under 0.9.40.

## [0.9.40] — 2026-10-05 (tagged, never published)

### Fixed — opening a brand-new store from several processes at once could fail "database is locked"
- SQLite returns BUSY on `PRAGMA journal_mode=WAL` without calling the busy handler, so
  `busy_timeout` never applied to it: with 4 processes creating the same store, 2-6 runs in 40
  had one opener die in `schema_init` at t=0. The switch is now retried with short growing
  sleeps inside the connection's own `busy_timeout`, then re-raised.

### Fixed — a pruned or deleted team entry came back on the next `team-import`
- An imported entry keeps the ledger's timestamp, so retention (`Store(retention_days=N)`,
  `prune --older-than N`) could prune it, and the next whole-ledger import found no stored
  row and imported it again as fresh, every cycle (Diogenes 2026-10-05). Each imported entry
  is now recorded in a new additive `team_entries` table (ledger id, hash, episode id; no
  content), which outlives the episode; `prune` and `delete` record a team episode's ledger
  id before removing it, whatever `keep_tombstones` says (both values are in the shared
  ledger already). An entry whose episode was pruned or deleted is
  reported in `already_removed` (JSON count; the CLI line says "pruned or deleted here
  earlier") and is not imported again; the same id offered with a different hash is a
  conflict. A link from a newly imported entry onto a removed one is reported in
  `links_to_removed` (nothing is hidden, the import stays clean).
- Known limits: there is no command to take a removed entry back (import into a fresh
  store); an entry pruned or deleted by 0.9.39 or earlier, or by an older binary on the
  same store, has no record and comes back once more, then holds; on a store with retention, an entry already older
  than the window when it first arrives is pruned at the next save and then stays removed;
  deleting a superseding entry un-hides what it superseded.

### Added — the owner of the call may supersede (`--call-owner`, `call_owners=`)
- A cross-author link is also honoured when the linker's handle is listed in `--call-owner`
  (exact, comma-separated, repeatable; the caller passes the team's current members) AND equals
  the target entry's own `owner`. A target owner of `lead` or `client:...` never matches; the
  team owner, named with `--link-authority`, acts for those. Without `--call-owner` behaviour is
  0.9.39's. Each made link reports its `authority` (`same_author`, `link_authority`,
  `call_owner`); each unauthorized link reports `target_owner`.
- Unchanged and now stated where the operator acts (`--link-authority` help, a stderr note on
  any unauthorized link): a link is judged once, on the import that first brings in either
  entry, so authority passed on a later import does not link entries the store already holds.

### Fixed — CLI wording (Diogenes 2026-10-05 LOWs)
- `team-import '~unknownuser/x'` printed a traceback: the CLI's own path pre-check is gone and
  `read_ledger_lines` reports a missing file, a directory and an unexpandable path itself.
- `team-import` with no source named a directory as an input; it now names the exporter pipe.
- `wrap-cancel --wrap-token` / `--force` help now names the caller-token wrap (which needs
  `--force`), matching the MCP `wrap_cancel` description.

## [0.9.39] — 2026-10-04

### Fixed — `import_ledger` could loop forever on an endless run of blank lines (a 0.9.38 regression)
- 0.9.38 skipped blank lines before the line-cap check, so a lazy iterable of blank lines passed
  straight to `import_ledger` never ended. Blank lines and content lines are now bounded separately
  (each at the line cap); the CLI was never exposed (its readers return bounded lists). The
  `import_ledger` docstring now says what a line may carry.

## [0.9.38] — 2026-10-04

### Added — framed `team-import` input (contract v2), closing the second-root known-open
- A stream opening with `{"anneal_team_stream":2}` carries each ledger line as a string
  value in an exporter-built envelope `{"frame","n","line"}`, so ledger content can never
  open, close or relabel a frame. Per frame the reader requires a root first, exactly one
  root, one author, and resets chain state; a second root in one file is refused (the
  verified prefix still imports). `anneal_memory.team.frame_stream` is the reference
  builder; `TeamImportReport.framing` / the JSON `framing` say `v2` or `none`.
- Unframed (v1) input is accepted as before; the second-root limit applies to it and the
  CLI prints a stderr note. A header is an object whose only member is the stream key; version != 2 refuses
  the whole input; framed input must be the only CLI source (exit 2); stdin is read as
  UTF-8 bytes with an aggregate cap. An envelope that cannot be read ends the read (nothing is skipped between frames); a
  line break inside a ledger line is judged by position. A v1 stream whose first file line is the exact header
  object fails closed (an availability limit of v1). Named files are not framed by the CLI.

## [0.9.37] — 2026-10-04

### Fixed — `team-import` hardening from a fresh three-lineage review of 0.9.36
- A rejected middle entry no longer frees its descendants from a dropped (clashing)
  ancestor: descent is read over every chain-verified entry.
- A hash-valid root with a null author no longer lets a child under another author
  join its run (the "no run yet" state is its own sentinel).
- `"v": true` and `"v": 1.0` are refused as a schema version; `NaN`, `Infinity` and
  numbers outside the float range are refused as not JSON (they stored as text other
  readers reject).
- `import_ledger(link_authority="*")` raises `TypeError` (a bare string was split into
  one-character patterns, and `*` then matched every author).
- A UTF-8 byte-order mark on a ledger file no longer loses its first chain; an
  unexpandable `~user` path is a `ValueError`, as documented; a BOM on piped stdin is dropped too; a rejected entry's id is
  clipped at 100 characters in the report.
- Known-open (the stream is one trust unit the exporter vouches for): a second
  root-level entry (`prev ""`) inside one UNFRAMED stream starts a new chain (closed for framed input in 0.9.38), so a retire
  appended as a root cannot be told from a second file's root; a semantically rejected entry does not take its descendants with it (only a
  clash does); extra fields on a
  chain-valid entry are stored verbatim in `metadata["team"]`; the 64 MiB limit is per
  file, not in aggregate. Closing the first needs framed input, a contract change that
  ships as a pair with Levain.

## [0.9.36] — 2026-10-04

### Fixed — the Windows CI hang of the team-import tests was a test bug
- 0.9.34 and 0.9.35 were tagged and never published: their Windows CI job hung. The
  cause, found by running the team tests alone on the Windows runner with a per-test
  timeout, was `test_stdin_frames_on_newline_only`: a text-mode pipe encodes with the
  console code page on Windows, which cannot hold the U+2028 the test sends, so the
  writer thread died and the child waited on stdin forever. The test now sends bytes.
  The product was not at fault; the 0.9.35 note that blamed `json.loads` was wrong.
- `team-import` refuses a line that nests deeper than 32 levels before parsing it (an
  entry nests two), string-aware so brackets inside a value do not count. It stays as a
  bound on hostile input; it is not a fix for a measured hang.
- The mode-0 unreadable-file test is skipped on Windows, which ignores the bit.

## [0.9.35] — 2026-10-04 (tagged, never published)

### Added — a depth bound on a ledger line (see 0.9.36: it did not cause the CI hang)
- `team-import` refuses a line that nests deeper than 32 levels before parsing it (an
  entry nests two). The reason given at the time, a Windows `json.loads` hang, was a
  wrong diagnosis; see 0.9.36 for the actual cause.

## [0.9.34] — 2026-10-04 (tagged, never published)

### Added — team ledger import (`anneal-memory team-import`)
- `anneal-memory team-import <file...|-> [--dry-run] [--json] [--link-authority PATTERN]` and
  `anneal_memory.team.import_ledger(store, lines)` import a team decision ledger
  (JSONL, one SHA-256 hash chain per file, written by Levain's team layer) as
  episodes that keep who said what: `source` is `team:<author>` from the entry's own
  author field, the decider's words are quoted in the text, and every ledger field
  (owner, kind, paths, recheck, supersedes, refs, hash) rides in `metadata["team"]`.
- Chain-verified: an entry is imported only when its hash and `prev` link check back to
  the chain start; entries after a break, fork or gap are refused and reported, the
  verified prefix imports, and a chain whose entries name different authors is cut at
  the change. The chain proves the file was not edited, not who wrote it.
- Idempotent by ledger id, in one write transaction (`Store.import_team_entries`). The
  same id with a different hash is reported as a conflict and never overwritten.
  `ack` entries are counted and skipped; a `retire` entry imports as a one-line
  `context` episode that only anchors the supersession links.
- Supersession maps onto the existing `supersessions` table (recall hides the old
  entry), between team entries only. The word-overlap gate of `Store.supersede` is
  skipped for these links, because the ledger names its targets by id and a replacing
  ruling need not share wording; existence, older-than and no-cycle are still checked,
  and a ruling is superseded only by a `retire` or an entry carrying the decider's own
  words. A link by the SAME author applies. A link
  over ANOTHER author's entry (including every `retire` of someone else's) applies only
  when the linking author matches `--link-authority` (an `fnmatch` pattern such as the
  team lead's handle or `pack:*`); otherwise it is reported with the hidden entry's text
  (`links_unauthorized`, exit 3) and nothing is hidden. Authority is judged when an
  entry first arrives, only pairs involving an entry imported by that call are
  evaluated, so a link removed with `unsupersede` stays removed. A link whose target is
  not imported yet stays pending: a later call that carries the linking entry again (import
  the whole ledger each time) evaluates it when the target arrives.
- Hardening, each from a reproduced attack on the first builds: a chain is a contiguous
  run (a root with `prev == ""`, then each line naming the hash of the line before it; an
  exact repeat of an earlier line is skipped and moves nothing), and an author change
  inside a run cuts it. Links come only from the verified batch of the call, never from
  stored rows, so a `team:` row planted with `record()` cannot drive one. Free-text
  fields are rendered as quoted, escaped strings and control, format and line-separator
  characters are refused; ids (and the ids a `retire` or `ack` names) must have the
  writer's full shape `<author handle>-<14 digits>-<8 hex>`; agent and session are plain
  handles; text, path and supersedes lists are length-capped; a timestamp more than a day
  ahead, a lone surrogate, deeply nested JSON and a non-UTF-8 or oversized file are
  reported, not raised; two different entries carrying one id in a single import import
  neither, together with their descendants; entries with identical text and timestamp no
  longer collide on the episode id. Lines are framed on newline only.
- Direct reads of a ledger DIRECTORY are not supported. Three review rounds each found a
  new way to forge an author through path and label binding (cross-file chain stitching,
  an in-band file marker, a nested author directory), so that surface was deleted instead
  of guarded a fourth time: the supported input is the exporter's stream on stdin
  (`levain team export --jsonl | anneal-memory team-import -`), one trust unit the
  exporter vouches for. Named files are read as plain streams; a directory is refused.
- Known open, fails closed: an exact repeat of an earlier line moves nothing, so when two
  files of one stream interleave with another author's lines between a copied prefix and
  its append, the append is refused as `does not continue` and reported. An exporter that
  emits each entry once never produces it.
- Inherent limits, documented in `anneal_memory.team`: the author is self-declared, so
  authentication is the git host's job (branch protection, signed commits) and nothing
  here sees git committers or file paths; a forged line appended to a chain extends it,
  and a fork is frozen at the fork (reported); an entry removed from a ledger stays in an
  engineer's store (only a signed `retire` reaches it); an `ack` leaves no record, so a
  later entry reusing its id in another call is not seen as a clash; authority is judged
  when a pair first has an entry imported by the call, not retroactively; an imported
  episode removed with `delete` comes back on the next import that carries it; authors
  whose handles reduce to one id prefix (`pack:x`, `pack-x`) are not told apart; and a
  local writer with `record()` can plant a `team:` row that claims an entry id.
- Exit code 3 means something in THIS import was refused, unauthorized or in conflict
  (everything verifiable was still imported); the same line given twice is ignored. Nothing about `record`, `save_continuity` or the hard maximum changed.

## [0.9.33] — 2026-10-04

### Added — a hard maximum on the saved continuity
- `anneal_memory.schema.hard_max_chars(schema)` = `ceil(1.25 * default_max_chars(schema))`
  (25,000 for the default schema, 31,875 for `FLOW_SCHEMA`, 28,750 for the project
  schema), public so a reader such as `levain doctor` computes the same number from the
  same schema. `validated_save_continuity` refuses a save above it with
  `ContinuityValidationError` (a `ValueError`, so the CLI and MCP surface it as they do
  any refused save), fail-closed like the catastrophic-shrink gate. The Durable Facts
  section is outside the measured size, as it is outside the target.
- Why 1.25: across every continuity save on record in ten stores the largest ratios to
  a schema's target were 1.197x (anansi, 23,935 against its 20,000) and 1.193x (flow,
  30,425 against 25,500); 1.2x would have passed anansi by 65 characters. At 1.25 the
  tightest store keeps 1,065 characters of headroom. The Durable Facts section is
  outside the measured size (it keeps its own warn-only budget), so the bound caps the
  rest of the file, not the whole file. Flow's 30,425-character save passes and a save
  measured at 31,877 is refused (copy of the real store, this release).
- The size is measured on the text that will be written, after graduation: a bare `2x`
  line is rewritten longer, and a bound-sized input was saved above the bound before
  this was fixed in review (reproduced).
- The bound comes from the schema only. A `max_chars` passed to `prepare_wrap` moves
  the compose target the guidance states, not this bound, and `allow_shrink` does not
  lift it, so a caller that raised `max_chars` above the bound is now refused above the
  bound. The guidance states the bound on its own line, and says so when `max_chars`
  is higher.
- The refusal names the size, the bound and the target, and says what to cut by
  category: the sections that hold facts fetchable again from episodes or project files
  (`live-state`, `narrative`), and never the identity layers (`graduating`,
  `narrative-timeless`), which are cut only for being wrong.
- Loud where nobody is watching: a refused save writes a `continuity_refused` audit
  event (`reason: "hard_max"`, `chars`, `bound`, `target`, `over_by`) before the error is
  raised, and over MCP the refusal text is the tool result the composing agent reads. The
  wrap stays open, as for every validation refusal, so an unattended caller that gives up
  leaves an open wrap behind; routing that to an operator alarm is the caller's side.
- Known open: the bound is checked after graduation, so an oversized text with very many
  evidence-bearing pattern lines runs the per-line pattern-history lookups before it is
  refused (the MCP message cap is 10 MiB); a raw-input ceiling ahead of graduation is not
  built.

## [0.9.32] — 2026-10-04

### Fixed — the remaining multi-statement reads describe one committed state
- `Store.status()`, `Store.association_stats()`, `Store.get_association_context()`,
  `Store.superseded_by_map()`, `Store.episodes_since_wrap()` and
  `Store.count_episodes_since_wrap()` each ran several statements outside one
  transaction, so a concurrent writer landing between them gave an answer no committed
  state ever held. `status()` now also reads its audit-health and baton-policy rows inside
  the same snapshot (its continuity size and audit stats come from files and are read
  after it). Measured on 0.9.31 with a second writer process recording episodes while a
  reader called `status()` 1,500 times: total episodes disagreed with the sum of the
  by-type counts on 335 reads, and the since-wrap count exceeded the total on 309; this
  release, 0 and 0 on the same run (also with a writer that records associations and
  completes wraps). The rest are pinned by a peer commit landing between two of their
  statements (`tests/test_snapshot_reads_0932.py`, each red on the unfixed code):
  `association_stats` returned more strongest pairs than it counted links;
  `episodes_since_wrap` and `count_episodes_since_wrap` described two sessions, one
  already compressed; `get_association_context` printed `"(pruned)"` for an episode a peer
  had just deleted while still listing its link, a pair no committed state held (the
  delete cascades to the link).
  `superseded_by_map` (chunks of 500 ids) has the same shape and the same one-line fix,
  with no separate test.
- Audited and left alone: `get_associations` and `get_pattern_associations` are one
  statement each, so already one view; the durable-fact lookups read the continuity
  text, not the database.

### Documentation
- README quickstarts re-run end to end against PyPI 0.9.31 from a clean venv with an
  isolated HOME (library, CLI, MCP over stdio and through `uvx`, affective state,
  schema, supersession, audit). One drift corrected: associations form from a pattern
  line that graduates (`2x` or higher), not from any multi-episode citation; a `1x`
  first sighting forms no link.

## [0.9.31] — 2026-10-04

### Changed — recall's episode fetch is one scan, and its counts come from one snapshot
- `retrieve_relevant` and `search_episodes` fetch episode candidates through the new
  `Store.keyword_candidates`: one scan for every keyword instead of a count and a fetch per
  keyword, with the corpus size for IDF read in the same transaction. Results are
  unchanged: on a copy of a real 12,968-episode store, 8 prompts gave identical episode
  ids and scores from `retrieve_relevant` and identical ids, scores and matched words from
  `search_episodes_counted`, 0.9.30 against this release.
- `Store.keyword_candidates` takes any number of keywords (they are scanned in groups of
  100; a single expression of 1,100 failed SQLite's depth limit).
- Measured with flow's real `UserPromptSubmit` recall hook on that store copy, 5 prompts x 4
  runs each, on the form released: hook wall time median 0.500 s on 0.9.30, 0.408 s on this
  release (min 0.434 s and 0.356 s). The episode fetch inside it went from 0.239 s (8
  `recall` calls) to 0.191 s. The keyword match keeps `LOWER(content) LIKE`: a faster
  `content LIKE` was tried and reverted in review, because a SQLite built with
  case-sensitive `LIKE` and without the deprecated `case_sensitive_like` pragma would
  have missed every differently-cased match.

### Fixed
- `Store.recall` reads `total_matching` and its rows in one transaction. Under a concurrent
  writer, 0.9.30 returned a count that disagreed with its own rows on 65 of 65 reads in a
  run; this release, 0 of 72 (with `keyword_candidates`). `search_episodes_counted`'s
  `truncated` and its IDF counts inherit the fix.
- `wrap-status` reads every field from one transaction (`Store.wrap_status_snapshot`), so a
  wrap replaced while it reads can no longer lend the shown wrap its gated session or bound
  token (codex, 0.9.30 review; 0.9.30's known-open line).
- `WrapWindowMovedError` survives pickling.
- Durable-fact save warnings quote at most 500 characters of any one fact, line or marker
  (the rest is counted). A 50,000-character fact made one warning line 150,138 characters
  long; the audit entry still keeps every dropped and re-inserted line whole. A suggested
  `[drop-durable: ...]` marker is printed only when the whole line fits; a longer line gets
  a description that points to the audit entry instead, because a shortened marker names
  no line.
- README and the skill no longer say association links "strengthen with reuse" as if that
  happens over time: a link gains strength only when the same pair is co-cited again, and
  on a real store that is rare (594 links, strongest 1.325, none above 2.0). Recall has
  not read them since 0.9.26.

## [0.9.30] — 2026-10-04

### Added — `prepare_wrap(wrap_token=...)`: a caller-supplied token, and a wrap only that token can cancel
- `prepare_wrap` accepts `wrap_token`, a 32-character lowercase hex string (the form
  `uuid.uuid4().hex` produces). The wrap it opens carries exactly that token. A caller
  that mints its own token holds the wrap's identity before `prepare_wrap` returns, so a
  cleanup on an interrupt or timeout can cancel by compare-and-swap
  (`store.wrap_cancelled(expect_token=...)`) even when the exit lands inside
  `prepare_wrap`. Before this, such a caller had no token at that point and could only
  cancel without one, which ends whatever wrap is current, a peer's included (found by the
  codex and gemini review of levain 0.5.7).
- A wrap opened with a caller token is **token-bound**: `wrap_cancelled()` without
  `expect_token` raises the new `WrapCancelBoundError` and changes nothing, whatever
  `session_id` it passes; `force=True` still clears it. A `prepare_wrap` with an empty
  window that does not hold the token returns `downgraded-bound-wrap-open` instead of
  cancelling it. MCP `wrap_cancel` and CLI `wrap-cancel` refuse in the same way, and
  `wrap-status` says a wrap is bound and prints no abandon command for it.
  `WrapOwnershipError` gains `bound`. `Store.wrap_bound_token()` reads it. New metadata key
  `wrap_bound_token`; a wrap is bound only while it equals `wrap_token`, so a value left by
  an older binary binds nothing.
- With no `wrap_token`, behaviour is unchanged.
- Known open: the bound guards `wrap_cancelled` only. `wrap_completed` without a token,
  `wrap_started(allow_restart=True)`, a cancel of a bound wrap whose lifecycle state is
  partial, and any anneal older than this release on the same store still end a bound
  wrap. `force` is open to any caller (MCP `wrap_cancel` takes it), so the bound stops a
  reflex, not a caller set on ending the wrap. A cancel by a token the caller read from
  `wrap-status` or `wrap_bound_token()` passes, by design. A caller's cancel by its own
  token that runs while its `prepare_wrap` is still running can find nothing open and then
  see the wrap opened afterwards: cancel again once `prepare_wrap` has stopped.
- Known open: `wrap-status` reads the snapshot, the gated session and the bound token in
  separate queries, so a wrap replaced between them can be shown with the newer wrap's
  gated or bound state (the bound flag is compared with the snapshot's own token, which
  removes the false "bound" case only). The output is advisory: a printed cancel names
  the snapshot's token and is refused by the store if that wrap is gone. The gated and
  started-at fields have had the same race since 0.9.22; one status-snapshot read closes
  all of them (codex L3).
- Run on a copy of a live store before the tests were written: two processes, a
  tokenless `wrap-cancel` arriving while the caller's `prepare_wrap` had not returned
  (refused), the caller's cancel by its own token afterwards (cleared), a peer's wrap left
  untouched by a cancel with the wrong token.

### Changed
- The wrap guidance for `## Decisions` says a `[decided]` line carries the decider's own
  words, quoted; a paraphrase or someone else's reading is written `[judged: <who>, <when>,
  <against what>]` and, if it stops work, names exactly what it stops.

### Fixed
- The `## Durable Facts` budget the wrap guidance shows is now the one the save warns
  against. With a `max_chars` passed to `prepare_wrap`, the guidance used to show a budget
  derived from that number while the save warned against the schema default's (Diogenes
  2026-10-04). One function, `schema_durable_budget`, now serves both.
- The MCP `recall` docstring said a facts-only reply replaces "No matching episodes found.";
  it is followed by it, as the code, tests and the 0.9.27 notes say (Diogenes 2026-10-04).

## [0.9.29] — 2026-10-04

### Fixed — a schema change can no longer slip in between prepare_wrap's read and the wrap's freeze
- `wrap_started(section_schema=...)` compares the passed schema with the live one under
  its write lock and raises the new `WrapSchemaMovedError` when they differ; nothing is
  written. `prepare_wrap` reports it as a capture-only result,
  `downgraded-schema-changed`: retry. Reproduced on 0.9.28: a `set_section_schema` from a
  second connection committing between the read and `wrap_started` left the wrap frozen
  on the old schema while the live schema was the new one.
- `set_section_schema` re-checks for an open wrap inside its own write transaction (the
  earlier check, before the lock, stays as a fast refusal).
- Behaviour change for direct callers: `wrap_started` no longer freezes a passed schema
  that is not the store's live schema. Set the schema first.
- The `set_section_schema` docstring no longer says the wrap reads the live schema at save.

## [0.9.28] — 2026-10-04

**0.9.27 was tagged on GitHub but never published to PyPI.** Its `prepare_wrap` guidance
could lead a composer to write `## Durable Facts (optional)`, which protects nothing (fixed
below). This release is the first on PyPI to carry everything in the 0.9.27 entry:
durable facts, typed-query recall, the cue wiring and the `outcome` fixes.

### Compatibility — `FLOW_SCHEMA` gains an optional seventh section
- `FLOW_SCHEMA` (and the `partnership` and `default` named schemas) include
  `Durable Facts`, marked optional. A consumer that compares a store's persisted headings
  to `FLOW_SCHEMA` exactly must accept a schema without it, or every store persisted
  before 0.9.27 is refused. `name_for_schema` already ignores optional sections and is
  the comparison to use. levain fixed its wrap guard in 0.5.6; upgrade levain with anneal.
- An existing store gains the section only when its operator re-runs
  `anneal-memory --db <path> set-schema <its schema name>` (migration entry
  `AM-DURABLE-FACTS`); a new store has it from `init`.

### Known open (since 0.4.4, not a regression)
- `prepare_wrap` reads the section schema before `wrap_started` freezes it, and neither
  `wrap_started` nor `set_section_schema` checks the other inside its write transaction. A
  `set-schema` from another process that commits between the two freezes the OLD schema
  into the wrap, and the save validates against it while the live schema is the new one.
  It needs a concurrent schema change during a wrap. The fix (compare the live schema inside
  `wrap_started`'s transaction, re-check for an open wrap inside `set_section_schema`'s) is
  planned for the next release.

### Fixed — durable-fact save warnings are bounded, and a near-miss header is named
- Every per-item list in the durable-fact save warnings is cut at 20 items with one line
  counting the rest: facts dropped by marker, markers that matched several facts (and the
  facts each one lists), lines a marker removed that the wrap wrote, untracked lines,
  over-cued and pattern-shaped lines, shared facts, and the re-inserted and stray-marker
  lists. In 0.9.27 only the dropped-by-marker lines were cut, so one marker matching 500
  facts still rendered all 500. The audit chain's `durable_dropped` and
  `durable_reinserted` still hold every fact.
- A `## ` header that contains the durable heading without being exactly it, and is not
  another section of the schema (`## Durable Facts (pinned)`, `## Durable Facts:`), draws a
  warning that its lines are not protected. In 0.9.27 such a header was silent, so a
  later wrap could drop its lines with no durable warning.
- `prepare_wrap` lists every section heading bare and says in its own sentence that
  `## Durable Facts` may be left out. 0.9.27 wrote "`## Durable Facts` (optional)" in the
  list, and a composer that copied the item without its backticks wrote
  `## Durable Facts (optional)`, which is not the durable heading, so the section parsed to
  no facts (measured on 0.9.27).

## [0.9.27] — 2026-10-03

### Fixed — `outcome --adopt-unbound` on a platform with no file lock (Windows)

- It refused with "nothing was written" after it had already minted the store's id into the
  database. Where Python has no `fcntl` (Windows) the CLI now refuses before minting, so the
  refusal writes nothing. Found by Windows CI 2026-10-03 (run 37159022302).
- Known and not fixed: on a filesystem that has `fcntl` but refuses `flock` (some NFS, CIFS
  or FUSE mounts), the store id is still minted before adopt fails on the lock, as in 0.9.26.
  The check above looks at the platform, not at the mount.
- Test-only: the cross-process audit-lock test raced its own marker file (the child created it
  before writing it); CI's Linux py3.11/py3.13 failures since 13e8094 were that race, measured
  on Linux under load (the exclusion check itself never failed). Windows tests for lock-only
  behaviour now skip or assert the documented refusal.
### Added — typed-query recall

- `retrieve_relevant(..., mode="prompt" | "query")` and `retrieve_patterns(..., mode=...)`.
  `"prompt"` (the default) is today's behavior, unchanged: it is the path a per-turn recall hook
  takes, and it keeps every precision gate. `"query"` is for a question an agent or operator asked
  on purpose, and returns more matches and weaker ones by design. The query-mode contract:
  one distinctive keyword is enough and one keyword hit is enough; the weighted-overlap bar and
  the distinctive-term anchor do not apply to episodes or to a pattern's own text; the evidence
  edge (a pattern reached through an episode the query matched) keeps the prompt-mode bar; there is
  no 80-character episode floor (a one-line episode such as "User is allergic to tree nuts." can
  match); a short token counts as a keyword when it is written ALL-CAPS or contains a digit, `_` or
  `-` (`SQL`, `API`, `S3`, `k8s`, `v2`; plain lowercase short words and stopwords stay out, and
  `extract_keywords` takes the same `mode`); up to `QUERY_CANDIDATE_LIMIT` (5000) matches of each
  keyword are fetched (prompt mode keeps its 400; a keyword's document frequency stays the exact
  `total_matching`, and the MCP word-match count reads "at least" when a keyword had more matches
  than were read); and each `search_episodes` match carries its `superseded_by`. The IDF weights,
  the ranking and the display caps are the same in both modes. Any other `mode` raises
  `ValueError`. The gates are parameters, not module constants rewritten at call time.
- Measured on the InMind bench, with no API calls (125 tasks, target episode in the top 3 for the
  raw task text): 4 hits in prompt mode, 34 in query mode; in the top 10, 4 and 53.
- `search_episodes(store, query, *, episode_type=None, source=None, since=None, until=None,
  limit=10, include_superseded=False)`: word-by-word episode search (query-mode scoring with the
  `Store.recall` filters applied in SQL). It returns `EpisodeMatch(episode, matched)` best first,
  where `matched` is the query keywords found in that episode.
- MCP `recall`: the exact-phrase match still runs first and answers as before. When it finds
  nothing, and the `keyword` is two or more words that reduce to at least one distinctive word, the
  tool ranks episodes by the words they contain (same filters) and says so in the reply, with how
  many of the query's words each episode matched. Without an explicit `limit` it lists the top 10
  and reports "Showing top 10 of N word matches"; an explicit `limit` is honoured. When an exact
  phrase hit fewer than three episodes and the keyword has three or more words, up to five word
  matches the exact search did not show follow under "Also matching by words:" (never more than
  the `limit` allows). A one-word keyword,
  an exact hit of three or more, a `limit` of 0 and an `offset` past the matches behave as before.
  An agent that sent `"bank export fmt_row64 CLI nightly rows"` used to get "No matching episodes
  found" although single words from it were in the store.
- MCP `crystal_recall` takes an optional `mode` (`"prompt"` default, `"query"`).
- Both `tool-integrity.json` manifests are regenerated (the `recall` and `crystal_recall` hashes).
- Known open: the per-keyword candidate fetches and the document-frequency counts behind the IDF
  weights are separate SQLite reads, not one snapshot, so a write landing between them can skew a
  weight slightly (`retrieve_relevant` has done this since 0.9.3); one read transaction in
  `Store` would fix it.

### Fixed

- MCP `recall` with a `limit` or `offset` of `3.0` crashed the word-by-word path and was an opaque
  SQLite error for `2.5`. A whole-number float is now read as that integer, and a bool, a
  fractional number, a string or null returns "Error: limit must be an integer" (same for `offset`).
  A negative `limit` or `offset` is read as 0, on the exact path and the word-by-word path alike.
- MCP `recall` with an `episode_type` that is not an episode type returned "Error: 'message' is not
  a valid EpisodeType" and no list of the valid values, so the caller could not correct itself. It
  now returns an error result that names them: "episode_type 'message' is not one of: observation,
  decision, tension, question, outcome, context."
### Added — durable facts

- A new section role, `durable`, and an optional `## Durable Facts` section in `DEFAULT_SCHEMA`
  (after State) and `FLOW_SCHEMA` (after Active Threads). `SectionSpec` gains an optional
  `optional: bool` key; only a `durable` section may be optional, and a schema may have one.
  An optional section is not required by `validate_structure` and is ignored by
  `name_for_schema`, so a store that persisted the default or partnership schema before this
  release keeps its schema, its name and its exact wrap package and save behaviour (checked on a
  copy of flow's store: package text, save result and saved bytes identical to 0.9.26). A new
  store and a store with no persisted schema get the section; an existing store opts in by
  re-setting its schema.
- The save invariant (`validated_save_continuity`): every `- ` line of the prior continuity's
  durable section must be in the new text's, compared by its whitespace-normalised fact part. A
  missing line is re-inserted verbatim (the section is re-created at its schema position if the
  wrap left it out) and named in a warning after the commit. It is never a refusal. The only way
  to remove a line is a marker line in the section, `[drop-durable: <exact line text>]` (the fact
  part or the full line); the marker is removed and the drop is recorded on the
  `continuity_saved` audit event as `durable_dropped` (re-insertions as `durable_reinserted`). A
  marker naming no prior line is removed with a warning. A re-inserted line that looks reworded
  as a new one (token overlap >= 0.6) draws a warning naming the marker to use.
- Cue words: a durable line may end with `— cues: a, b, c` (also `-- cues:` and `| cues:`). A
  line whose fact is unchanged but whose cues changed is an update, not an omission. More than
  eight cues on a line draws a warning. New module `anneal_memory.durable` with the one parser,
  `parse_durable_facts(text, schema) -> list[DurableFact]` (exported from the package).
- Size: the durable section has its own budget, 15% of `max_chars`, on top of `max_chars`
  (`schema.durable_budget`); `default_max_chars` is unchanged for every schema. Over the budget
  the save warns and keeps every line. Re-inserted lines only add to the new text, so they can
  never make the catastrophic-shrink gate refuse; a wrap that left out a large durable section,
  which that gate refused before, now saves with the lines back.
- Wrap package guidance (only for a schema with a durable section): what belongs there (InMind's
  keep criterion), one line per fact, cue words, the drop marker, the current-value-plus-pending-
  transition shape, and the section's size against its budget,
  `Durable Facts: <current> / <budget> chars`.
- Parsing and save checks (review round): facts are `- `, `* ` or `1. ` bullets, and an indented
  line under a fact continues it (carried and re-inserted with it); any other line in the section
  draws a "not tracked" warning. Every `## Durable Facts` section counts: a second one's facts are
  protected, and a wrap with several has them merged into the first, with a warning. A durable
  section header is the exact heading, compared case-insensitively (`## durable facts` counts;
  the same rule decides header ambiguity), so `## Archived Durable Facts` is not one. CR and CRLF are read as LF, a bullet-form drop marker is
  always a marker, and a rebuilt text keeps its dominant line ending. A rebuilt section has its
  runs of blank lines collapsed. The reword check caches token sets, names at most 20 pairs and
  summarises the rest. New warnings: a re-inserted line that may be superseded by a new one
  (two shared cue words, or two shared identifier-like or uncommon tokens); a durable line shaped
  like a pattern line; two lines sharing one fact; a marker that also removed a line the wrap
  wrote; an unknown marker now names the closest prior line. `– cues:` (en dash) is accepted.
  The save result gains `durable_warnings` (present when the schema has a durable section), and
  the wrap package lists the current pending-transition lines for the composer to re-check.
- Review round 2: the catastrophic-shrink gate's whole-document backstop leaves the durable
  section out of both sides, as it does the graduating section, so dropping durable lines by
  marker cannot trip it. A cue suffix is read only on a fact's last physical line, and the fact's
  identity includes its continuation lines, so a continuation under a cue line is never swallowed
  as cues. The durable section is measured in raw chars (CRLF counts two), the same basis as
  the document length the backstop subtracts it from. An optional heading counts toward header ambiguity only as an exact header, so
  `## Decisions (durable facts)` is a Decisions header. Re-inserted lines are byte-for-byte
  (trailing spaces kept). Closest-line hints for unknown markers are capped at 20, with one
  summary line for the rest. The audit `durable_dropped` / `durable_reinserted` entries carry the
  whole fact, every physical line joined with `\n`; warnings show a multi-line fact on one line,
  joined with ` / `. A marker that drops more than one prior fact (a first line several facts
  share) warns, naming them; a dropped fact is attributed to the first marker that names it.
  Every fact a marker drops is in the audit chain's `durable_dropped`; the warnings and
  `durable_warnings` name the first 20, `Durable facts: dropped by marker: <fact>`, and one
  summary line counts the rest. The exact-heading rule folds case with `str.lower`, as the
  schema's duplicate-heading check does. The durable section's raw
  size is measured with lines split on `\n` only, as `measure_sections` splits them.
- Known open: (a) a writer calling bare `Store.save_continuity()` between a validated save's read
  and its rename is overwritten, durable lines included; this holds for all continuity content,
  and bare save is the documented bypass of the pipeline. (b) The save-time durable budget is
  computed from the schema's default `max_chars`, not from a `max_chars` passed to
  `prepare_wrap`, which is not frozen into the wrap. (c) The durable parser is fence-unaware,
  like `validate_structure` and every other section header: a `## ` line inside a fenced code
  block is a header. Measured on this build: a `## Durable Facts` header inside a fenced block in
  another section is read as a durable section. If the real section is left out, an omitted prior
  fact is re-inserted there, after the block's closing fence (at the end of that section); if the
  real section is kept, the two are merged, so the fenced header is removed and the block's
  remaining lines (its closing fence included) move into the real section, leaving the block
  in the other section unclosed. Either way the fenced `- ` lines become tracked durable facts,
  and the fence line draws a "not tracked" warning. A heading-like line inside a fenced block
  within the durable section (```` ``` ```` then `## Notes`) ends the section: lines after it,
  including `- ` facts after the block, are not durable facts, and are dropped without a durable
  warning if a later wrap leaves them out. A drop marker inside a fenced block within the
  durable section is applied like any other marker: measured, a ```` ``` ```` block holding
  `[drop-durable: - example fact]` dropped that fact (and the wrap's own copy of it), and the save
  reported `dropped by marker: - example fact`; the empty fence lines stay in the section, each
  with a "not tracked" warning. (d) A decorated header such as `## Durable Facts:` or
  `## Durable Facts (pinned)` is not the durable heading. Measured: its lines are kept as written
  but are not durable facts. If the prior continuity had a real `## Durable Facts` section, the
  save re-creates it, so its facts appear twice (under both headers); if the decorated header held
  the only copy, a later wrap that leaves those lines out drops them with no durable warning.
- Migration manifest entry `AM-DURABLE-FACTS` (0.9.27): what the section is, that new stores get
  it and an existing store gets it only when its operator re-runs
  `anneal-memory --db <path> set-schema <its schema name>` (or `store.set_section_schema(...)`), and a
  suggested edit that points composers at the section and leaves the detail to `prepare_wrap`.

### Added — MCP save_continuity reports durable-fact warnings

- MCP `save_continuity` appends the save's `durable_warnings` (a re-inserted durable line, a drop
  marker that named nothing) to its result text under "Durable facts:", because a post-commit
  warning never reaches an MCP client any other way. A result with no warnings adds nothing.

### Added — durable facts come back on the recall paths (cue wiring)

- `retrieve_relevant(..., durable=True)` returns `RelevantResult.facts`, a list of the new frozen
  `RelevantFact(fact, line, matched, source)`: the durable facts (the `## Durable Facts` section
  of the store's current continuity, parsed with the store's schema) that the query cues. `facts`
  defaults to empty, so existing constructors and consumers are unaffected, and `patterns` and
  `episodes` are identical with the tier on or off. A store with no continuity, no durable
  section, or an unreadable continuity gives an empty `facts`; the tier never raises.
- The rule, and why it is not behind the retrieval gates. The tier runs before the keyword floor
  and does not use the score bar, the distinctive anchor or the hit floor, on purpose: the
  composer wrote cue words for a fact, and a one-word prompt such as "restaurant?" must be able to
  bring it up. It runs on every prompt, so its precision guard has six parts instead.
  (1) A fact surfaces when a query token equals one of its cue tokens (a cue phrase is split into
  word tokens). Equality is on whole tokens, never a substring, lowercase, after light stemming on
  both sides (one trailing `s` removed while three or more characters remain, or `es` / `ing`
  while four or more remain, so `restaurants` and `recipes` match their cue, and `rating`, `files`
  and `lines` do not collide with `rat`, `fil` and `lin`; `restaurateur` matches nothing). A token
  under three characters or a stopword never matches. (2) A cue or fact word that is inert in this
  store never matches: it is found, as a whole word, in more than `DURABLE_GENERIC_DF` (10%) of
  the store's own episodes. `compute_durable_inert_tokens(store, facts)` counts that in Python over
  the episodes in pages (`cat` is not found in "category", `rent` not in "current"), and a store
  with fewer than `IDF_MIN_CORPUS` (50) episodes gets the empty set. The prompt path never counts
  anything: it reads the set from the metadata key `durable_inert_tokens`
  (`{"tokens", "continuity_hash", "episodes", "threshold"}`). It fails closed: the key is valid
  only when it parses with the expected fields and types, its `continuity_hash` is the SHA-256 of
  the current continuity (line endings read as `\n`, which is what `load_continuity` returns, so a
  CRLF continuity matches itself), and its `threshold` is the current `DURABLE_GENERIC_DF`. With a
  missing, corrupt, stale or differently-tuned key the durable tier is withheld (`facts` is empty,
  and MCP `recall` / `crystal_recall` list none) until the next wrap writes a current one. A store
  under `IDF_MIN_CORPUS` episodes still gets a valid key, with an empty set, so a cold store keeps
  working. If the save-time computation fails, the save removes the old key in the same
  transaction rather than leave a stale one. The set is the store's own, not a shipped list: one derived from a general chat
  corpus marks "restaurant", "dinner", "recipe" and "food" generic at a 5% cut-off, which are the
  cues the tier exists for. (3) A prompt with more than `DURABLE_SHORT_PROMPT_TOKENS` (2) usable
  tokens, not counting tokens that are inert in this store, needs two DISTINCT query tokens that
  matched: a token matching a cue and a fact word counts once, and so do inflections of one token.
  A short prompt still cues on one. (4) The fact
  text alone cues a fact only through `DURABLE_FACT_TEXT_MIN` (2) distinct distinctive words of it
  (`extract_keywords` in the call's mode); a cue match is the primary path. (5) Only the first
  `MAX_DURABLE_QUERY_TOKENS` (12) distinct usable query tokens are considered, so a pasted
  document costs what a sentence costs, and the tier cannot raise: any failure gives an empty
  tier. (6) At most `MAX_DURABLE_FACTS` (2) surface per call, ranked by distinct matched query
  tokens, then section order. `source` is `"cue"` when a cue matched and `"fact"` when only the
  fact text did; `RelevantFact.cue_matched` and `.fact_matched` keep the two kinds of match apart
  and `.matched` is their union. Each number is a module constant.
- Measured on the InMind bench with all 125 cue lines in one continuity (a store larger than any
  real one), the shipped `retrieve_relevant` in prompt mode, API-free. TUNING-ONLY: the rule's
  numbers were chosen on set A (even task ids and 50 off-topic everyday prompts) and the held-out
  set B (odd task ids and a second 50 prompts, written before any result on it) shows how it
  generalizes; neither is a claim about a real store, whose cues, facts and episodes differ. Set B
  (68 tasks): the tier as first built surfaced the task's own fact for 30 of 68 task-text queries,
  a wrong fact for 51 calls (mean 1.09 per call), and some fact for 31 of 50 off-topic prompts;
  with rules (3) and (4) only, 22 own, 27 wrong calls, 7 of 50; shipped, 19 own, 19 wrong calls
  (mean 0.34), 2 of 50. On the indirect query type: own fact 2 of 68 in each configuration, wrong
  calls 52, 8 and 4. Set A (57 tasks), shipped: 8 own, 16 wrong calls, 4 of 50 off-topic. A store
  with well-chosen cues and few shared words will lose less. Cost: about 7 ms per prompt on
  a 247-episode store with 125 facts, and a 160-token prompt on a 12,000-episode store stays
  under 50 ms (the metadata read is the only store access beyond the continuity). Reproduce with
  `python scripts/cue_precision.py --cue-reach <cue_reach.json> --bench-dir <inmind>/bench/inmind`.
- `validated_save_continuity` writes that set. For a store whose schema has a durable section it
  computes `compute_durable_inert_tokens` over the facts of the exact text being saved, before
  the save's transaction opens (a failure there costs nothing: the key is simply not written),
  and writes `durable_inert_tokens` inside the same transaction as the wrap row, so it commits
  or rolls back with the save and always names the continuity it was computed for; the recall
  path checks the hash as well, so a continuity written any other way turns the filter off. A
  store without a durable section writes nothing. On a copy of flow's store (no durable section)
  the wrap package, save result, warnings, saved bytes and metadata keys are identical to 0.9.26.
  Cost: about 0.4 s on a 12,000-episode store (120 words each, 25 facts), once per wrap.
- Two new `durable_warnings` (and `UserWarning`s) from the save: "cue 'deploy' appears in more
  than 10% of this store's episodes, so it will not cue anything; add a more specific cue" for
  each inert cue token, and "cue 'db' is too short to match; spell it out" for each cue token
  under three characters, each named once per save.
- MCP `recall` with a `keyword` (first page, `limit` above 0, and no `since` / `until` / `source` /
  `episode_type` filter, since facts are not episodes; a negative or whole-number-float `limit` /
  `offset` is normalised once, so `offset: -3` behaves exactly like 0) lists the facts its words cue first, under
  "Durable facts matching your words:", each as the fact text (not its cue list) plus "(cue: word)"
  for a cue match or "(matches: word)" for a fact-text match, then the episode output; a call that
  matched no episode keeps "No matching episodes found." after the facts block. MCP `crystal_recall`
  does the same ahead of its patterns, with its own miss line after the block. Both tool
  descriptions say so (manifests regenerated).
- Known open: a store's inert-token set reflects its episode corpus as of the last wrap. Episodes
  recorded, deleted or pruned between wraps (including supersessions recorded by the same wrap)
  are not reflected until the next wrap recomputes it.
- Tool descriptions: `limit=0` (`recall`) and `max_patterns=0` (`crystal_recall`) return nothing at
  all, facts included, and both name the fact-text path (two distinctive words of a fact's text).
  The `recall` description says the "Also matching by words" top-up follows a phrase of three or
  more distinctive words (manifests regenerated).
- `crystal_recall`'s associative pattern read no longer loads the continuity a second time for
  facts it discards.
- A harness that renders `RelevantResult` must read `result.facts` to show them; `patterns` and
  `episodes` are unchanged. The documented render is `Durable fact (cue: restaurant): tree nut
  allergy`, built from `.fact` and the first of `.cue_matched` (`matches` and `.fact_matched` for a
  fact-text match).

## [0.9.26] — 2026-10-03

### Removed — the Hebbian hop in pattern recall (BREAKING for code that imports the hop constants)

- `retrieve_relevant` (and so `crystal recall`, MCP `crystal_recall` and any harness hook built
  on it) no longer follows the one Hebbian hop from a query's matched episodes to their co-cited
  episodes. Associative recall is now the evidence edge alone: query → keyword-matched episode
  → the patterns whose `evidence` cites it. The measurement that decided it: on flow's store the
  hop had surfaced 0 of 788 production pattern exposures (2026-09-29), and on 2026-10-03 a store
  copy given the cheapest fix (co-citation links among each pattern's own evidence) still showed
  no pattern surfaced by the hop that the evidence edge had not already surfaced, over 1,000
  replayed real prompts at the shipped constants and at double link strength. Its only firing
  path, in a wide-open configuration, went around the evidence-IDF hub guard.
- Removed with it: the module constants `ASSOC_SEED_LIMIT`, `ASSOC_FETCH_LIMIT`,
  `ASSOC_MIN_STRENGTH`, `ASSOC_HOP_FACTOR` and `ASSOC_STRENGTH_NORM` in `anneal_memory.retrieval`
  (code that set them to tune the hop should drop those lines). `ASSOC_SCORE_THRESHOLD` stays.
- `RelevantPattern.source` is now only `"keyword"` or `"evidence_edge"`. `"graph_hop"` stays
  documented because receipts written by 0.9.6 through 0.9.25 carry it.
- Unchanged: Hebbian links still form at each wrap and decay, and feed the `associations` stats,
  the `graph` export and AM-WARN. The `associative` parameter keeps its meaning (the evidence edge
  on or off). Recall results are identical wherever no link touched a pattern's evidence (as on
  the measured store). Where one did, a pattern loses the +0.1 multiplicity bonus a hop-reached
  evidence episode gave it, and a pattern reachable only through the hop (including one whose
  directly matched evidence is a hub held below the bar by the evidence-IDF) no longer surfaces.
- Descriptions that called recall Hebbian are corrected: MCP `crystal_recall`'s tool and
  `associative` descriptions (both `tool-integrity.json` manifests regenerated), CLI `crystal
  recall` help and its stderr breadcrumb (now "episodic store unavailable"), the server's log
  line, and the wrap guidance and AM-LINKGATE text, which said missing links make recall go dark.
  A 0.9.26 migration entry tells adopters whose instruction files carry that rationale.

### Removed — the AM-LINKGATE save refusal

- `validated_save_continuity` no longer refuses a wrap in which two or more pattern lines offered
  co-citation pairs and the association write formed or strengthened none (added in 0.9.11,
  `spore-721`). That wrap now saves, and AM-WARN Signal B ("Co-citation pairs were available this
  wrap but 0 associations formed or strengthened") still warns on it; the refusal's condition was
  a subset of Signal B's. Why: with the hop retired above, pattern recall no longer reads episode
  links, and blocking an identity save over a layer recall does not read cost more than it bought.
- `allow_unlinked` is a deprecated no-op, still accepted on `validated_save_continuity`, CLI
  `save-continuity --allow-unlinked` and MCP `"allow_unlinked"` so existing callers do not break.
  A literal `True` emits one `UserWarning` after the save commits saying it does nothing.
  `linkgate_overridden` stays in the save result and is always `false`; the CLI text line and the
  MCP result line that printed an override are gone (`--json` keeps the key). The CLI help and the
  MCP schema description say it is deprecated (both `tool-integrity.json` manifests regenerated).
- AM-WARN Signal C (AM-LINKGATE: graduations validated but none offered a co-citation pair) is now
  a quiet stat: it no longer sets `association_warning` or emits a warning. The case stays visible
  as `associations_formed == 0` and `associations_strengthened == 0`. Signals A and B are unchanged.
- The wrap guidance no longer presents co-citation as a per-wrap duty. It now says to cite every
  episode that genuinely supports a pattern (one id is fine, never pad), that co-citing 2+ in one
  tag forms a Hebbian link, and that those links feed the stats and `graph` export, not recall.
  The 0.9.26 migration entry says the same for adopters' instruction files.

## [0.9.25] — 2026-10-03

### Fixed — a cancel refusal no longer points a gated wrap at a cancel the gate refuses

- A wrong-token cancel of a wrap prepared under the consolidate gate by another session told the
  caller to cancel again without a token (MCP `wrap_cancel`, CLI `wrap-cancel`, and
  `WrapOwnershipError`'s own text). 0.9.22 refuses exactly that cancel, so the advice led only to
  a second refusal. For a gated wrap these texts now say that ending it is that session's or the
  operator's decision and point at `status` / `wrap-status`, with no recipe, matching
  `WrapCancelGatedError`. When the caller IS the preparing session (`session_id` /
  `--session-id`), every surface, the library included, says the wrap is a different one under
  its own session and that a cancel without the token, keeping the session id, ends it.
- A wrong-token cancel that also passed `force` (CLI `--force`) now says force is ignored while a
  token is given, instead of calling the end of the wrap "the operator's decision".
- **Partial (corrupt) wrap state now has a guarded recovery on every surface: MCP `wrap_cancel`
  `partial: true` and CLI `wrap-cancel --partial`**, the existing `wrap_cancelled(expect_partial=
  True)`. It clears the store only while it holds partial state, needs no token, and refuses with
  nothing changed if a healthy wrap has replaced it or the store is idle; it cannot be combined
  with a token. Every partial-state recovery text (the wrong-token refusals on all three
  surfaces, the four `load_wrap_snapshot` integrity errors, CLI `wrap-status` /
  `wrap-token-current`) now advises it instead of a plain cancel, which would also end a healthy
  wrap a peer started after clearing the partial state. The wrong-token refusal also no longer
  says a partial state whose token survived has "no usable token". MCP tool description and
  schema changed; both `tool-integrity.json` manifests regenerated. The transports pass
  `expect_partial` only when asked, so the plain call is unchanged.
- `WrapOwnershipError` gains `gated_session` (read under the same lock as the token compare;
  `None` when the wrap was ungated), `session_id` (the caller's), `force`, and `expect_partial`
  (True only for an `expect_partial=True` refusal; test it rather than `expected`, which holds
  whatever token the caller passed); all survive pickling.
- `WrapInProgressError` adds that, if the wrap was prepared under the consolidate gate, it is
  the preparing session's or the operator's to end, and a plain cancel of it is refused.
- Three corruption errors that can fire on a complete gated wrap (an unreadable frozen section
  schema, a pre-snapshot wrap with none, an unreadable frozen re-derive root map) said to run a
  plain `wrap-cancel`; they now name the token cancel. The partial-state recovery texts are
  unchanged: partial state is never gated.
- The bundled skill (`skill/anneal-memory/SKILL.md`) no longer says a plain cancel clears a wrap
  you did not open when that wrap is gated.

## [0.9.24] — 2026-10-03

### Added — compare-and-mutate on `CrystalStore`

- Every crystal record carries `rev`, an opaque revision token, in what `get`, `list_crystal`,
  `active`, `surface_rewarm_candidates` and the write methods return, and in the CLI
  `crystal ... --json` output. It is a digest of the record's content and of whether it is live or
  retired: computed, never stored, so the file format is unchanged. It ignores telemetry
  (`crystal.REV_EXCLUDED_FIELDS`), so a `touch` or a surfaced-count fold does not change it.
- `CrystalStore.crystallize(..., expect=)`, `update(..., expect=)` and `retire(..., expect=)`: a
  compare-and-mutate under the store's file lock, so it holds across processes. Pass the `rev` you
  read, or `None` to require that the name not exist. A mismatch raises the new
  `CrystalConflictError` (a `CrystalError`) carrying the current record, and writes nothing.
  Leaving `expect` out keeps the previous behaviour. Because `rev` is derived from content, a
  content change written by an older anneal is also detected.
- Not provided: a rollback helper. `crystallize` cannot restore a lower level or move a row back
  into the retired list, so a caller's rollback needs its own locked restore that skips names
  whose `rev` moved.

### Added — Worth

- `OutcomeLog.record_if_missing()` appends only what an exposure lacks (labels only when it has
  none, the outcome only when it has none), reading and appending under one hold of the lock
  `record()` takes (POSIX; without `fcntl` there is no lock). A label written concurrently by
  another process, e.g. a human `anneal-memory outcome`, is no longer overwritten, as it could be
  with `latest()` followed by `record()`. It never writes an `exposed`-only record (the shape
  released readers skip) and returns `None` when nothing was missing.
- `compute_worth(..., receipts=...)` reports `exposed_unrecorded` per crystal: receipts that
  exposed it and have no record in the outcome log at all (keyed by `event_id`). Report-only; no
  log format change. `load_receipts()` reads receipt JSONL; `anneal-memory worth --receipts
  PATH...` shows it as an `unrec` column. Without receipts the output is unchanged.

### Added — outcome-log store identity

- Every store gets a `store_id` (`uuid4().hex`) in its metadata, seeded on write-capable opens
  beside `format_version` and never rewritten; `Store.store_id` reads it (`None` when only a
  read-only open has run since the upgrade). Export/import does not copy it.
- The `store_id` mint is not under the require-baton gate: it is seeded in `Store.__init__`'s
  schema init on every write-capable open, alongside `format_version` and the default metadata.
  The baton guards the consolidate recompose; seeding a metadata row is an ordinary write.
- `OutcomeLog(path, store_id=...)` stamps `"store"` on every record it writes and sorts the log
  into bound (this store), unbound (no `store` key: everything written before this release, or by
  a caller passing no id) and foreign (another store). `latest()` and `compute_worth()` count
  bound and unbound as before and never foreign; `OutcomeLog.binding()` and the report's
  `store_id` / `bound` / `unbound` / `foreign` / `foreign_stores` / `all_foreign` say how it
  sorted. Writing to a log whose records are ALL another store's raises
  `ForeignOutcomeLogError` (a `ValueError`) naming both ids. No log-version bump: released
  readers read stamped records unchanged (measured on 0.9.23). Without `store_id`, nothing
  changes.
- `anneal-memory outcome` and `worth` bind the log to the `--db` store. Both refuse (exit 1) a file
  that is not an anneal store: an `episodes` table and a `format_version` row are the proof, and a
  `store_id` row is not; a store written by a newer anneal refuses as it does on every open.
  `outcome`, a write path, takes the writer lock only when the id is missing, and then re-proves
  the schema, the version and the id and writes only that row in ONE transaction, so the file
  proven is the file written; it validates the whole record first, so a rejected command writes
  nothing to the store. `worth` stays
  read-only and never mints: on a store with no id yet it reports "no id yet" and counts the
  log's unstamped records as unbound (stamped ones are foreign), writing nothing to the store.
  `worth` prints a loud line for an all-foreign log and EXITS 1 (with `--json`, a `warning`
  field and `all_foreign`), since zeros from the wrong log are not a clean measurement, and a
  `bound / unbound / foreign` line whenever the log is not all bound; `outcome` refuses an
  all-foreign log. A `worth` that read "no id yet" while an `outcome` minted one re-reads once.
- `OutcomeLog(..., bind=True)` with `store_id=None` reads a log bound to a store that has no id
  yet (refusing writes), so a caller passing `store.store_id` straight through is not silently
  read as unpartitioned when it is `None`.
- `anneal-memory outcome --adopt-unbound` (`OutcomeLog.adopt_unbound()`): an explicit operator act
  that appends one marker `{"v": 1, "adopt": true, "store": <id>, "ts": ...}` binding the unbound
  records before it to this store. Nothing is rewritten; a second run with nothing unbound writes
  nothing. It binds EVERY unbound record, including any that a store replaced at the same path
  left behind, so check the log is this store's first. It changes no count (unbound records are
  already counted), only the report and how later readers classify them. It refuses where there
  is no file lock (Windows), since two concurrent adoptions could both report success. A line
  carrying `adopt` is a marker only in exactly the marker's shape (`v`, `adopt: true`, `store`, `ts`
  and nothing else, `v` an integer); any other is a skipped line. Readers older than this release skip the marker as one unreadable line and count
  nothing from it (measured on 0.9.23).
- Known and not fixed: `outcome` checks the store's schema version and then appends to the log,
  under different holds. If a NEWER anneal migrates the same store between those two steps, the
  older process still appends one record in the older format. The intended rule is one anneal
  schema per store; the class fix is designed, not built (append logs stay readable at every older
  `v`, and SQLite writes are refused by triggers installed with the first schema bump).

### Added — a schema bump can refuse writers that are already open

- Every connection this release opens to write a store (`Store`'s own and the CLI's store-id mint)
  registers an SQL function, `anneal_writer_schema()`, returning this release's schema version. No trigger uses it yet. The first release that raises the schema
  version will install write triggers that abort when it is below the store's stamped
  `format_version`, so a process that opened the store before that migration is refused inside
  its own write transaction instead of writing an older-schema row (the open-time check cannot
  see a migration that happens after it). Releases before this one do not register it, so those
  triggers refuse them too, with "no such function".
- A test pins the released version-1 outcome-log record shapes: a later release that changes the
  record writes a new `v` and keeps reading these.

### Fixed

- The outcome log reads a record only when its `v` is the integer `1`. A line carrying `v: true`
  or `v: 1.0` was read as a version-1 record, because both compare equal to `1` in Python; it is now
  skipped and counted as a bad line.
- `anneal-memory outcome` and `worth` refuse a `--db` that does not exist, is a directory, or
  cannot be inspected (exit 1), as the commands that open the store through `_open_store` refuse a
  missing path (`init`, `migrate`, `derive` and the crystal and spore commands keep their own
  handling). A `--db` naming an unknown `~user` is refused there too instead of printing a
  traceback; other commands that expand `--db` themselves still do. The check runs once when the
  command starts; a database removed after that is not noticed. `worth` on a crystal-only
  location (no episodic database) is therefore refused. They exited 0 (Diogenes 2026-10-03 MED):
  `outcome` wrote labels to an orphan log, creating its directories, and `worth` reported 0
  exposures as a clean measurement.
- An EXISTING file that is not this store is answered by the store identity above, not by judging
  the file's contents (four review rounds on 10-03 showed that refuses real stores or accepts
  impostors). A non-anneal file refuses; a log left beside a store replaced at the same path is
  reported as foreign and never written into. Not closed: a log whose records predate store ids
  stays unbound, and so is still counted, until an operator adopts it or it is moved.
- `fold_surfaced` / `crystal fold-surfaced` no longer creates `<stem>.crystal.json` on a store
  that has none. That file's existence is the wrap path's opt-in to the crystal tier, so a fold
  could silently opt a store in. With no crystal file the fold writes nothing and returns
  `store_missing=True`, `mark=None`.
- An outcome record appended after a torn last line (a crash before the newline) was glued onto
  it, losing both lines. Appends now start a new line, so only the torn line is lost. `record()`
  now opens the log read-write to check the last byte, so a write-only log refuses.
- A gated wrap's save refusals named a tokenless `wrap-cancel`, which 0.9.22 refuses for exactly
  that wrap; they now name the token cancel. The wrap instruction no longer says a
  `[supersedes:]` marker may go "anywhere": inside a derived-state section it refuses the save.

### Changed — 0.9.13 follow-ups (spore-1170)

- **`anneal-memory prepare-wrap` exits 3 when the wrap is downgraded**, for any reason the library
  gives: the store requires the baton and the CLI holds none, another session's gated wrap is open, or
  the wrap was replaced while deciding. It exited 0, so a caller that checks the exit code read a
  refused wrap as success; one caller in practice then read the token-less package as "no new
  episodes". The status and message are still printed on stdout, in text and `--json`, and the message
  now also goes to stderr. An `empty` result (nothing to compress) still exits 0, except on a store
  that requires the baton, where the gate runs first and an empty store downgrades (exit 3). 3 is the
  CLI's existing "nothing was done, and that is the answer" code (`continuity --rederive`).
- **The JSON export carries `consolidate_requires_baton`**, and `anneal-memory import` warns on stderr
  when the export's store required the baton and the target store does not, including an export with
  no episodes. Import still never sets a
  policy on the target; that stays the operator's act (`Store.set_consolidate_requires_baton`).
- Tests for `validated_save_continuity(compost=...)`'s `TypeError` cases (a bare string or bytes, an
  empty or padded name, a non-string), each asserting nothing was written.

### Fixed — a writer can no longer quarantine the manifest `audit-repair` just rebuilt (spore-1030)

Reproduced with two real processes before the fix: a writer read the old invalid manifest and paused;
`anneal-memory audit-repair` ran in another process and returned `repaired=True`; the writer then
renamed the rebuilt, valid manifest to a new `.corrupt-<stamp>` marker, and `verify()` reported the
trail quarantined. It happened both after repair had returned and inside repair's last check.

Every change to the manifest now happens under one cross-process lock, `<stem>.audit-manifest.lock`
beside the database, taken ONCE per public operation for everything that operation does to the
manifest: `log()` (and `stats()`) when it initializes or rotates, covering orphan adoption, the chain
seed, rotation and retention cleanup together, and `audit-repair` from its first listing to its return.
The internals require the lock rather than taking it, so it is never nested, and it is taken before any
rename: a lock that cannot be taken refuses each step it would have covered, with nothing sealed or
moved. One span closes a window the earlier per-step spans left open, reproduced with a real second
process: adoption saw a quarantined manifest, an `audit-repair` in another process rebuilt it before the
seed, and the seed refused the write while telling the operator to run the repair that had just
succeeded. A quarantine renames only under the operation's span, after listing the markers and reading
the manifest again; that re-read narrows, without closing, the window for a writer that does not hold the
lock (one whose lock degraded to none, or an older anneal-memory writer, which takes no lock;
mixed-version writers stay unsupported). The lock serializes manifest changes, not appends: two
writer processes on one trail still fork the chain, as before, and a single writer per trail remains the
contract. A call back into the same trail while it holds the manifest lock (from a logging handler during
initialization, rotation, adoption or retention) is refused at the top of `log()`, and that nested event is
not recorded; a call from `on_event`, which runs after the lock is released, is not refused; a handler that opens a second trail
or store on the same database while an operation holds the lock waits on it with no timeout, so a handler
must not. The lock is released
before the entry is appended and before `on_event` runs, and when its descriptor closes or the process
dies. It is
opened read-write (Linux NFS needs that for an exclusive lock), and read-only when this user may not
write the lock file (another user's, or a restrictive umask). A symlink, FIFO or directory at its path is
refused rather than followed or silently ignored. It blocks with no timeout: a stopped holder delays
other processes' rotations and quarantines until it exits.

Forking is not supported: do not fork a process while an `AuditTrail` in it is in use; a child must open
its own `AuditTrail`. A child forked while the lock is held inherits the descriptor, and so the lock.

A process whose orphan adoption at its first write does not finish its scan (the lock cannot be taken,
the manifest cannot be read, or the directory cannot be listed), with no usable active file and sealed
files on disk or a directory it cannot list, refuses that write instead of continuing the chain from the
manifest: a crashed rotation's orphaned week could be newer than the manifest knows, and continuing past
it forked the chain for good (measured for the lock and the unlistable directory, each with the refusal
removed or skipped). A quarantined manifest is not refused here; it anchors on the newest sealed file on
disk. The refusal names its cause, and the next write retries; a cause that does not clear refuses every
write (and `audit-repair`) until it is cleared; the error names the lock path and the OS error, and
gives no remedy, because removing a lock file another process holds would split the lock.

Diagnostics in `audit.py` go through its own logger, `anneal-memory.audit` (a child of `anneal-memory`,
so handlers set there still apply by propagation, and its level applies while `anneal-memory.audit` has
no level of its own; a filter on `anneal-memory` does not, because logging never runs a parent logger's
filters, so put it on `anneal-memory.audit` or on the handler. Records from this module were named
`anneal-memory` before). Every diagnostic sits on a degrade, refusal or recovery path, and an
application's logging code that raised replaced those outcomes (L3 10-03, run), so each emission (record
creation, filters, handlers) is one guarded call: an `Exception` from any of it is swallowed and this
module writes the message to stderr instead, one copy of its own (a handler that wrote to stderr before
raising is not counted). For that record, handlers after the raising one receive nothing.
`BaseException` subclasses that are not `Exception` (`KeyboardInterrupt`, `SystemExit`,
`asyncio.CancelledError`) still propagate. The registered logger itself is not re-classed or wrapped:
two earlier, unreleased shapes did that, and one made `import anneal_memory` raise `TypeError` under
an application's slotted logger class (L3 10-03, codex HIGH, run).

An unreadable or corrupt sealed week newer than the manifest, with no usable active file, now REFUSES the
write instead of letting the chain continue from the manifest past it (Phill, 2026-10-03; this supersedes
round 10's "a permanently bad orphan must not block writes", which let the chain fork past history that
only `verify()` reported). The refusal holds on every path that would continue the chain: the open's
seed and a same-process rotation whose active file is missing (L1 10-03, run: the second path wrote past
the week and left `verify()` invalid after repair). It names the file and its error and the ways out, in
order: a permission or I/O error is fixed and the write retried, and writes resume with no gap; a CORRUPT
week (a broken compressed stream) is set aside by `anneal-memory audit-repair`; a read error that cannot
be fixed is set aside only with `audit-repair --set-aside-unreadable` (Phill, 2026-10-03: "corrupt-only by
default plus the flag"), because a set-aside is one-way once a write follows. Without the flag, repair
refuses a week that only failed to read, naming the error and writing nothing. With a valid manifest it
renames each such unmanifested sealed week none of whose copies can be read to
`<name>.unreadable-<UTC stamp>`, never deleting it, and records each in a new manifest field, `set_aside` (`filename`, `set_aside_as`, `period`,
`cause`, `at`), saved BEFORE the rename so a moved file is never unrecorded. Writes then continue from the
manifest's tip; the week can be renamed back only before the next write. Repair sets a week aside only
when the active file holds no valid entry (the refusal's own case): with entries in it the chain may run
through the week, and moving it would leave a gap mid-chain, so repair refuses and names it. A rotation
that finds its active file missing re-seeds from the manifest rather than from the hash it had cached (that
hash was the tip of a week that may since have been set aside by another instance's repair). An adoption
drops the record of a week it adopts; repair never drops a record because its set-aside file is missing,
since the record is the only evidence of the gap. Known and not fixed: a `verify` that runs while a repair is
between saving a record and renaming the file reports that file as unmanifested (invalid) for that
moment; the next `verify` is valid. `verify()` reports the record
as `AuditVerifyResult.set_aside`, and the CLI and `server.py --verify-audit` print a `GAP:` line for each
(from one function, `set_aside_report_lines`), on both the valid and invalid paths, or, when the set-aside
file is not on disk, a line saying so and what to do; `valid` stays a verdict on the chain it walked, as
`anchor_trusted` does after a recovered anchor (ruled 2026-09-13): the chain is intact across the gap, and
the missing week is reported beside it rather than folded into a permanent invalid. A manifest rebuilt from
quarantine re-creates the records from the set-aside names on disk (the cause is then "not recovered").
Older anneal-memory versions ignore the `set_aside` field and keep it on their own saves, but their
`audit-repair` rebuild drops it and their `verify()` does not report it.

A deleted or emptied active audit file is no longer a silent loss (Phill, 2026-10-03). Before, a
fresh open re-seeded from the manifest and so did a rotation that found its active file missing,
so the chain continued past the lost entries and `verify()` stayed valid with no gap (measured on
0.9.23: three entries deleted, store reopened, one entry logged, `valid`). Now the first append into
an active file with no valid entry (absent, empty, or only a torn fragment) saves a new manifest
field, `active_begun` (`period`, `first_hash`, `first_prev_hash`), once per active file, and an open that finds an active file with entries but
no record (one begun by an earlier release) records it from that file's first entry, so an
upgraded store is covered from its first open; the seal that moves the file into `files` clears it, and
so does the adoption of a crashed rotation's orphan whose first entry is the recorded one.
A process whose active file is deleted or emptied while it is open refuses its next append there
instead of chaining past it, and keeps the record.
When it names a week that is not sealed and the active file holds no valid entry, writes REFUSE
naming the week, `verify()` is invalid naming `audit-repair`, and `audit-repair` records the week
in `set_aside` with `set_aside_as` empty (there is no file to move) and clears the field; writes
then resume and `verify()` is valid with a `GAP:` line saying the active file went missing with
its entries. A repair that sets aside a crashed rotation's unreadable orphan for the recorded week
clears the field instead of recording a second gap (that orphan is the active file, renamed); an
unrelated corrupt week does not clear it. A READABLE orphan whose first entry is the recorded file's first
entry, when it is the only unmanifested week with a readable entry and its first entry chains from
the manifest's `active_last_hash`, is left for adoption, which takes it with its entries, and
repair records nothing; in any other case repair records the gap, so writes resume and `verify()`
still reports a week adoption did not take. That rule is the shape one writer leaves (a rotation
that crashed before its manifest save); it does not follow adoption's own choices, so after outside
damage it can be wrong in two directions. It can record a gap for entries adoption then takes: a
chain of more than one orphan week, or a manifest rebuilt from quarantine with no sealed files. And
when a week's `.jsonl` and `.jsonl.gz` copies differ (one altered after the crash), it can match the
copy adoption does not take, leaving writes refused with repair reporting nothing to do; the way out
is to remove the altered copy by hand. A store now has a
manifest from its first audit entry, not from its first rotation. Not covered: entries removed
from the END of an active file that still holds a valid entry; a week whose record was not saved
(a failed save warns; with the audit lock unavailable the save is skipped, under that lock's own
warning), which is then unprotected; a crash during a rotation that also deleted the active file
reads as one gap, not two; and a manifest rebuilt from quarantine has no `active_begun`, nor any
set-aside record without a file on disk; a system clock moving back across ISO weeks, so a week
label repeats; another process replacing or removing the active file between this process's check
and its append (the trail is single-writer; `verify()` reports the resulting chain break); and a
loss caused by an older release, which only warns (the record of the lost
file is kept, not overwritten). Older releases ignore the field and re-save the manifest
they loaded, so it survives their saves (read in 0.9.23's code, not run); their seal does not
clear it, and the sealed week's `files` record then accounts for it by period.

Known and not fixed: a crash during a manifest save can leave a uniquely named
`.anneal-manifest-<hex>.tmp` beside the manifest (a fixed-length name, so a long stem cannot push it
past the filesystem's name limit); nothing removes it. It is not a sealed-file
name, so `verify()` and adoption ignore it, and it is safe to delete.

Each manifest save writes its own randomly named temp file and replaces the manifest from it, so where the
lock degrades to none two writers no longer overwrite one shared `.json.tmp` (measured before: failed saves
and torn manifest reads that a reader would quarantine).

Where advisory locks do not exist it degrades to no lock, which is the previous behaviour: silently on
Windows (no `fcntl`), and with a warning on stderr (and to the `anneal-memory` logger), once per lock
path, saying the lock is not held, on a filesystem whose `flock` reports
`EOPNOTSUPP`, or `ENOLCK` after three short retries. `ENOLCK` is ambiguous: Linux NFS without lock support
returns it for good, and a kernel out of lock records returns it briefly. Failing closed on it would leave
such NFS stores unable to rotate or repair; degrading means a repair racing a writer during real
lock-record exhaustion can still hit this race. Any other failure to take it is a refusal: the writer does not quarantine, rotate,
adopt or prune, and `audit-repair` writes nothing.

This replaces 0.9.10's caveat that `audit-repair` must not run while another process writes the trail,
for manifest changes made by this version. Still not covered: an older anneal-memory writer takes no
lock, so mixed-version writers stay unsupported; two writers appending to one trail still break its
hash chain (the single-writer requirement in `AuditTrail`'s docstring is unchanged).

## [0.9.23] — 2026-10-02

### Added — supersession: an update can say which episode it replaces

- `Store.record(..., supersedes=[old_id])` and `Store.supersede(old_id=..., new_id=...)`
  (keyword-only) record that a newer episode replaces an older one. Each link is
  validated like a citation: the old episode exists, is not newer, the link closes no
  cycle of any length, and the two texts share at least 25% of the shorter text's
  meaningful words (`SUPERSEDE_MIN_OVERLAP_RATIO`). The floor is derived, not chosen:
  `scripts/supersede_floor.py` on copies of a ~12,500-episode store, 2026-10-02 —
  probe update pairs 48/48 pass at a minimum ratio of exactly 0.25, so the floor is
  tight, and `test_the_floor_is_tight_against_the_probe_minimum` fails if a tokenizer
  change moves that boundary. The sampled pass counts are a band, not a constant:
  random pairs 6-18/500 and same-topic pairs 113-170/500 across seeds and store
  growth (until this release the script's same-topic sample also followed the
  process's hash seed; it is now deterministic per store and seed, with the seed as
  an optional second argument). Of 40 passing same-topic pairs read by hand, 5 were
  real updates, 6 near-duplicates and 29 different facts on the same subject. A
  two-shared-words rule passed 422/500 random pairs and refused 13/48 probe updates
  once their shared boilerplate was removed. No lexical floor separates "replaces"
  from "same subject"; the link is the writer's call, and `unsupersede` undoes it.
  `Store.unsupersede(old_id=..., new_id=...)` removes a wrong link (CLI `supersede` /
  `unsupersede --old ID --new ID`). On refusal (`SupersessionError`, a
  `ValueError`) nothing is written, not even the episode. The audit chain gets a
  `supersede` event per link.
- A wrap can propose a link with `[supersedes: OLD by NEW]` anywhere in the continuity
  text. `NEW` must be an episode of that wrap. A rejected link does not fail the save;
  the result reports `supersessions_recorded` and `supersessions_rejected` (with
  reasons, including any marker-shaped text the strict form did not parse), and a link
  already on record is skipped, so a carried-forward marker is harmless. The wrap
  package marks episodes in the window that a later episode replaced, and at save a
  superseded episode (already, or by a valid link in the same text) does not count as
  citation evidence; a wrap whose citations name only superseded episodes says so.
- Invalidate, never delete: both episodes stay. `Store.recall` leaves a superseded
  episode out by default while its replacement exists, counting only replacements at
  or before `until` when one is given (a cutoff before the update shows the old fact).
  Deleting or pruning an episode rewires links past it (A -> B -> C, delete B:
  A -> C) and drops every row naming it, so a chain keeps hiding what it hid and a
  later episode re-recorded under the same id is not hidden. Deleting the live end of a chain
  (C in A -> B -> C) rolls back to the previous version: B shows again. A read-write open
  repairs links an older anneal-memory left pointing at a deleted episode; a read-only
  open does not, and shows the older fact until then. A save refuses (wrap left open)
  if an episode it cites is superseded by another writer while it runs. That default
  reaches CLI `search` and `episodes`, MCP `recall`, and `retrieve_relevant` (episode
  tier and the associative pass's seeds). `include_superseded=True` (CLI
  `--include-superseded`, MCP `recall.include_superseded`) returns them with
  `Episode.superseded_by` set to the current replacement (the live end of the chain). Export, `graph`,
  `stats` and `prune --dry-run` count everything; JSON export carries every stored link
  under `supersessions`, but import restores episodes only, so re-imported superseded
  episodes come back unhidden. CLI `record --supersedes ID`; MCP `record.supersedes`.
- One write lock for the save's database phase: `Store._batch()` opens with
  `BEGIN IMMEDIATE`, so every read inside it, including the check that no cited
  episode was superseded by another writer, runs under the lock. Before, the lock came
  with the first write, and the check was locked only because the association decay
  happens to write first (reproduced with a decay that writes nothing). A peer writer
  now waits for the whole phase. A BUSY at that point leaves the store usable.
  `wrap_cancelled` inside a batch now always fails loud.
- The open-time repair of links an older version left dangling finds the ids it
  removes again under its own write lock, so a writer that restores an episode in
  between keeps its links. It steps aside on lock contention (repair at the next open)
  and raises on any other database error: a read-write open that needs the repair now
  fails on a corrupt or full disk instead of opening with a warning. Read-only opens
  never repair and are unaffected.
- Storage is a new `supersessions` table, created like `pattern_history`; no schema
  version change. A read-only open of a store that predates the table skips the filter
  instead of failing.
- `scripts/stale_probe.py --supersede explicit|wrap` measures recall with the link
  recorded. On this build, both modes serve the stale fact 0 of 16 times on every update
  shape and both recall surfaces; without a link, recall serves it as before.

### Added — Worth counts exposures nobody labelled, in their own column

- `OutcomeLog.record(..., exposed=[ExposedRef(kind, ref), ...])` (CLI `outcome
  --exposed KIND:REF`, repeatable) lists what an exposure surfaced, labelled or not,
  from the harness's receipt. `WorthRow` gains `unlabelled_success`,
  `unlabelled_failure` and `unlabelled_unknown`: an exposed item with no label in that
  exposure counts there, never in `success` / `failure`, and an unlabelled crystal
  credits nothing to the episodes it cites. `exposed` never makes a record valid on its
  own (it rides with labels or an outcome), and it is written only when non-empty, so
  the log stays version 1: anneal-memory 0.9.22 reads a record carrying it with no
  skipped line and the same counts [run 2026-10-02]. The `worth` CLI shows them as
  `unl+s` / `unl+f`. `--exposed` records any `KIND:REF`, including a name that contains `=`;
  a ref ending in a label (`crystal:x=followed`, which may be `--item` syntax pasted
  by mistake) is recorded as written with a warning on stderr. Prompted by flow, which labels an item only when it is cited
  verbatim, so most of its real outcomes carried no label and were invisible.

Known and not fixed in `--exposed`'s warning (L3 LOWs, routed to the next release): the
detector matches a label case- and whitespace-insensitively, so for `crystal:z=Followed `
or an empty name (`crystal:=followed`) the suggested `--item` form is not itself valid;
the warning prints before the record is written, so a later failure leaves a warning
that says "is recorded" for a record that was not; and the suggested command quotes the
raw argument without shell quoting.

⚠ Behaviour change: `recall` now hides superseded episodes unless asked. Known and
not fixed: a marker left in the continuity text for a rejected or undone link is
re-reported on every later wrap; timestamps are ordered as strings (the order
`recall` sorts by), so mixed fractional and whole-second stamps can misorder. ⚠ The grounding
rule is a lexical floor: two episodes that share boilerplate clear it, so a wrong link
hides a valid episode from default recall. The writer's link is the decision.

## [0.9.22] — 2026-10-02

**Behaviour change:** a tokenless `wrap_cancelled()` / `wrap-cancel` / MCP `wrap_cancel` of a wrap another session prepared under the consolidate gate now refuses (`WrapCancelGatedError`); pass `force=True` (`--force`) to override. Details under Changed.

### Added — outcome write-back, surfaced counts, and report-only Worth counters

- **`anneal_memory.worth`** (new module): `OutcomeLog` appends outcome records per exposure (the harness's id for a recall event) to `<stem>.outcomes.jsonl`, labelling each surfaced crystal or episode `followed`, `ignored` or `not_applicable`, with an optional `success` / `failure` outcome. Records for one exposure id merge when read (a later label for an item replaces its earlier one; a later outcome replaces the earlier outcome), so labels and the outcome can be written at different times. `fold_surfaced()` folds harness retrieval receipts (`exposed[].pattern`) into recall-surfaced `surfaced_count` / `last_surfaced_on` on each live crystal, intended once per wrap: de-duplicated by `event_id`, refusing (mark unmoved) when no receipt path exists, and never touching `last_activated_on` (exposure is not activation); the counts survive a retire-and-revive. `compute_worth()` reports two counters per crystal and per episode, retrieved-with-success and retrieved-with-failure, with the full label × outcome table, and credits each crystal's exposure to the episodes it cites, once per episode per exposure. **Report only:** nothing ranks, decays, re-heats or retires from it.
- CLI: `anneal-memory outcome --exposure-id ID [--item crystal:NAME=followed ...] [--outcome success|failure]`, `anneal-memory worth [--episodes]`, `anneal-memory crystal fold-surfaced --receipts LIVE [BACKUP]`.
- `scripts/stale_probe.py`: a mechanically graded knowledge-update probe (planted fact-update pairs in a temp store, plus a never-updated control; does recall return the current fact).

### Changed

- **A tokenless `wrap_cancelled()` no longer ends a wrap prepared under the consolidate gate by another session** (spore-699). It needs that wrap's `expect_token`, the preparing `session_id`, or `force=True`; otherwise `WrapCancelGatedError` is raised and nothing changes. CLI `wrap-cancel` gains `--session-id` and `--force`, MCP `wrap_cancel` gains `session_id` and `force` (tool description and schema changed; `tool-integrity.json` regenerated). It is an anti-reflex bound, not an anti-adversary one: `session_id` is caller-asserted and the token is printed by `wrap-status`. The refusal text names no bypass. `wrap-status` prints its `complete` / `abandon` commands with `--db` and the wrap's token (so a copy-paste acts only on the wrap shown), prints no `abandon` line for a gated wrap, and prints neither for a token the CLI cannot accept.  Ungated wraps, token-proven cancels and partial (corrupt) lifecycle recovery are unchanged. **Behaviour change** for a caller that cancelled another session's gated wrap without a token: pass `force=True`.
- **Fixed: `prepare_wrap`'s empty-window recovery could destroy a wrap another session started mid-call.** Having observed partial (corrupt) wrap state, it cleared it with an unconditional cancel; a peer that cleared the partial state and started a fresh wrap in between (gated or not) lost it. The cancel is now a compare-and-swap, `Store.wrap_cancelled(expect_partial=True)`: it clears only state that is still partial under the write lock, and otherwise raises `WrapOwnershipError` and `prepare_wrap` downgrades.
- `prepare_wrap`'s `rewarm_candidates` no longer lists a crystallized pattern that is already in the working set's `## Patterns`.
- The retrieval docs credit the evidence edge, not the Hebbian hop, for associative crystal recall, and state the 2026-09-29 production measurement (0 of 788 crystal exposures came through the hop).

## [0.9.21] — 2026-10-02

### Fixed — a `[derive: …]` State line could be read as `[judged: …]` and skip execution

- The annotation grammar took the rightmost opener on a line, so a derive command that held the
  text `[judged:` (`- unmerged [derive: grep -Fqc '[judged:' README.md => 1]`) parsed as a judged
  line. The validator accepted it and save never ran the derive, while the line looked checked.
  Reproduced first (`tests/test_rederive_ambiguous_opener.py`). The grammar is bounded at the
  parser: a State line with more than one `[derive:` / `[derive@LABEL:` / `[judged:` opener raises
  `DeriveRefused` from `parse_annotation`, so the save refuses it (`line N: refused: 2 annotation
  openers …`) and a re-derive reports it `refused`, never `judged`. This also closes the mirror
  case (a judged body holding `[derive:` ran as a derive) and an opener inside the claim.
  A malformed look-alike (`[derive :`, `[Derive:`, a label with a space, full-width forms) counts as
  an opener too, since one beside a real opener was swallowed into its body. A pattern that needs a
  bracket uses `grep` WITHOUT `-F` and writes it as `[[]` (`grep -c '[[]judged:' README.md`).
- Same release, same gate: the text is split on newline only, so a lone CR, VT, FF, NEL, U+2028 or
  U+2029 (or FS/GS/RS) inside a State line, or in any line of the text before a forged
  `## State` heading, let an unannotated claim ride on the next line's annotation
  (`- unverified claim\r- real [judged: me, now, x]` saved as one judged line, while a model or a
  terminal shows two). Such text is now refused at save and reported `refused` on load, so every
  reader sees the same lines. A CRLF file is unaffected.
  **Behaviour change:** a line that held two openers used to parse as its rightmost one; it is
  now refused. Checked read-only on the maintainer's live stores before release: none held one.

## [0.9.20] — 2026-10-02

### Fixed — the README quickstarts ran as written and showed nothing

- The Python quickstart (README and `docs/library-quickstart.md`) recalled `keyword="database"`
  from episodes none of which contained the word, so a new user's first recall printed nothing.
  The demo decision now names the database.
- The CLI quickstart's `anneal-memory init --project-name MyAgent` failed (`--project-name` is a
  global flag and goes before the subcommand), so every following step failed on a new machine.
  It now reads `anneal-memory --project-name MyAgent init` and says the name is per command.
- The CLI quickstart ran against `~/.anneal-memory/memory.db`, which on a machine with a real store
  is that store. It now sets `ANNEAL_MEMORY_DB=./demo.db` first.

### Fixed — a label rebound during a wrap could certify a claim in the wrong repository

- `prepare_wrap` reads the re-derive root map once, shows the composer flags from it, and freezes
  it into the wrap (`Store.wrap_derive_roots()`). The save compares the map it reads with the frozen
  one and runs its checks against that same map: a root that a saved derive line runs in and that
  differs from the frozen one for its label refuses the save, with the label and both roots named.
  Roots no line uses are not compared. The frozen map carries the wrap's token, so a map left behind
  by an older binary is never read as another wrap's. Before, a label rebound
  between prepare and save (an operator act during the compose) was resolved afresh at save, so a
  line written about one repository was checked, and passed, in another. Reproduced first
  (`tests/test_rederive_label_cas.py`). The frozen map carries each root's directory identity
  (device and inode of the root and its `.git`, plus creation time where the platform reports it),
  taken before prepare's flags run and again after the save's commands run, so a directory replaced
  at the same path refuses too (not on a Linux filesystem that reuses the inode; see
  `docs/rederive.md`). A root revoked meanwhile is not refused by the compare: a revoked label already reads UNBOUND
  and refuses; with every root revoked the save checks nothing and now warns that it did not. The
  refusal says how to recover: cancel the wrap by its token, then prepare again.
- Behaviour change: a wrap that froze no map (prepared by an earlier version, or opened with
  `Store.wrap_started` without `derive_roots`) refuses its save when any root is bound and a derive
  line would run. Recover by cancelling that wrap by its token and running `prepare_wrap` again;
  direct `wrap_started` callers on an opted-in store pass `derive_roots=root_identities(trusted_roots(path))`.

### Fixed — two comments claimed an exact header strip

- The `drop_header` docstring and the comment above `_HEADER_LINE` said the re-derive header is
  removed only when the line is exactly what `rederive_text` writes. Since the ReDoS fix the match
  is on the header's shape (fixed opening, a State-line count, fixed closing sentence), and
  `docs/rederive.md` already said so. Both now say the same. Comment-only: no behaviour change.

## [0.9.19] — 2026-10-01

### Added — one store, several repositories (multi-root re-derive)

- A State line can name the repository it is checked in: `[derive@LABEL: …]` runs in the root
  bound to `LABEL` for that store (`derive allow --root DIR --label LABEL`). `[derive: …]` keeps
  running in the store's default root, so a store with one root is unchanged. A label is a name
  from the trust file, never a path; a malformed one is refused, and one with no bound root is
  flagged `⚠ UNBOUND`, which refuses an opted-in save. `@REF` pins once per root, and the load
  header names each root and its commit.
- One visibility class per store: every root of a store with labelled roots declares
  `--visibility public|private`, the same on all of them, and `allow` refuses a mismatch, a
  nested root, or a label before a default root. The same rules are applied again when the trust
  file is read, so a hand edit cannot widen a store's reach. `derive revoke --label` drops one
  root; `derive status` lists them. Library: `trusted_roots()`, `allow_store(…, label=,
  visibility=)`, `revoke_store(…, label=)`; `rederive_text` accepts the mapping
  `trusted_roots()` returns.
- ⚠ An earlier version reads a labelled line as unannotated and refuses to save it (it never runs
  one), and it still reads the default root correctly from a trust file this version wrote. Write
  labelled lines only once every process that wraps a store runs this version.

### Fixed

- A value claim compared partial output on exit 1: `wc` exits 1 when it cannot read a file,
  after printing counts for the others, and `git ls-files --error-unmatch` after listing the
  names that are tracked, so a false claim could match. Only `grep`'s exit 1 (no match) is
  compared now; for any other program it is an error.
- The repository-shape check's walk of `.git` was not bounded by the load budget. It now stops
  with an error when the budget is spent, checking while each directory is read.
- `strip_flag` (0.9.18) was quadratic on a State line holding many flag-shaped fragments, and
  it runs on every save; it is linear now.

## [0.9.18] — 2026-10-01

### Fixed — re-derive edge cases (Diogenes 2026-10-01 and its review)

- The repository-shape check let git read a config file outside the root: an include written
  on one line with another section header (`[core][include]`), or placed in
  `.git/config.worktree`, got past its line-start regex. git's own parser
  (`git config --file .git/config --name-only --list`) now decides, refusing `include.path`
  and `includeIf.<condition>.path`; any `.git/config.worktree`, or a `.git/config` that is not
  a regular file or cannot be read, is refused too. This needs git 2.25 or newer.
- A State line whose claim held a flag-shaped run (`gate  ⚠ BLOCKED (see Open) [derive: …]`)
  lost its annotation once loaded with a flag, and the save then refused it. Flags are now
  stripped only where they follow the annotation's closing `]`, and an appended flag's detail
  has its whitespace collapsed, so command text it echoes cannot imitate that boundary.
- `derive allow` refuses a root whose `.git` exists but which git lines cannot run in (a linked
  worktree, a gitfile, an include). Before, the opt-in succeeded and every later save of the
  store was refused. A root with no `.git` can still be allowed.
- The shape check's git call is bounded by the load budget. It is skipped only when every
  State line is judged, unannotated or a plain `test`, and no ref has to be resolved.

### Changed

- Docstrings and `docs/architecture.md` no longer say a crystal re-heats by being recalled or
  leaned on. Only `crystallize()` and `touch()` set `last_activated_on`.

## [0.9.17] — 2026-09-30

### Fixed — an episode recorded while a wrap was open could be lost to every later wrap

- After the first wrap, `record()` stamps an episode with the open session's id. An episode
  recorded between `prepare_wrap` and the save (which capture is free to do) was not in the
  frozen snapshot, yet the save closed its session, so it fell outside every later compression
  window. Measured 2026-09-30 on main at 0.9.17.dev0: a recorder against a prepare/save loop lost 2,517 of
  3,459 episodes. `wrap_completed` now moves every episode stamped with the closing session but
  absent from the snapshot to the next session, in the same transaction.
- `record()` reads its session id and inserts under one `BEGIN IMMEDIATE`, so a wrap that commits
  between the two can no longer close the session the episode is about to be stamped with
  (without this, the same run still lost about one episode per wrap). Inside `_batch()` it now
  opens the batch's transaction the same way instead of reading unlocked.
- A `prepare_wrap` that read its window before another wrap completed could still open a wrap on
  it, and its save replaced the newer continuity: episodes only that wrap had compressed were
  lost, and others were compressed twice (a two-recorder, two-wrapper run compressed 220 twice).
  The new prepare-time re-derive below can take seconds, which widened the window. `prepare_wrap`
  now reads `Store.last_wrap_id()` before its window and passes it to `wrap_started`
  (`expect_last_wrap_id=`), which refuses with the new `WrapWindowMovedError` if a wrap completed
  since; `prepare_wrap` turns that into a `downgraded-wrap-replaced` result whose `episode_count`
  is what is still pending: retry.
- `Store._MAX_SQL_VARS_IN_CLAUSE` is 996 (was 998): the carry-over UPDATE binds three parameters
  beside the snapshot ids, so a snapshot at the old guard overflowed SQLite's 999-variable build
  limit inside the save.
- Not covered: an episode already stranded by an earlier version stays outside every window (no
  recovery pass), and a process still running an earlier version on the same store can strand new
  ones. Restart every anneal process on a store onto this version.

### Fixed — re-derive

- `anneal-memory derive status` without `--json` raised `UnboundLocalError`.
- `continuity --rederive` exited 0 when it checked nothing. It now exits 3 when no State check ran
  and answered (not opted in, no derived-state section, only `[judged:]` lines, every command
  refused or failed before running, or the load budget spent), and says so on stderr.
- `RederiveReport.clean` is now false when no check ran (it was true for a State of only
  `[judged:]` lines). `LineResult.ran` records whether a line's check actually ran and answered.

### Added — re-derive

- `validated_save_continuity(require_rederive=True)` / `save-continuity --require-rederive`:
  refuse the save unless the store is opted in and at least one State command ran at that save.
  Not on the MCP `save_continuity` tool.
- `prepare_wrap` re-derives the current continuity for the composer: State lines carry their flags
  in the package (never the header line, which a composer could move out of the save's reach),
  the package gains an optional `unconfirmed_state` list, and the instructions say the flags are
  stripped at save and what to do with a flagged line, or that the store is not opted in. On an opted-in store this runs the State commands at prepare (MCP included), under the
  same containment as a load.
- `RederiveReport.ran`: how many State checks ran and answered. `rederive.drop_header()`.
  `Store.count_episodes_since_wrap()` and `Store.last_wrap_id()`.

## [0.9.16] — 2026-09-30

### Fixed — the wrap prompt no longer calls a just-crystallized pattern "re-warmed"

- `prepare_wrap`'s Crystallization Routing text said the listed crystals were "HOT again (their
  domain re-warmed)". Nothing calls `touch()`, so every crystal listed there is one a previous
  wrap just routed out (crystallized inside the activation window); the old wording invited the
  next composers to pull it straight back in. The text and `crystallize()`'s docstring now say
  what the signal is ("activated recently: crystallized or touched within the activation window").
  The retrieval docs no longer call the Hebbian crystal hop "live" (0 of 788 crystal exposures
  came through it).

### Added — project memory whose State proves itself when read

- **A `project` section schema** (`init --schema project`, `set-schema project`, `PROJECT_SCHEMA`):
  Plan / State / Decisions / Open / Lessons / History. Lessons graduate by citation, like Patterns.
- **A `derived-state` section role.** Every non-blank line ends with `[derive: COMMAND => EXPECTED]`,
  `[derive: COMMAND]` or `[judged: WHO, WHEN, AGAINST WHAT]`. `validated_save_continuity` refuses a
  State line with no annotation or with a command outside the allowlist; on a store opted in to
  re-derive it also refuses a command that errors. Every non-blank State line needs an annotation,
  a `###` subheading included. Stale lines do not refuse: they come back in the
  result's new optional `stale_state` list (and the MCP reply), with a warning after commit.
- **Re-derive at load:** `anneal-memory continuity --rederive [--ref REF]` and
  `rederive_continuity(store)` run each State command and flag the line inline (`✓`, `⚠ STALE`,
  `⚠ DERIVE ERROR`, `⛔ REFUSED`).
- **`anneal-memory derive allow --root DIR | revoke | status`**, the per-user opt-in. Nothing
  executes on a store that is not allowed.

⚠ This executes commands stored in a memory file. The containment (opt-in outside the store, no
shell, an argument-level allowlist of read-only `git` / `grep` / `wc` / `test` forms, paths
confined to the root, `grep` / `wc` on git-tracked files only and never printing content, git
unable to look above the root or out of a plain repository, git limited to forms that print no
file or commit content, no format strings, no symlinks on a path, a locked trust file
checked on one descriptor, a scratch environment, time and output bounds; POSIX only) is designed in
`docs/rederive.md`.

⚠ Downgrade: an older anneal-memory does not know the `derived-state` role. Measured with 0.9.15
on a `project` store [run 2026-09-30]: display reads fall back to the default four-section schema,
and `prepare_wrap` refuses with "Persisted section_schema is present but unreadable (corrupt)".

## [0.9.15] — 2026-09-25

### Fixed — the consolidate gate had holes (found by review of 0.9.14)

- **An unauthorized session could cancel the holder's in-flight wrap.** `prepare_wrap` ran its
  empty-window path, whose `wrap_cancelled()` clears the open wrap, before it consulted the gate. An
  open wrap whose window is later emptied (a prune or `delete`) could be cancelled by a session with
  no baton, or with no `session_id` on a require-baton store. The gate now runs first; a downgraded
  caller leaves the store untouched, so a non-holder that used to get `empty` plus a stale-flag clear
  now gets `downgraded`. A caller that names no `session_id` on a store without the policy is likewise
  refused the empty-path cancel of a wrap that was prepared under the gate. The holder's own recovery
  of an emptied wrap is unchanged. The call now observes the wrap in progress before it reads the episode window and cancels only
  that wrap, by compare-and-swap on its token (`wrap_cancelled(expect_token=)`), so a wrap another
  session starts afterwards is left alone (`downgraded-wrap-replaced`, retry: nothing was cancelled),
  and an idle store is no longer written to at all. A lifecycle key left behind with no wrap in
  progress is inert.
- **A wrap prepared under the gate is committed only by the session that prepared it.** The token
  identifies a wrap, not who may commit it, so a save that omitted `session_id` skipped the baton
  re-check entirely. The wrap now records its preparer (new `Store.wrap_gated_session()`;
  `Store.wrap_started(gated_session_id=)`), and `validated_save_continuity` refuses a save whose
  `session_id` is not exactly that session. **This is a strict match:** a new baton holder cannot
  commit the previous holder's compression either; it abandons the wrap (`wrap-cancel` / `wrap_cancel`)
  and prepares its own. ⚠ **Behaviour change for callers that pass `session_id`:** a flow that prepared
  as one session and saved as another after a baton take (which 0.9.14 accepted) is now refused; cancel
  and re-prepare from the session that will save. `anneal-memory wrap-status` now shows the preparing
  session. A wrap prepared with no `session_id` (the CLI, MCP, and any caller not opting
  in) saves as before, and a wrap already in flight across the upgrade reads as ungated. A gated wrap's save must also
  pass its `wrap_token` (`SaveAuthorityError` otherwise): a delayed save from the right session would
  otherwise commit stale text against a later prepare's wrap.
- **The gate was checked before the package build but not after it.** `prepare_wrap` now re-checks
  just before `wrap_started`, so a baton taken during the build no longer starts a wrap.
- **The wrap-cancel audit event now records the gated session** it abandoned. `sever_pattern_concept`
  now audits a compost of a name with no edges (it still creates a generation boundary, which is a
  durable change). `set_consolidate_requires_baton` now takes the store's write lock before reading
  the previous value, so two concurrent changes cannot audit a real change as a no-op.

### Added — `SaveAuthorityError`, and the downgrade reason codes

- **`anneal_memory.SaveAuthorityError`** (a `ValueError` subclass, exported at the top level and from
  `anneal_memory.store`). Every save-authority refusal in `validated_save_continuity` now raises it:
  baton not held (including no baton claimed, held by another session, unreadable baton file), a
  baton-protected store saved without the holder's `session_id` and the prepare `wrap_token`, a
  sole-live session no longer authorized under `allow_sole_live`, a session-less save of a gated wrap,
  and a strict-match mismatch. Callers that catch `ValueError` are unchanged. Test with `isinstance`,
  not the message text. A refusal writes nothing and leaves the wrap in progress.
- `prepare_wrap` `downgraded` results carry their reason in the message as `(downgraded-...)`:
  `downgraded-baton-required`, `downgraded-no-baton`, `downgraded-not-baton-holder`,
  `downgraded-stale-baton-holder`, `downgraded-registry-error` (all unchanged), plus two new ones:
  `downgraded-gated-wrap-open` and `downgraded-wrap-replaced` (transient: retry).
- `wrap_cancelled()` (and the CLI `wrap-cancel`, MCP `wrap_cancel`) remains an ungated operator
  override: it may cancel a wrap another session prepared under the gate.

**Residual, bounded and stated exactly.** The baton is a sidecar file outside the store's SQLite
transaction, so two windows of milliseconds remain: a baton take that lands between `prepare_wrap`'s
final authorization check and `wrap_started`, and one that lands between the save's final in-transaction
check and its commit. Neither is seen. The consequence is bounded: the first leaves a wrap in progress
that the new holder must `wrap-cancel`; the second commits a wrap the previous holder was revoked from
in that instant, and the take applies to the next wrap. Three smaller windows are likewise left, each needing a concurrent operator action on the same store
within milliseconds: the require-baton policy being switched on between a sessionless `prepare_wrap`'s
final check and `wrap_started`; the unconditional clear of a store whose lifecycle metadata was already
corrupt racing a peer that repairs it first; and two simultaneous policy changes auditing in the reverse
of their commit order (the stored value is right). Closing them means holding the baton lock
across the commit, which was tried in 0.9.13 and withdrawn (a failed unlock after the commit discarded
committed files, and an audit callback that touches the baton would deadlock), or moving the baton into
the store.

## [0.9.14] — 2026-09-25

### Fixed — a sole-live wrap could be prepared but not saved

`prepare_wrap(session_id=X, allow_sole_live=True)` authorizes a sole live session with no baton (the
0.9.13 migration path), but `validated_save_continuity(session_id=X)` required the baton
unconditionally, so the save was refused, the wrap was left in progress, and the refusal blamed a
baton that had never been held. `validated_save_continuity` now takes the same `allow_sole_live`
keyword (default `False`; ignored on a require-baton policy store, as in `prepare_wrap`) and re-runs
the same authorization decision at save time (the session must be the sole live one with no other baton claimed), so a second session going live between prepare and save
still refuses the save. Pass the value you gave `prepare_wrap`. The refusal now names its actual cause
(no baton claimed, another session holds it, an unreadable baton file, or a baton-protected store). Library-only, as `session_id`
already is. Found by review.

### Documented — `StoreStatus.prune_behind` (added in 0.9.12, missing from its notes)

The public `StoreStatus.prune_behind` field shipped in 0.9.12 without a changelog line. It is `True`
after a post-commit prune failure and clears on the next `prune()` that completes and covers the
configured `retention_days`; a wider `older_than_days` override completes without clearing it. The MCP
`status` tool says "retention may be behind" only while it is set. Two comments that said any
completed `prune()` clears it are corrected. Also corrected: two comments that gave a fixed count of
`PrepareWrapResult.status` values (the type lists three, including `"downgraded"`).

## [0.9.13] — 2026-09-24

### Changed (BREAKING for callers that pass `session_id`) — every consolidate needs the baton

⚖ Ruled by the operator on 2026-09-24 (flow spore-1105 (b), spore-1169). `consolidate_authorized` and
`prepare_wrap(session_id=...)` no longer authorize a session just because no other registered session
is live. Without the baton they now downgrade with the new reason `downgraded-no-baton`. The reason:
"no other session is live" is judged from a registry snapshot that a resumed session or a TTL crossing
can race, and the gate exists so that growing automation cannot recompose the felt layer unbidden. The
old rule survives as an explicit keyword, `allow_sole_live=True`, on both functions. Callers that pass
no `session_id` are unaffected on a store without the new policy (below). By default the holder is
authorized from the baton alone: the session registry is read only to describe the result, so a corrupt
peer file no longer blocks the holder. The downgrade message no longer tells the caller to claim the
baton itself: the operator assigns it.

**Migration:** a single-session caller that relied on the sole-live grant calls
`sessions.claim_baton(store.continuity_path, session_id)` once, or passes `allow_sole_live=True`.

### Changed (BREAKING) — taking the baton from another session needs `take=True`

`claim_baton(continuity_path, session_id, *, take=False)` no longer does last-claim-wins. If another
session holds the baton, or the baton file is unreadable, it raises the new `BatonHeldError`
(an `AnnealMemoryError`, exported at the top level, carrying `holder` and `unreadable`) unless
`take=True`. A claim by the current holder is a no-op success: nothing is written, and the original
`claimed_at` comes back with `previous_holder` equal to the caller. Claims and releases are now
serialized by an exclusive `flock` on `<continuity>.baton.lock`, so a release can no longer delete a baton
that a concurrent take just wrote (which left it unheld and claimable by anyone) and two takes can no
longer both report success. Where `flock` is unavailable (Windows, some network filesystems) an unheld
baton is created exclusively instead, so of two racing claimers exactly one wins. `BatonHeldError` and
the new `CorruptSidecarError` pickle cleanly.

⚠ `claim_baton` cannot tell an operator's designation from an agent calling it: whoever claims an
unheld baton gets it. Keeping it out of automation's hands is the operator's side of the protocol.

**Migration:** a caller that has already decided to take the baton, as flow's `baton claim --take`
does, passes `take=True`. Without that change the take path raises.

### Added — an opt-in store-level policy: every consolidate on this store needs the baton

The session gate only engages for a caller that passes `session_id`. A consumer that calls
`prepare_wrap(store)` directly, or anneal's own CLI and MCP wrap, never meets it. A store can now
carry a policy that closes that path: `Store.set_consolidate_requires_baton(True)` (persisted in the
store's metadata table, audited as `consolidate_policy_set`) and `Store.consolidate_requires_baton()`.
On such a store `prepare_wrap` downgrades a caller that passes no `session_id` (reason
`downgraded-baton-required`), ignores `allow_sole_live`, and `validated_save_continuity` refuses any save
that does not pass BOTH the `session_id` of the current baton holder and the prepare `wrap_token`. The
token alone is not enough: it is not a secret (`wrap-token-current` prints it). So on a protected store
the CLI and MCP wrap, which pass no `session_id`, downgrade at prepare and are refused at save. A stored
value other than `"1"`/`"0"` reads as required. The policy is shown by `status` on the library, CLI
(text and `--json`) and MCP. Nothing changes for a store until someone sets it. It is enforced only by
anneal versions that know it, and the JSON export does not carry it. `prepare-wrap --json` now prints
`status` and `message` for any non-ready result; it used to print a bare `{"wrap_token": null}` for a
downgrade.

### Added — `validated_save_continuity(session_id=...)` re-checks the baton at the save

A caller that names itself is refused (nothing written) unless that session still holds the baton at
save time, so taking the baton mid-wrap revokes the old holder's commit and not only its next prepare.
The authoritative check runs inside the save's DB transaction, after its own write, so a policy change
from another connection either commits first (and is seen) or waits for the save to finish; a failed
check rolls the whole batch back. The baton is a sidecar file outside the transaction, so a take landing
in the milliseconds between that check and the commit is not seen: a documented residual. (A lock held
across the commit was tried and withdrawn in review: it nested a flock around SQLite's lock, deadlocked
through the audit callback, and could lose committed content on a failed unlock.) `take` and
`allow_sole_live` must be real bools: a truthy string such as `"false"` is refused with `TypeError`
instead of being read as consent. On a filesystem with neither `flock` nor hard links, an unheld claim
fails closed (`OSError`, nothing written); `take=True` claims it by deliberate overwrite. (An `O_EXCL`
fallback was tried and withdrawn in review: each version of its cleanup could delete a racer's baton or
leave a wedged one.)
Optional everywhere except a store with the policy above, where it is required. **A consumer that sets
the policy on its store must pass `session_id` to the save first**, or every save it makes is refused.

### Fixed — a wrong-shape baton or session file no longer crashes the gate and wedges recovery

A baton file holding valid JSON of the wrong shape (`[]`, `null`, a string, an object with no usable
`session_id`) or non-UTF-8 bytes made `baton_holder` raise `AttributeError` or `UnicodeDecodeError`.
No caller caught those, so `claim_baton` crashed instead of recovering (wedging the documented recovery
path), `release_baton` and `close_session` crashed, and `prepare_wrap` raised instead of downgrading.
Reproduced against 0.9.12 for `[]`, `null`, a string and `\xff`. Such files now raise the new
`sessions.CorruptSidecarError`, a `json.JSONDecodeError` subclass, so every caller that fails closed on
`(OSError, JSONDecodeError)` covers them: the gate downgrades with `downgraded-registry-error`, release
returns `False` and leaves the file alone, and `claim_baton(..., take=True)` replaces it atomically.
The parse boundary itself is closed too: an integer past Python's digit limit (`ValueError`) and nesting
past the recursion limit (`RecursionError`) raise `CorruptSidecarError`, and oversized numbers in the
payload coerce to `0.0` instead of raising `OverflowError`. `CorruptSidecarError` is also an
`AnnealMemoryError`. A fresh session file of the wrong shape, or one with no usable `session_id`, fails
closed the same way. It used to be skipped, which under-counted a live peer.

## [0.9.12] — 2026-09-24

### Fixed — a crystal decision no longer takes status markers as a pattern's meaning

`parse_crystal_decisions` grounds each row on its pattern line and pulls an explanation from it. When
the line had no prose after its em-dash, the explanation fell back to whatever was left, so a line such
as `name | 5x (date) (carried-forward) [no-contradicts]` produced the markers themselves as the
explanation, and a line with a quoted evidence "why" followed by `[no-contradicts]` produced the marker
instead of the why. The order is now: prose after the em-dash, then the quoted evidence "why", then the
remaining text. Anneal's own markers (`[contradicts: …]`, `[provenance: …]`, `[no-contradicts]`,
`(carried-forward)` and the other immune-state tags, the same vocabulary the recall summary already
strips) are removed only at the start and end of that text, never mid-sentence, and a line that holds
nothing else yields `""`, which `CrystalStore.crystallize` refuses. An em-dash inside an evidence tag
whose quote does not close is no longer taken as the separator; such a line yields `""` rather than
the broken tag's text. Found by flow while landing its crystal-decisions consumer.

### Added — `validated_save_continuity(compost=[...])`

Severs each named pattern (`sever_pattern_concept`: its pattern-graph edges deleted, its generation
bumped) inside the same transaction as the wrap, so a save that fails to commit severs nothing. The
result gains a `composted` key (name to edges severed) only when `compost` is passed; the default path
is unchanged. A composted name is not re-seeded by the same save's co-graduation step, and a name that
also graduated in the saved text raises a `UserWarning` once the save has fully committed (logged
instead if the warning itself raises). Names must be non-empty strings with no surrounding whitespace
(`TypeError` otherwise), checked after the wrap-state preconditions. Library-only; no CLI or MCP surface.

### Fixed — a failing auto-prune no longer reports a committed save as failed

With `retention_days` configured, `validated_save_continuity` runs `prune()` after the wrap has
committed and the continuity file has been renamed into place. A SQLite error inside that prune (disk
full, a locked database) propagated as `StoreDatabaseError`, so the caller was told a save had failed
when it had succeeded, and a retry was refused with "No wrap in progress". The same prune in a direct
`Store.wrap_completed` call had the same defect. Both now catch the failure and return success with a
`UserWarning` (logged instead when the warning itself raises) saying the wrap committed. `pruned_count`
is reported as 0: a SQLite failure inside `prune()` is rolled back, so nothing was pruned in that case,
but the warning does not promise it, because a failed rollback or an overriding `prune()` can leave the
outcome unknown. Retention runs again on the next prune. A persistent failure warns only once under
Python's default `warnings` dedup, so `status()` now also reports `prune_failures` and
`prune_last_failure`, and the MCP `status` tool surfaces them — this Store-instance only, unlike
`audit_write_failures`: it does not survive a restart or converge across two instances on the same
database, so it is not yet in the CLI's `status`, which opens a fresh instance per invocation. Found
by review.

### Fixed — CLI stdin, stdout and stderr are UTF-8 on every platform

The CLI subcommand path used the locale's encoding for its standard streams. Under a non-UTF-8 locale
encoding (a Windows console codepage, or piped, redirected or subprocess consumption on any platform),
the CLI's own status glyphs raised `UnicodeEncodeError`, and non-ASCII content piped to `record -` or
`save-continuity -` could be mis-decoded into corrupted store content. `main()` now reconfigures all
three streams to UTF-8. stderr keeps the `backslashreplace` error handler, so an undecodable name in an
error message still degrades instead of crashing. The server path already did this and is unchanged.

### Added — Windows CI

CI now runs the test suite on `windows-latest` (Python 3.13) next to the Ubuntu matrix, with no
`continue-on-error`, so a Windows failure fails the run. Tests that simulate unreadable files with
POSIX `chmod`, and a few other POSIX-only checks, are
skipped there with a reason at each site. This job also runs the 0.9.11 `O_BINARY` change below on
Windows for the first time, including a verify that reads a sealed `.gz` week. The README now documents
the Windows limits that remain: advisory locking does nothing on Windows, and startup crashes when
`ANNEAL_MEMORY_DB` is unset and the environment has no home directory.

## [0.9.11] — 2026-09-15

### Added — AM-LINKGATE block: a save refuses a wrap whose offered Hebbian pairs recorded nothing

`validated_save_continuity` raises `ValueError` when two or more pattern lines cited real episodes
of the wrap, those lines offered at least one co-citation pair, and 0 associations were formed or
strengthened. Every offered pair is either formed or strengthened by a working write path, so this
refusal means that path recorded nothing; it is a store defect, not a problem with the text. The check
runs inside the save's batch, so a refusal saves nothing and leaves the wrap in progress. A wrap with a
single such line is exempt by ruling, and lines that all cite one lone episode offer no pair; the
existing AM-LINKGATE warnings still cover both. The escape is `allow_unlinked=True` (CLI
`save-continuity --allow-unlinked`; MCP `"allow_unlinked": true`, strict boolean). A save that uses it
emits an `AM-LINKGATE override` warning and returns `linkgate_overridden: true`, which the CLI (text and
`--json`) and the MCP tool result both print. The MCP tool-integrity manifests are regenerated.
(`spore-721`.)

### Added — the citation-spread gauge on every save result

`validated_save_continuity` returns `citation_spread`: the number of distinct episode ids (compared as
8-character prefixes) cited on the wrap's today-dated 2x-and-up graduation lines that belong to this
wrap's episodes; an episode from an earlier session is not counted. It includes citations on lines that
were later demoted, so it measures how widely a wrap cited, not how widely it grounded. The CLI (text and
`--json`) and the MCP tool result print it. It is a report only: nothing refuses or warns on it, and
nothing is stored. Citing an unrelated episode raises it and also forms a false association link, so it
is not a number to raise. Paired with the AM-LINKGATE block above, it makes
the single-episode citation habit visible without refusing the one-pattern wraps where one episode
really is the evidence. (`spore-721`.)

### Fixed — a committed save no longer reports failure under an error warnings-filter

In 0.9.10 and earlier, `validated_save_continuity` emitted its save warnings (the AM-WARN/AM-LINKGATE
association warnings, the carried-forward notice and the malformed-evidence notice) after the save had
committed, renamed its files and cleared the wrap token. Under `python -W error`, `PYTHONWARNINGS=error`,
or an application filter that turns `UserWarning` into an error, that warning raised: the CLI and MCP
reported a failed save although it had succeeded, and a retry was refused with "No wrap in progress".
Reproduced on 0.9.10 with a one-graduation wrap. The warnings are still emitted under every other filter;
when delivering one raises, it is logged instead. Found by review.

### Fixed — audit files are opened with `O_BINARY` where the platform has it

Every audit-file read goes through one open, which did not pass `O_BINARY`. On Windows the descriptor
would then be in text mode, which rewrites CR LF and stops at 0x1A, so sealed `.gz` weeks would read as
corrupt. The flag is now passed (0 on other platforms). This touches only the read path; rotation and
every other write are unchanged. Reasoned from the Python and Microsoft documentation, not run on
Windows at release time: this project had no Windows CI then. Windows CI landed the same day, after the
release (see [0.9.12]).

## [0.9.10] — 2026-09-14

### Fixed — from the review of round 10b: a Windows rotation fsync, a hidden differing copy, a short valid verdict, and a stuck rotation

**`verify()` and `anneal-memory audit` could block indefinitely on a FIFO or device named like a
sealed audit file** beside its manifested `.gz`: they opened it to compare bytes. A non-regular file is
now reported as not covered by the manifest and never opened.

**`anneal-memory audit` could omit a whole sealed week and still report the trail trusted.** It read
the manifest and the active file at different moments; a rotation between the two sealed a week the
manifest it had read did not list, so that week's entries were missing from the output with
`anchor_trusted: true` and no warning. Review found three more writers landing inside the same read: a
rotation that had not yet saved its manifest, a retention cleanup that had unlinked a manifested week,
and a file renamed between the listing and its open. `audit` now keeps a read only when the manifest
and the audit files on disk are unchanged across it and the read itself saw no missing manifested file,
no sealed file the manifest does not cover and no read error. Otherwise it reads again, and after three
attempts the output is marked `anchor_trusted: false` with a warning saying what it saw. ⚠ This is older than
the quarantine work and is in the published 0.9.9: reproduced on tag `v0.9.9`, where `audit --json`
returned 6 of 8 entries after a rotation injected between its manifest read and its active-file read.

**Rotation fsynced its gzip temp through a second, read-only handle.** On Windows `os.fsync` is
`_commit`, which calls `FlushFileBuffers`, and that needs write access, so every weekly rotation there
would have raised. The temp is now fsynced through the handle that wrote it. This is reasoned from the
CPython, UCRT and Win32 documentation; nothing in this project's CI runs Windows.

**A differing or unreadable copy of an orphaned week was set aside.** Recovery adopted the `.jsonl`,
renamed the other copy out of the sealed-file names, and `verify()` returned valid without the entries
only that copy held. Only a readable, byte-identical copy is set aside now; any other stays on its
name, where `verify()` reports it.

**`verify()` could call a trail valid with its first sealed week missing.** The manifest was statted
after the directory listing, so a first rotation landing between the two, followed by an empty active
file, passed as valid with no entries. The manifest is now statted before the listing, and every valid
verdict, including the one for an empty trail, re-checks it. An empty-trail verdict is also refused when
the manifest names files that are missing, which used to report total loss as a valid empty trail, or
when a fresh listing shows an audit file the pass did not see. ⚠ The first of these is in the published 0.9.9 (reproduced on tag
`v0.9.9`): deleting the sealed file the manifest names together with the active file makes its `verify()`
return `valid=True` with no entries.

**One refused rotation stopped rotation for the rest of the process.** After refusing to seal a week
already on disk, every later week boundary retried the same name, so neither rotation nor retention ran
again until a restart. The refusal now moves on to the current week.

### Added — a corrupt audit manifest is quarantined, never replaced, and `anneal-memory audit-repair` rebuilds it

**An invalid manifest used to be replaced by a fresh one**, and the next save wrote it over the
original, so every manifest a validator rejected became lost sealed history. It is now renamed to
`<stem>.audit.manifest.json.corrupt-<UTC stamp>` and never overwritten. While that marker is on disk,
appending continues; rotation, orphan adoption and retention cleanup pause; `verify()` reports
`valid=False` naming the marker; and `anneal-memory audit` warns that sealed history is omitted. A
manifest that cannot be read right now (a permission or I/O error) is neither quarantined nor
overwritten, and an absent manifest in a directory that cannot be listed is refused rather than
replaced, because a marker there cannot be ruled out.

**With an empty active file, a quarantined trail seeds from the newest sealed file's last entry**, and
refuses when there is none, instead of restarting the chain at genesis.

**`AuditTrail.repair_manifest()` and `anneal-memory audit-repair [--json]`** rebuild the manifest from
the sealed files in period order. They refuse, writing nothing and exiting 1, on an unreadable week,
on weeks that do not hash-chain, and on a valid manifest. `sha256_file` is left empty rather than
recomputed, and the markers are renamed `.repaired` only after the rebuilt manifest is saved.
`AuditRepairResult` is exported.

**A recovered chain anchor is reported beside `valid`, never folded into it.** When the first sealed
file does not start at genesis, repair records its starting hash as `chain_anchor` with
`chain_anchor_recovered: true`, and `AuditVerifyResult.anchor_trusted` is `False`. It appears in
`anneal-memory verify --json`, the `verify` summary line, `server.py --verify-audit`'s summary and
`anneal-memory audit --json`.

**Repair and the readers stay loud when the directory misbehaves.** `repair_manifest()` refuses,
writing nothing, when the directory cannot be listed, and keeps the marker when the rebuilt manifest
cannot be saved. It refuses a sealed week that breaks its own chain, lists every copy it did not
choose in `untracked`, and, with no sealed file left, anchors on the active file's first entry as a
recovered anchor. `verify()` reads quarantine markers from its one directory listing and carries
`anchor_trusted` on every result reached after the manifest is read. `anneal-memory audit` decides
from one directory listing which markers and files exist. It reports `anchor_trusted: false`
whenever it sees a quarantine marker, cannot list the directory to rule one out (with a warning,
whether or not a manifest is present), cannot read or parse the manifest, or finds a manifest the
listing showed gone by the time it is read; a readable manifest can lower the flag but never raise
it back. While a marker exists the manifest is not read, so the output matches the warning that
sealed history is omitted, and a directory without search permission prints JSON instead of a
traceback. Repair takes every marker the quarantine saw from the quarantine itself instead of
listing the directory again, releases all of them, and once it has quarantined the manifest its
refusals say so instead of "nothing was written".

**Repair no longer reports success over a quarantine that landed while it ran.** A process that had
read the old invalid manifest could quarantine the one repair had just saved; repair released the
markers it had seen, returned `repaired=True`, and `verify()` rejected the trail as quarantined. Repair
now checks that the rebuilt manifest is unchanged after releasing the markers, and otherwise refuses
and asks to be run again.

⚠ **`audit-repair` must not run while another process writes the trail.** A writer that quarantines
the rebuilt manifest in the instant between repair's last check and its return can still leave
`repaired=True` over a new quarantine. If that happens, `verify()` reports the quarantine and repair
runs again. Closing that window needs a cross-process lock, which is not in this release.

**Known behaviour in 0.9.10: an ABSENT manifest with no quarantine marker still takes the old path**
(a fresh manifest and automatic orphan adoption). Quarantine covers an invalid manifest, not a missing
one.

**Do not mix 0.9.9 and 0.9.10 writers on one store.** 0.9.9 does not know the quarantine marker: a
0.9.9 write on a store 0.9.10 quarantined writes a fresh manifest, adopts the sealed weeks, and 0.9.9's
`verify()` reports the trail valid, while 0.9.10 still reports it quarantined. After a quarantine,
only 0.9.10's `anneal-memory audit-repair` clears it.

### Fixed — one sealed-filename language for writers and readers, and an unreadable file is a result, not a traceback

**The manifest's sealed-filename check refused names this library writes itself.** A database whose
name starts with a dot (`.vault.db`) rotates `.vault.audit.<week>.jsonl.gz`, and the check refused a
leading dot. Every read then rejected the manifest, `verify()` reported "Corrupt manifest" for good,
and each later rotation rewrote the manifest keeping only its newest record. Orphan adoption had the
same mismatch from the other side: it adopted any `<stem>.audit.*.jsonl`, so one stray copy in the
directory made the manifest unreadable. Rotation, adoption and every manifest reader now use one
predicate, bound to the database's own name, so a manifest also cannot name another database's
sealed files.

**A truncated sealed `.gz` crashed `verify()` and `anneal-memory audit`**, because gzip raises
`EOFError`/`zlib.error`, not `OSError`. A file that is unreadable or disappears while `verify()` reads
it now yields `valid=False` with an "Unreadable audit file" error.

**An orphaned sealed file that cannot be read no longer blocks writes, and no longer disappears
silently.** A corrupt or permanently unreadable orphan used to make every later `log()` call raise. A
read error is now retried a bounded number of times within the call; if it persists, the file is left
on disk, unadopted, and writes continue. Each process opening such a trail pays up to about 100 ms on
its first write while the file stays unreadable. `verify()` reports any sealed file the manifest does
not cover as `valid=False`.

**Crash recovery adopts an orphaned week only where it continues the chain.** Its first entry must link
to the last sealed week (or the retention anchor, or genesis), and a non-empty active file must link to
the last week adopted. A week that does not fit stays on disk under its own name and `verify()` reports
it. Previously a week skipped while unreadable was appended after newer weeks once it could be read, and
`verify()` then reported a hash mismatch permanently.

**Crash recovery no longer deletes audit files.** When a week has both a `.gz` and a `.jsonl` copy,
recovery adopts one and renames the other to `<name>.dup-<UTC timestamp>`; a stale gzip temp file is
renamed to `<name>.stale-<UTC timestamp>`. The `.gz` is adopted only when both copies hold the same
bytes, otherwise the copy that reads. A copy left behind for a week the manifest already lists is
renamed aside if it holds the same bytes and otherwise left in place for `verify()` to report; it is
never adopted as a second segment. Set-aside copies are not removed by retention. Previously recovery
deleted the other copy, which could destroy the only complete one, and a crash before that deletion
made `verify()` report a hash mismatch on an intact trail.

**`verify()` no longer misreads a rotation running in another process.** Rotation passes through states
that look broken — the sealed week is on disk before the manifest names it — and `verify()` returned
`valid=False` for them; a whole rotation landing mid-pass could also give `valid=True` without the week
just sealed. Rotation now orders its steps so every intermediate state is recognisable on disk, and
`verify()` re-checks an invalid result for as long as a rotation is visible, up to about 5 seconds after
the first pass, treating a manifest that changed during the pass as a pass to re-run. A trail that stays
broken still fails, and a genuinely invalid verdict costs at least one extra pass. A retention cleanup in
another process is not covered and can still produce an invalid result that a re-run clears, as the
error says. A crash between compressing a week and recording it leaves a state `verify()` waits out in
full until the trail is next opened.

**Rotation fsyncs the compressed week before replacing its temp file, and never seals a week that is
already on disk.** After a power loss the compressed file could be empty while it was the only copy. A
clock stepped back across a week boundary used to overwrite the earlier copy of that week and leave the
manifest unreadable; rotation now waits and keeps appending to the active file.

**`verify()` on an audit directory it cannot search returns `valid=False`** instead of raising
`PermissionError`. A directory that does not exist is still an empty, valid trail.

**An audit line or manifest containing a JSON integer over Python's 4,300-digit limit, or deeply
nested JSON, is now treated as unreadable.** Either one used to raise out of `log()` on every call, and
out of `verify()` and `anneal-memory audit`.

**`AuditTrail.log()` now raises `TypeError` for a non-`str` `event` or a non-`dict` `data`**, before
writing anything, including before a pending weekly rotation. Such an entry used to be written and then treated as invalid on recovery, which
reset the chain and made `verify()` fail.

### Fixed — recovery seeds from genesis, a manifest that cannot be read is not one that is absent, and the rollback's last window is closed

Found by the frontier code seat reviewing the previous round's own fixes.

**Seeding the chain from the manifest did not establish genesis when there is no manifest** — it
retained whatever chain state was already cached. That was correct while only a fresh instance could
reach it; making the rollback re-derive from disk meant it could now run on an instance whose cached
state was stale, and it would then keep the hash of an entry that had just been truncated away. The
next append chained from data no longer on disk. It resets to genesis first now.

**A manifest that could not be read was treated as absent**, failing open to genesis while the sealed
files ended somewhere else — so a transient read error restarted the chain and integrity verification
reported tampering once the disk recovered. Only a missing file is now treated as missing.

**Propagating decode errors from the scan broke the store's health endpoint**, which guarded that
call against `OSError` only. An active audit file holding invalid UTF-8 crashed `status()` instead of
degrading it to unavailable fields.

**The rollback's diagnostic could replace the failure it was describing.** A logging handler that
raised meant the caller received the logging exception rather than the original disk error, and the
re-raise was never reached.

**And the last known-open window in the rollback is closed.** A terminal signal arriving while the
handler opened the file walked past its inner guard, so neither the file rollback nor the cache
invalidation ran and the retry reused the sequence number. The cache is now invalidated as the
handler's first act and re-validated only after a complete restore, so every exceptional exit leaves
the file as the authority. This had been deferred on the belief that closing it meant removing the
restore altogether; that cost belonged to one candidate fix, not to the problem.


### Fixed — recovery now has a chain anchor, or refuses to call itself recovered

Found by the frontier code seat at L3 on the change below, and all three end in the same place: a
false tampering verdict from `verify()`.

**A nonempty active file holding no line that parses gave no chain anchor, and that branch did not
know it.** It fell through on the constructor defaults, so the next append started a fresh chain from
genesis after sealed files that ended somewhere else: `Hash mismatch at seq 0`. That is the same
error, in the same shape, as the zero-byte case fixed hours earlier — the earlier fix asked "is the
file empty?" when the question is "does the active file give me an anchor?" Both branches now call
one helper.

**A failed scan looked exactly like an empty one.** `_read_last_valid_entry` suppressed `OSError` and
`UnicodeDecodeError` and returned whatever it had found before the error, and initialization then
marked itself complete on that partial answer. The failures are correlated rather than independent —
the caller that most needs recovery is a rollback that already failed on this disk. Read errors now
propagate, which is what initialization's own contract already promised.

**A raising log handler could skip the cache invalidation.** The rollback's warning ran before the
safe state was established, so a logging callback that raised took the invalidation with it and the
next append reused the seq — a false tampering verdict caused by a logging config.

**`note_write_failure()` handed back a sequence it knew was stale.** After a failed rollback that
value is deliberately stale until the next re-derivation, and it is folded into the durable
`audit_last_failure` record — pointing an operator at an entry that exists. It returns `None` there
now, which is what its contract already defined as "could not be determined". The rollback warning
also no longer claims the aborted entry *is* still on disk: that is false when `truncate()` took
effect and only its `fsync` raised.


### Fixed — an append never merges into a torn tail, and a failed rollback no longer rewinds past disk

Two HIGHs found by the domain-lens review on 2026-09-07, filed the same day as verified-but-not-
landed, and closed on re-test. **They are one change with a forced order**, and the cheap-looking
half is downstream of the other.

**An append onto an unterminated file destroyed the new entry, not the torn one.** `_initialize`
recovers `seq`/`prev_hash` from the last line that *parses* and leaves the unparseable tail in
place; the next `open(active, "a")` then wrote straight onto those bytes and the merged line parsed
as nothing. Measured across four events: the file held `['first', 'second', 'MALFORMED(233B)',
'fourth']` while `verify()` returned `valid=True, skipped_lines=1`. **One audit entry silently
destroyed with a clean bill of health** — and from the writer's side the append *succeeded*, so
`note_write_failure` never fired, no `dropped_before` marker was emitted and `audit_write_failures`
stayed 0. None of the loss-reporting machinery had anything to report.

Every write here is `json_line + "\n"`, so **a file not ending in a newline is always an incomplete
write** — there is no legitimate reading of that state. The append now terminates the fragment
before writing. **The repair is additive on purpose:** the candidate fix on file was a recovery-time
truncation, and deleting bytes at open is not an operation a tamper-evident log should own. The
damage came from the concatenation, not from the fragment existing. Measured on the same fixture,
the fragment survives as a readable skipped line and the entry survives with it.

It lives on the **append**, not in `_initialize`, and that is not style: `log()` re-initialises only
when `_initialized` is False, so a long-lived process that tore its own tail mid-run never
re-initialises and an init-time repair never fires for it. The append is the operation that does the
damage. It also then sits inside the existing all-or-nothing rollback, so a failed append rolls the
boundary byte back with everything else.

**A failed truncate is not a neutral unknown.** The rollback's truncate is best-effort while the
restore was unconditional, so a failure there left the entry on disk while memory was rewound to
"nothing landed" and the caller's contracted retry reused the seq. Measured with **no terminal
signal at all** — `fsync` reporting EIO after the data landed, then the rollback's `open` failing
EROFS on the same sick disk: seqs `[0, 1, 2, 2]`, `verify(): valid=False`.

The restore is now conditional, and when the truncate fails the handler **stops guessing what disk
looks like and asks it**: `_initialized` is cleared so the next append re-derives `seq`/`prev_hash`
from the file. The fix recorded at the site was to leave memory *advanced* instead — that assumes
the on-disk line is complete, which it is not after an ENOSPC mid-`write`, and measured with it in
place the partial-write case gives `[0, 1, MALFORMED, 3]` and `valid=False`: the same false
tampering verdict, reached from the other side. Re-deriving asserts nothing about disk, so it is
correct in every branch — including the one where `truncate()` took effect but its `fsync` did not.

Re-deriving is only correct if recovery is correct, which is why the boundary fix above had to land
first.

*Not closed:* one ordinary I/O failure plus a terminal signal landing inside the truncate *before it
takes effect* still corrupts. That residual is pinned by a strict `xfail` arm which will start
passing, and saying so, when the structural change lands.


### Fixed — a zero-byte active file no longer restarts the hash chain from genesis

`_initialize` tested `active.exists()` alone. The rollback above truncates back to the pre-append
size, and when the failing append is the first write into a freshly rotated file that size is zero —
so a *successful* rollback leaves a zero-byte active file, which that predicate read as "an active
file with entries". The manifest continuity branch was skipped, `_prev_hash` stayed at genesis, and
the next process wrote seq 0 chained from genesis while the sealed files ended somewhere else:
`verify()` reporting `Hash mismatch at seq 0`. **A false tampering verdict produced by the rollback
succeeding.**

`_rotate_if_needed` already used the correct predicate (`not exists() or st_size == 0`); the two
disagreed exactly where the rollback puts you. They are now one.

The rollback's own failure is logged rather than swallowed with a bare `pass`. It is the branch that
ends in `verify(): valid=False`, and an operator hitting it was getting a red integrity verdict with
no breadcrumbs.

### Fixed — an interrupted audit append no longer leaves disk and memory disagreeing

`AuditTrail.log` is write-first: the entry is fsynced, then three pieces of chain state advance
(`_prev_hash`, `_seq`, `_dropped_since_last`). Those three stores sat **outside** the `try` that
rolls the file back, so a terminal exception arriving after the fsync left the line durable with the
chain state unchanged, and the caller's retry reused the same `seq` and `prev_hash` — `verify()`
reporting a hash mismatch. **A durability hiccup read as tampering**, on the record whose entire
value is telling those two apart.

The stores moved inside the guarded region, the hash computation moved out of it (it is pure), and
the handler now restores a snapshot of the three attributes. **Moving the stores in is not on its
own a fix**: the advance is three separate stores, so an interrupt between any two of them leaves
memory ahead of disk and the retry chains over a hole — measured, it takes the broken windows from
one to two rather than to zero. The restore is what closes it.

**The truncate runs before the restore, not after.** The truncate is the step that must happen and a
terminal signal inside the handler kills everything past where it lands, so the fallible-but-
essential operation goes first. Measured with an ordinary `OSError` as the original failure plus a
single `KeyboardInterrupt` during the restore: restore-first gives seqs `[0, 1, 2, 2]` and
`valid=False` on all three arms; truncate-first gives `[0, 1, 2]` and `valid=True`.

**This narrows the window; it does not close it.** With an ordinary I/O failure as the entry, one
terminal signal is still enough if it lands inside the truncate before `truncate()` takes effect —
so both orderings need exactly one signal in that regime, and truncate-first only moves where it has
to land. Two are required only when the exception that entered the handler was itself terminal. The
residual is pinned by a strict `xfail` arm, so it announces itself when a later change closes it.

Graded by four interrupt points across the append, a three-arm ordering test, and an AST invariant
asserting the guarded region contains all three stores and no call that can reach `self` — because
the restore is only sound while nothing inside that region legitimately changes what it restores.


### Fixed — the schema version check and the migrations are now one locked step (`spore-773`)

`_init_schema` takes `BEGIN IMMEDIATE` and **re-runs the compatibility guard under it**. Before this
they were a check-then-act: process A read `format_version = 1` and passed the guard, process B
migrated and stamped 2, and A then ran *this* version's DDL against a v2 database and stayed live on
it as a write-capable older handle. The monotonic stamp only stopped the marker being written back
*down*; it did nothing about A's subsequent writes.

The schema DDL no longer goes through `executescript`. **Measured:** after `BEGIN IMMEDIATE`,
`executescript` leaves `in_transaction` False — it issues an implicit COMMIT and drops the writer
lock — while `execute` leaves it True. So the three schema scripts run statement by statement, split
with SQLite's own tokenizer, and the three migrations take `commit=False`. The resulting schema is
byte-identical to what `executescript` produced.

⛔ **The guard is called twice and neither call is redundant.** The `__init__` call runs *before* the
WAL pragma, because `PRAGMA journal_mode=WAL` is a persistent write and a store we are about to
decline must not be mutated by the declining. The second call is the only one atomic with the
migrations. They cannot be merged — a pragma cannot run inside a transaction, so the lock cannot be
taken first.

⚠ **This is not new contention.** Opening a write-capable store while another process held the write
lock *already* failed with `database is locked` after the same ~5s timeout, because the
unconditional commit at the end of the method needed the same lock. The acquisition simply moves
earlier.

### Fixed — one parser for `format_version`, because two disagreed exactly where it mattered

The guard parsed the marker in Python (`int(str(v).strip())`) while the stamp decided in SQL whether
the stored text was canonical. They agreed on every value anyone thought to test and disagreed on
`'01'` and `'+1'`: Python reads those as version 1, so a v2 process **migrated** the store and the
SQL predicate then refused to restamp it — leaving the marker naming a generation the database had
already left. **Measured: a v1 process was afterwards admitted to the migrated store**, which is
precisely the hazard the guard exists to prevent.

Both now go through `_parse_format_version`. Unparseable markers (`'v2'`, `''`) are still left
alone, per `_refuse_a_newer_schema`'s documented ruling that locking someone out of every episode
they own over a garbled metadata string is the worse outcome.

### Fixed — a terminal exception no longer silently eats the audit replay tail

`_audit_log_after_commit`'s per-event catch was `except Exception`, so a `KeyboardInterrupt` from the
sink walked past it and out of the deferred replay; `_batch()`'s post-commit handler caught it,
warned once, and **abandoned the rest of the queue**. Measured with a four-episode batch: four
episodes committed, one audit emit attempted, `audit_write_failures` 0, nothing pending, and no
audit file at all — every one of the four "a swallow must not become silence" channels stayed quiet
because none of them ran, and `verify()` would have walked the hole and reported a clean trail.

The catch is now `BaseException`, which routes the drop through those existing channels and lets the
tail continue. ⚠ Per `spore-774` this is **best-effort, not durable**: the `dropped_before` marker
rides into the next entry that lands, so it survives the process only once a later write happens.
What changed is that it is emitted at all — before the fix, nothing was. A real Ctrl-C is delivered once, so containing it per event costs the one interrupted
emit instead of every event after it.

⚠ The cost, stated: a `SystemExit` from the **sink** is now recorded and swallowed rather than
escaping. This method runs post-commit and its whole contract is that nothing it does propagates —
a raise makes the caller read a successful commit as a failure and unlink committed sidecars.
**Do not narrow it back and do not add a re-raise**; that prescription was refused and
mutation-tested on 2026-09-05 and reintroduces the original data-loss bug.

### Fixed — `close()` closes the connection even when the pre-close flush exits

`_persist_audit_health` re-raises `SystemExit`, and `close()` called it *before*
`self._conn.close()`. Measured: an explicit `sys.exit()` in that window skipped the sqlite close
entirely, leaving `self._closed` False and the handle **usable** — a caller that catches the exit
inherits a live connection holding its locks while the store reports itself open. The exit still
propagates; the handle is now closed behind it.

### Fixed — the last-failure pointer is ordered by parsed time, not by string shape

Two defects, one cause: an ordering key treated as text. The shape check accepted any 20-character
string ending in `Z` with a hyphen at index 4, so `9999-99-99T99:99:99Z` passed and string-compared
greater than every real timestamp, **pinning `audit_last_failure` permanently** — the opposite of
the documented "fails toward replacing an unreadable stored value". And second-resolution stamps
made the stale-writer guard a coin flip inside any one second.

Stamps are now parsed to `datetime` and compared as such, and are written with microseconds. The old
20-character form is still accepted on read — stores in the wild hold it, and it has to keep ordering
correctly against the new form. That is also why the comparison had to leave text entirely: `Z`
sorts after `.`, so a stored `…:00:00Z` string-compares *greater* than a newer `…:00:00.500000Z`.

### Fixed — the Python 3.10 contention fallback is anchored on SQLite's message grammar

`("locked" in text or "busy" in text) and "database" in text` classified
`no such table: database_locked_items` as write-lock contention: a schema error reported to the
operator as "another process is writing to this store right now". Now anchored. Measured against
real messages rather than reasoned about — it still matches every contention phrasing, including
`database table is locked: sqlite_master` and `database schema is locked`.

⚠ Narrowing this is the dangerous direction and has been got wrong once already: a breadth seat
proposed excluding any message containing `"schema"`, which would have broken the fix outright.

### Fixed — the batch-safety contract is derived from the code instead of maintained beside it

`_batch()`'s two documented lists were incomplete **in both directions**, one day after the fix meant
to complete them: `upsert_pattern_history` and `seed_pattern_max_level` were batch-aware and unlisted,
and `set_section_schema` appeared in neither list against a sentence worded as an exhaustive universal.
Wrong twice in two days is the signal that a hand-written roster beside the code is the wrong shape —
the same shape `_is_write_lock_contention` was rewritten to abandon and `_RESERVED_AUDIT_KWARGS`
already replaced with a derivation. A test now walks `Store` with `ast` and asserts both lists
partition the methods that read `_defer_commit`.

The second list also split in two, because its members are unsafe for different reasons: `prune`,
`wrap_started`, `wrap_cancelled` and `set_section_schema` commit the DB immediately, while
`save_continuity` and `save_meta` never touch the connection at all.

### Fixed — the wrap-destruction guard is graded on the artifact it protects

The 2026-09-05 HIGH was pinned by a test that drives `store._batch()` directly and asserts
`total_episodes == 1`. That grades whether the batch exited and whether the caller's DML survived; it
never reads the continuity file, which is the whole of the loss. Removing the guard did not turn it
red. A new test drives the canonical pipeline with the interrupt in the deferred-audit replay and
asserts the file on disk holds the new text.

⚠ Run that mutation with the new test selected **alone**: under the mutant the older sibling aborts
the pytest session first, so selecting both reports an abort and looks like neither can go red.

### Known and deliberately not fixed — the schema lock is open-time, not lifetime

`_init_schema`'s writer lock makes the version check and the migrations one atomic step at OPEN
time. It says nothing about a handle that is **already open**: process A opens under generation 1
and idles, B migrates and stamps 2, and A then writes generation-1-shaped data into a generation-2
schema without rechecking. Under a breaking migration that is silent defaulting or a runtime SQL
failure.

⚠ Reading "the check and the migrations are one locked step" as "an older binary can no longer write
to a migrated store" is a true statement standing in for a different question — the same shape as
the create-time `format_version` stamp this guard family already got wrong once. The honest scope is
**open-time, not lifetime**.

Closing it means revalidating the generation inside every write transaction — a read per write, for
a hazard that requires a breaking migration to matter, and `_SCHEMA_VERSION` has only ever been 1.
**If a second generation is ever introduced this becomes a release blocker and must ship with it.**

### Known and deliberately not fixed — the commit/ack race in `_persist_audit_health`

If `commit()` lands durably and a terminal exception arrives before the in-memory decrement, the next
flush adds the delta again (measured: one failure persisted as a count of 2). Refused with reasons at
the site. The direction is the safe one — over-counting a degraded-audit counter still answers the
question it exists to answer, while under-counting is silence. Every cheaper ordering buys that
under-count, and the additive write is load-bearing for multi-writer correctness, so the only correct
fix is a per-attempt token. **It is the token or nothing; do not "fix" it by moving the decrement.**


### Fixed — `SystemExit` is not `KeyboardInterrupt`, and conflating them was a second fail-open

Widening `_persist_audit_health`'s handler to `BaseException` earlier the same day was correct for
`KeyboardInterrupt`: swallowing Ctrl-C for a few statements protects a committed wrap whose staged
sidecars would otherwise be unlinked. **`SystemExit` is a different fail-open with no equivalent
justification.** A long-lived MCP server whose SIGTERM handler calls `sys.exit(0)` would run on past
the point something explicitly told it to stop, and an orchestrator waiting out a grace period would
SIGKILL it instead. Found by complement at L3.

`SystemExit` is now re-raised *after* the rollback; `KeyboardInterrupt` is still swallowed.

⚠ **The wrap stays protected, which is why the re-raise lives here and not in `_batch()`:** on the
batched path it is caught by `_batch()`'s own post-commit `except BaseException`, so a committed
wrap's sidecars are never unlinked. What changes is the `close()` path, where nothing is staged and
the caller genuinely is exiting.

⛔ **Two same-round suggestions were REFUSED, with reasons, so they do not return.** A breadth seat
filed both `except BaseException` sites as HIGH and prescribed re-raising *everything* — that
prescription **reintroduces the data-loss defect the handler exists to close**, demonstrated by
mutation: applying it makes the wrap-protection test abort the run. The same seat filed the widened
lock-contention heuristic as risking an "infinite retry loop"; **there is no retry loop** — EVERY
caller uses the predicate to produce a better error message and then STOPS. The CLI prints and
`sys.exit(1)`s at both its open-time and its command-time boundary; the MCP server returns a tool
result. None of them retries. ⚠ Stated as a RULE and not as a coordinate roster on purpose: an
earlier version of this sentence named two of the three call sites, and the omitted one was the
broadest — the command-time boundary that covers every subcommand that writes. This block exists to
be RE-CHECKED, so the re-derivation is the useful thing to write down:
`grep -rn _is_write_lock_contention anneal_memory/`. Its proposed `"schema" not in text` exclusion would also break the
fix, because `database schema is locked` is a real `SQLITE_LOCKED` phrasing.

### Fixed — `format_version` was a true statement about the wrong moment

`format_version` was seeded through `INSERT OR IGNORE` at creation and never written again, so it
recorded **who created this database** while `_refuse_a_newer_schema` read it as **what schema this
data is in**. A newer binary opening an older store ran its migrations and left the marker naming
the older one; the older binary then passed the guard and wrote to a migrated database. The guard
only ever protected stores the newer binary had *created* — which is not the case that produces
skew. Found by codex at L3.

It is now stamped after the migration sequence, on write-capable opens, as a MONOTONIC conditional
upsert — it may raise the marker, never lower it, and writes nothing when the marker is already
current.

⛔ **The monotonic half was a second fix to the first one, two hours later, and it matters more than
the stamp.** The first predicate was `metadata.value IS NOT excluded.value`, which writes whenever
the values *differ* — in either direction. Against the `spore-773` window (the version check and the
migrations are not one atomic step) that is actively harmful: process A passes
`_refuse_a_newer_schema` while the marker reads 1, process B migrates and stamps 2, and A then wrote
the marker **back down to 1** — so every later open at the older version was let through. The stamp
did not merely fail to refuse; it **erased the evidence that a newer binary had been here**, turning
a one-shot race into a permanent defeat of the guard. `INSERT OR IGNORE`, which the stamp replaced,
would have left the 2 standing — *the fix was strictly worse than the defect in that window.*
Measured in both directions and pinned by a test. A schema generation only advances, so
strictly-less-than is the honest predicate and the no-lower property is structural rather than a
rule to remember. A `read_only` open cannot stamp: it returns
from `__init__` before `_init_schema` runs at all, and a test pins that ordering, because the
write-capable-only property rests entirely on it — a reader that stamps is a reader that locks the
writing binary out of the user's own memory.

⛔ **What this does NOT close, stated because the gap is the interesting part.** This stamps the
SCHEMA generation, not the PACKAGE version. `spore-747` / `spore-751` are about two anneal
*releases* wiring one store — measured, 0.9.9 against 0.9.10.dev0 — and **both are at
`_SCHEMA_VERSION == 1`**. A schema stamp structurally cannot see that skew. Reading this fix as
"the downgrade hazard is handled" would be a true statement standing in for a different question,
which is precisely the defect being fixed, one level up. Detecting a package downgrade needs its
own field and is not built.

### Fixed — the Python 3.10 lock-contention fallback missed real contention

`_is_write_lock_contention` classifies by primary result code where
`sqlite3.OperationalError.sqlite_errorcode` exists — Python 3.11+. `requires-python` is `>=3.10`,
and on 3.10 the TEXT fallback is the entire classifier. It matched only `"database is locked"` or
`"database is busy"`.

MEASURED on live connections with the codes captured alongside, not reasoned from the docs:

    SQLITE_BUSY (5)                 -> 'database is locked'
    SQLITE_LOCKED_SHAREDCACHE (262) -> 'database table is locked: sqlite_master'

The second matches neither clause. So on a supported interpreter, genuine shared-cache contention
was classified as not-contention: the CLI rethrew a low-level `StoreDatabaseError` and the MCP
surface missed its contention response. Now `("locked" or "busy") and "database"`.

⚠ The `"database"` conjunct is deliberate — the measured message carries an object name
(`: sqlite_master`), so a bare `"locked"` test would also fire on an unrelated error naming a table
such as `locked_items`. The test pins four positive and four negative strings.

⚡ Worth recording for the review apparatus rather than the changelog: this branch is the one
Diogenes named as unexercised on three consecutive nights ("Python 3.13 ONLY"), and codex found the
defect in it independently. A coverage gap that gets named and not closed is a defect with a
countdown on it.

### Fixed — a post-commit interrupt could destroy a committed wrap's continuity file

Found by codex at L3 on the SAME DAY's audit-counter fix, which is the point of running L3 after
the fix rather than before it.

`_audit_log_after_commit` swallows with `except Exception`. A `KeyboardInterrupt` or `SystemExit`
raised while `_batch()` replays a deferred audit therefore escaped the `with` block **after** the
outer commit had landed. `validated_save_continuity` sets `db_committed = True` only once that
block returns, and its `except BaseException` then unlinks both staged sidecars — so the new
continuity text is destroyed while the wrap row and the episodes' wrap assignments stay durable.
The comment on that cleanup says removing them there "would destroy committed state permanently".
It was written for `Exception`, and this walks around it. A Ctrl+C during a CLI wrap reaches the
window.

The whole post-commit region now sits under one `except BaseException` at a single call site
(`_replay_deferred_audits`), rather than depending on every statement inside it being individually
non-raising. `_persist_audit_health`'s rollback was widened the same way: an interrupt between its
`BEGIN IMMEDIATE` and `commit()` previously left the transaction OPEN, holding SQLite's writer lock
against every other process — the precise failure that rollback exists to prevent.

⚠ **The cost, stated:** a Ctrl+C during the replay is not delivered. The region is a few audit
appends wide, and the trade is a deferred interrupt against a permanently lost wrap.

### Fixed — a stale pending failure could overwrite a newer one, and THIS MORNING'S FIX OPENED IT

`audit_last_failure` was written with an unconditional `INSERT OR REPLACE`. Writer A defers a
failure inside a transaction, writer B persists a newer one, A closes and overwrites B's record
with its own older string. The count is unaffected — that is an additive UPSERT and cannot lose an
update — but the forensic pointer named the wrong final loss.

⚡ **The window did not exist before 2026-09-05.** Until the `_batch()`-exit and `close()` flush
points were added that morning, the only flush ran inside the failure handler microseconds after
the string was assigned, so a flush could never carry a stale value. A fix reintroducing a
neighbour of the class it closed is exactly what the review layer after it is for.

The write is now conditional on the stamp the same method embeds in the string, read inside the
same `BEGIN IMMEDIATE` so the compare and the write are atomic against the other writer. ⚠ The
stamp is second-resolution: two losses inside one second tie, and a tie replaces — no worse than
the unconditional write. An unparseable or absent stored value also replaces, so a corrupt row
cannot pin the field forever.

### Fixed — the durable audit-failure counter was NOT durable on the batched path

`audit_write_failures` is documented in three shipped places as durable and lifetime-scoped
(README, `types.py`, and this file's own entry below). It was, on the unbatched path. On the
batched one — which is the path `validated_save_continuity`, the canonical wrap pipeline, actually
takes — a lost audit write could die with the process and report **zero** after reopen.

The mechanism is a correct guard with a missing counterpart. `_persist_audit_health` refuses to
commit inside a caller's open transaction, because committing there would publish their
uncommitted DML (a real defect, fixed 2026-09-04). It therefore leaves the delta pending and its
own comment promised *"the next flush (another failure, batch exit, or close) writes it."* **Only
the first of those three existed.** `grep` returned exactly one call site; there was no flush at
`_batch()` exit and none in `close()`. So the loss needed only the last audit failure of a process
to be one the guard had deferred — a transient sink that healed before the batch exited produces
exactly that.

MEASURED in both directions before and after: the repo's own batched scenario plus a healing sink
gives after-reopen `write_failures = 0` with the metadata row absent; with the two added flush
points it gives `1` with the full `[dropped before audit seq 0] at …` string.

⚠ **Why 1848 tests did not see it, and it is the more useful half of this entry.** The guard class
written for this exact field lost its writes through a helper that calls plain *unbatched*
`record()` — the one path where the flush always succeeds. Its sibling `test_a_health_write_never_
destroys_a_batch_that_SUCCEEDS` **does** drive the batched path, and asserts only
`total_episodes == 1`: it grades whether the caller's DML survived and never asks whether the
count landed. The batch case was exercised and the batch case's own property was not. Two
regression tests now assert it, each mutation-checked against its own flush point.

⚠ **Honest scope, stated rather than implied:** durability requires reaching a flush point. A
process killed mid-batch, before either the batch exit or `close()`, still loses that last delta.
The counter survives a normal exit, not a `SIGKILL`. ⛔ And that is the NARROWER half of the bound
(`spore-774`, which rules that this field is never to be called "durable" unqualified): the metadata
write is itself best-effort and issued after the mutation committed, so a full volume can fail it
too. **The guarantee is that a loss RECORDED here survives the process — not that every loss is
recorded.** Found by Diogenes 2026-09-05.

### Fixed — the two halves of one store failed in OPPOSITE directions under version skew

`crystal.py` and `spores.py` both hard-refuse a newer `schema_version` — verbatim, *"refusing to
read it so fields this version doesn't understand aren't silently dropped"*. The SQLite store
wrote `format_version` into its metadata table and **never read it back**. So when one install
wires two different anneal versions at one store, the sidecars failed CLOSED and loud while the
SQLite half degraded SILENTLY. That asymmetry is what made it a correctness hazard rather than a
reporting gap (`spore-747`).

`Store` now refuses to open a database whose `format_version` is greater than this build's, on
both the writer and the read-only path. ⚠ **The check runs immediately after `connect`, before ANY persistent write** — including the
pragmas. It first sat just above `_init_schema`, on the reasoning that schema init is what mutates
the database; measured false the same day by codex — `PRAGMA journal_mode=WAL` is a persistent
database property, and a refused store had already been changed from `delete` to `wal`. The test
asserting `_init_schema` was never CALLED was true and insufficient, because the pragma is not
inside `_init_schema`. An unreadable version now also fails closed rather than being read as
"brand-new database", which would have run this version's DDL against a newer layout.

⚠ **Deliberately narrower than the sidecars':** they also refuse an *unparseable* version; this
does not, and an absent key is not an error either. A sidecar is a cache and this is the user's
memory — locking someone out of every episode they own over a garbled metadata string is a worse
outcome than proceeding. No existing store can trip this: `_SCHEMA_VERSION` has only ever been 1.

### Changed — a lost audit write now records WHERE, not only that it happened

`Store.status().audit_last_failure` now carries the chain position and a UTC timestamp:
`record: OSError(28, ...) [dropped before audit seq 2] at 2026-09-04T18:33:09Z`. It is persisted
with the failure count, so the position outlives the process that saw it.

⛔ **`spore-745` asked for a transactional outbox and one was NOT built — the reasoning is the
substance.** What the hash-chained `dropped_before` marker uniquely provides is TAMPER-EVIDENCE,
because it lives inside the chain. An outbox staged in the SQLite metadata table is not chained
either, so it would not deliver that property during the window it exists; what it would actually
deliver is *durability of a location*. That was obtainable far more cheaply, because
`note_write_failure` already knew the seq and was discarding it.

⚡ **A cheaper idea still was falsified before building:** "advance `_seq` on a dropped write so
`verify` sees a numeric gap" buys nothing — `_initialize` recovers `_seq` from the last entry ON
DISK (`last_entry["seq"] + 1`), so a reopen erases the gap. Identical durability to the marker it
was meant to replace.

⚠ **Wording matters here and was corrected during the work:** it reads *"dropped BEFORE seq N"*,
never *"missing seq N"*. `_seq` advances only on a successful append, so the next entry that lands
reuses the number the dropped one was assigned — "missing seq N" would point at an entry that
exists, and contradict the chained marker sitting on that very entry. The two records now agree by
construction, and a test asserts that agreement rather than the string.

**The chained marker itself is unchanged and still process-local.** `spore-745` stays open for
that half, which is the half that needs the tamper-evidence.

### Fixed — a failed rotation left a false tampering verdict the operator could not clear

Rotation renames the active audit file FIRST, then gzips, then updates the manifest. If a later
step raises — disk full during the gzip is the measured case — the sealed file exists, the
manifest does not know about it, and the active file is gone. The next call reached the
"active file missing" branch and simply advanced `_last_week`, recording a rotation that never
completed; the following append then started a fresh file chaining to the orphan's hash.

⛔ **The cost is a false tampering verdict, not a lost file.** Measured 2026-09-04, same process,
no crash: `verify()` returned `valid=False, "Hash mismatch at seq 3: expected sha256:GENESIS..."`
on a store where nothing had been tampered with and nothing was lost.

⚠ **And the recovery could not be reached by the command an operator runs.**
`_adopt_orphaned_files` already existed and is idempotent, but ran only from `_initialize`.
`AuditTrail.verify` is a **classmethod** and never constructs a trail, so `anneal-memory verify` —
exactly what someone runs when they suspect tampering — could not trigger it. The store read as
tampered until an unrelated operation happened to open it. Rotation now runs the same adoption
before advancing, so the process that broke the rotation is the one that repairs it. Reopen-based
recovery is unchanged and still tested. (`spore-746`, codex L3.)

### Fixed — a tampering verdict claimed the file was fully readable

`AuditTrail.verify` counts malformed lines it skips, and the success return has always carried
that count out. The chain-break return — the one INSIDE the counting loop — omitted
`skipped_lines`, so the dataclass default of `0` overwrote a number already incremented. An
operator investigating *"possible tampering"* was told zero lines were unreadable while
unreadable lines sat in the very file they were being asked to distrust. Measured: a trail with
one malformed line and one broken chain reported `"skipped_lines": 0`; it now reports `1`.

⚠ Unreadable lines are a **competing explanation** for a chain break, not a footnote to it — a
truncated write and a malicious edit both produce a break, and the skipped count is part of
telling them apart. The CLI's human `verify` output never mentioned skipped lines on the invalid
path either, only on the valid one; it now reports on both.

▶ The carried finding said *"`cli.cmd_verify` buries `skipped_lines`"*. **That was misattributed
and is corrected here**: the CLI reported it correctly on the valid path all along, and the count
was being discarded in the library one layer below, before the CLI could see it. Walking every
`AuditVerifyResult` construction in `verify` also showed that **three of the four early returns
omit the field legitimately** — they run before `skipped` exists — so only one site was ever
wrong. Pinned behaviourally rather than by a scan over the return sites, because a structural
"every construction must pass it" assertion would be false of three of them.

### Fixed — two guards that could not see their own subject

- **The reserved-audit-kwarg set was hand-written and covered four of six collision-capable
  names.** `_audit_log_after_commit`'s `event` and `payload` are supplied POSITIONALLY at the
  `_batch` flush splat, so a queued key with either name raises the identical uncatchable
  `TypeError` at the identical call site as the four that were refused — out of a fully committed
  batch, which is the exact "operation succeeded, caller told it failed" path the mechanism exists
  to close. Unreachability is not a defence: the four guarded names are equally unreachable today,
  and the guard's stated purpose is future callers. The set is now DERIVED from the signature by
  parameter kind, so adding a parameter cannot silently widen the hole; the test derives it
  independently and separately proves each name really does collide at the splat, rather than
  looping over the set under test as before.

- **The SKILL.md ladder gate was one backtick pair from vacuous.** Its comment claimed it "cannot
  silently pass a real ceiling"; measured false the same day — the same sentence re-teaching the
  removed 3x ceiling as live guidance PASSED written `` `1x -> 2x -> 3x` `` and FAILED written
  without backticks. The historical-quote exemption keyed on FORMATTING, and code-formatting a
  ladder is the natural markdown instinct. It now requires the line to carry a retrospective cue
  the writer has to mean, and is deliberately tight so an unrecognised cue makes the gate fire.
  This is the only downstream detector for a class that rotted twenty days unnoticed.

### Fixed — the degraded-audit counter reached the CLI and was still structurally zero

`status().audit_write_failures` was added so a swallowed audit write would be *pollable*, then
routed to every transport — and on the one transport operators actually poll it could never report
anything but **0**. It was a plain instance attribute, and a CLI invocation is a one-shot process
that opens a `Store`, runs one subcommand and exits; `status` mutates nothing, so the only process
that could have counted a failure was already gone. Measured 2026-09-04: two episodes committed
with their audit writes refused, and `anneal-memory status --json` printed `"entry_count": 0` and
`"write_failures": 0` **two lines apart**, on a store that had genuinely lost both entries — while
README told operators to poll exactly that. (The MCP path was never affected: one long-lived
`Store` for the process lifetime.)

The count now lives in the store's SQLite `metadata` table — a different I/O path from the JSONL
sink that is already failing — and is seeded from disk at open. It is **lifetime-scoped and
monotonic**: a trail that lost an entry is permanently incomplete and `verify()` returns
`valid=True` over that hole forever, so a number that healed would be a lie. Read-only handles read
it too. The field never shipped, so no released behaviour changed.

⚠ **AMENDED THE SAME DAY BY A CODEX L3 — the first implementation delivered neither word.** It
wrote the whole in-memory total, so two writers seeded from the same base could overwrite each
other and drive the "monotonic" counter BACKWARDS; and `status()` returned the constructor-seeded
field, so a long-lived MCP server or reader stayed permanently at whatever it saw at open. Both
fixed: the write is now an UPSERT that ADDS a per-process delta under `BEGIN IMMEDIATE`, cleared
only after commit, and `status()` reads the row fresh and adds the unflushed delta. **And
"durable" is bounded, not absolute** — a full volume fails the metadata write too, so what is
guaranteed is that a loss *recorded* here survives the process, not that every loss is recorded.

⛔ **And the regression test written for the original defect could not see it either.** It read
`cli.py` off disk and asserted `"status.audit_write_failures" in text`. Mutation-proven hollow:
hardcoding `"write_failures": 0` with the token left alive in a *comment*, plus `if False:` on the
human branch, left it passing and the whole suite green — a substring assertion is satisfied by a
comment, a docstring or a dead branch. Replaced by tests that lose a write in one `Store`, close
it, and read it back from another: the CLI `--json` payload, the CLI human output, the MCP handler,
a read-only handle, and accumulation across sessions. All three mutants (the original one, plus
removing the persist and removing the seed) now fail.

### Fixed — an audit-sink failure could report a COMMITTED operation as failed (AM-AUDIT-AFTER-COMMIT)

0.9.9 shipped a codex L3 HIGH fix establishing the policy *an audit-sink failure must not propagate
once the work is committed*. It was implemented as an inline `try/except` at **one** call site
(`wrap_cancelled`). Measured 2026-09-04: **eight** post-commit emit sites existed and the correction
reached one of them. The class is the portfolio-wide one for 2026-09-04 — **a guard that cannot see
its own subject**: the guard was real, correct, and scoped to the site that happened to be reported.

⚠ **AND THE FIRST CENSUS OF THOSE SITES WAS ITSELF WRONG — EIGHT, NOT SIXTEEN — WHICH IS THE
SAME DEFECT ONE TURN LATER.** It scoped by the SYMPTOM (the literal text `self._audit.log`) and so
could not see seven association methods that reach their commit through a free-function helper's
`commit=` argument and emit via `_audit_log`. Two of those seven — `gc_pattern_associations` and
`sever_pattern_concept` — DELETE edges and then raised a raw `OSError`. Found by the L1 pass asking
about POSITION rather than spelling. Worse, all three guards written that morning inherited the one
scoping decision: the census, the AST scan (which matches the same shape) and the behavioural table
(which enumerated the methods the census produced). **A third guard sharing a blind spot is not
defence in depth.** Closed by asserting `_audit_log` has ZERO production callers, so a future
pre-commit site must state its reason rather than inherit the helper's name.

Reproduced by execution at every site (a sink raising `OSError(ENOSPC)`), not by reading:

- **`wrap_started`** — the four metadata writes were COMMITTED and the raw `OSError` escaped, so the
  caller was told the wrap failed while the wrap was **live**, and the next `prepare_wrap` raised
  `WrapInProgressError`. That is the stuck-wrap lockout 0.9.8/0.9.9 exist to end, reachable through
  the release that closed it.
- **`wrap_completed`** — the highest-cost site, and it was not in the report: the wraps row was
  WRITTEN and `wrap_started_at` CLEARED. The wrap fully succeeded and the agent was told it failed.
- **`prune`** — episodes already deleted. Reached the canonical pipeline: `validated_save_continuity`
  calls `prune()` after the wrap commit.
- **`save_continuity`** — the tmp→final rename had already externalized the file.
- **`record`** / **`delete`** — episode persisted / row gone.
- **`set_section_schema`** — had a bespoke guard that was **narrower than the policy on both axes**:
  it caught only `OSError` (a `RuntimeError` from the sink propagated and failed a completed
  migration) and its `warnings.warn` was not nested-guarded, so under `-W error` the warning itself
  raised — recreating the exact failure the guard existed to prevent.
- **`wrap_cancelled`** and the `_batch` deferred flush were already correct; the flush dropped
  failures silently, which is now a warning.

Every one of these also escaped as a bare `OSError` rather than a `StoreError`, breaching the
caller-consistency primitive `_db_boundary` exists for.

**The fix is a single home, not eight guards**: `Store._audit_log_after_commit(...)` owns the
swallow-and-warn policy (batch-aware, so a post-commit site inside a `_batch` still defers), and all
eight sites route through it. This follows the same move 0.9.8 made for `_WRAP_FINISH_PATHS` /
`_WRAP_CANCEL_PATHS` — a policy that lives as a comment at one call site reaches one call site.

Two tests with two different subjects, deliberately not proxies for each other: a **behavioural** one
driving all eight public methods with a failing sink (both `OSError` and non-`OSError`, and again with
`-W error` so the capturing filter `pytest.warns` installs cannot mask the warning-raises path — the
mask that made the 0.9.9 guard's own test look sound), and a **mechanical** AST scan asserting no
`self._audit.log(...)` call exists outside the two policy helpers, with a non-vacuity probe proving the
scan can actually see one. Mutation-checked: 5 mutants, 5 killed.

⚠ **One collision worth knowing**: the helper's method-name parameter is `method=`, not `operation=`,
because `test_store_operation_literal_has_no_drift` greps `store.py` for that other keyword and
requires every value to be a `StoreOperation`. That scan reads raw source, **docstrings included** —
naming the parameter `operation` failed it, and so did merely mentioning the pattern in a docstring.
Its assertion subject is wider than its claim's subject. Left as-is: the scan works, and a mis-scoped
guard gets fixed or tolerated, never given a neighbour.

### Fixed — the swallow must not become silence (the cost of the fix above, paid)

⛔ **A swallowed audit write was INVISIBLE, and `verify()` reported health over the hole.**
`AuditTrail.log` is write-first — chain state advances only after `fsync` — so a failed write leaves
`_prev_hash`/`_seq` untouched and the next entry chains cleanly across the gap. Measured: **8 store
mutations with 7 dropped writes produced ONE entry and `AuditTrail.verify()` returned
`valid=True, chain_break_at=None`.** The gap was not merely indistinguishable from tampering — it
was indistinguishable from the mutations never happening, under a verifier giving a clean bill of
health. For a library sold on tamper-evidence that is the cost the fix above would otherwise have
charged silently, at fifteen more sites than before.

The `UserWarning` alone could not carry it, also measured: Python's default filter dedups per
location, so **five consecutive failures produced ONE warning**, and under `-W error` the warning
itself raises, the nested guard swallows it, and the caller sees **zero signal of any kind**.

So a swallowed write now reports on **four channels, most-suppressible last**:
1. **`dropped_before`** rides into the next entry that lands — the loss becomes a hash-chained,
   tamper-evident fact rather than an absence (`AuditTrail.note_write_failure`).
   ⚠ **Conditional, and stated rather than implied:** the count is process-local, so it reaches the
   chain only once a LATER write lands. A crash in between still loses it and `verify()` again
   reports `valid=True` over the gap — this closes swallow-only, **not swallow-then-crash**. Both
   L3 seats flagged it independently. Making it durable means persisting outside the sink that is
   already failing; that is a design question about issuing a write from inside a post-commit
   exception handler, not a patch, and it is deliberately left for the next anneal touch;
   ⚠ **AMENDED LATER THE SAME DAY — HALF OF THIS LANDED.** The *count* is now durable (see
   *the counter reached the CLI and was still structurally zero*, below); the ride-along
   `dropped_before` *marker* described in this bullet is NOT, and everything above about it
   stands. The two are different promises: the count says N writes were lost, the marker says
   *where* the gap is in the chain, and only the second must survive into a chained entry;
2. **`Store.status().audit_write_failures` / `.audit_last_failure`** — pollable, which a warning is
   not: an agent that started later, or runs under `-W error`, can still ask;
3. the **`anneal-memory` logger** with `exc_info`, matching how `audit.py` already reports the
   analogous `on_event` failure;
4. the **`UserWarning`**, unchanged.

Also fixed, all found by review of the fix itself:
- **Audit ordering must match durability ordering SITE BY SITE.** `prune` / `save_continuity` /
  `set_section_schema` / `wrap_started` / `wrap_cancelled` commit or externalize *unconditionally*.
  Routing them through a batch-aware helper queued their events while their work landed immediately,
  so a batch that then rolled back discarded the record of a mutation that had already happened —
  **with no warning, where the pre-change bare emit wrote it.** Now `batch_aware=False` at those five.
- **`stacklevel` is a parameter.** At the `_batch` deferred flush the old fixed `3` pointed at
  `contextlib.py:148` — stdlib, not the operator's code — and keyed Python's per-location dedup
  registry there, collapsing every batch-flush failure process-wide into one warning at a bogus
  location.
- **The deferred queue carries its origin** `(method, committed)`. Every flush-time warning
  previously read `"_batch: the batched write COMMITTED"`, including for `wrap_completed` — the
  diagnostic was least specific exactly where a loss costs most.
- `set_section_schema`'s bespoke guard is gone: it caught only `OSError` (a `RuntimeError` from the
  sink failed a completed migration) and its `warn` was not nested-guarded.
- README's load-bearing tamper-evidence sentence, `delete_episode`'s "Logged in audit trail",
  the GDPR line, the quickstart, and a `Warns:` section on all **15** affected public methods — these
  now emit a warning on a SUCCESS path and no docstring said so.

**1812 tests (1764 → 1812, +48), mypy clean, ruff 64 — one BELOW the prior 65** (the module-level
`Path` import in `tests/test_audit.py` is now used). Every number here re-derived from disk, because
the project-memory file that recorded the ruff baseline said 64 and the baseline at HEAD was 65.

**Mutation-checked throughout: 15 mutants across the audit policy, the SKILL.md ladder gate, the
pre-push gate and the generated-instruction pin — all killed.** ⚠ Three did not die on the first
attempt, and each one taught something the tests could not have told us:
- reverting the batch-deferral branch survived the *filtered* run and was killed only by the full
  suite — the `-k` selector, not the coverage, was too narrow;
- deleting the `note_write_failure` call and re-enabling `batch_aware` on `save_continuity` both
  survived a green 96-test suite, because **the behavioural table varied the sink outcome and the
  method while holding CONSTANT the channel that reports it** — every assertion was `pytest.warns`.
  The defect lived in the dimension the fixture held constant. `TestSwallowedWriteIsStillVisible`
  exists to vary that dimension;
- truncating the *second* SKILL.md ladder survived the per-line form, because that line also mentions
  `12x`/`18x` in its demotion sentence — a per-line max is still a proxy. The gate now judges the
  ladder RUNS themselves (ascending, not a demotion pair, not a whole-span historical quote).

### Fixed — codex retried and earned the seat: a durability hiccup was reading as TAMPERING

The first L3 pass had codex time out and produce nothing. Per today's ruling that *being stingy with
codex is a defect, not thrift*, it was re-run on a tighter scope. It returned two HIGHs and a MED,
and closed with the line that matters most: **"the current regression tests replace `AuditTrail.log`
wholesale with a function that raises before writing, so they cannot detect the post-write ambiguity."**
Correct — every fixture in the new suite varied the sink outcome and the method while holding
constant WHERE IN THE WRITE the failure lands, and that is the dimension both HIGHs live in.

- **HIGH, FIXED — the append was not all-or-nothing.** `write` + `flush` succeed, `fsync` raises
  EIO: the complete line is already on disk while `_seq`, `_prev_hash` and the drop counter are all
  unchanged, so the caller's retry re-emits the SAME `seq` and `prev_hash`. **Reproduced:** seqs on
  disk `[0, 1, 1]`, `dropped_before` `[None, 2, 3]` — the pending drops counted twice AND the entry
  that actually landed counted as dropped — with `verify()` returning `valid=False` and a hash
  mismatch. **A durability hiccup reported as tampering, by the record whose entire job is telling
  those apart** — and the `dropped_before` mechanism added in this same release is what made the
  double-count possible. Now the pre-append size is recorded and restored if the append does not
  fully complete, so disk agrees with memory: nothing landed. Covers the partial-write (ENOSPC
  mid-line) case too, which otherwise concatenates with the retry into unparseable JSON. After:
  `[0, 1]`, `[None, 3]`, `valid=True`. Mutation-checked.
- **HIGH, NOT FIXED — the window is `close()`/reopen, not "a crash", and the comment now says so.**
  **This comment has been wrong twice in one day, each time overclaiming.** Measured: a committed
  mutation whose audit write was dropped, then an ORDINARY store close and reopen — no crash —
  leaves 3 episodes against 2 audit entries, no marker, `verify()` `valid=True`, and
  `status().audit_write_failures` back to **0**. Every CLI invocation opens and closes a Store, so
  across CLI commands the mechanism effectively never fires. Making it durable means a transactional
  outbox, not a resettable integer (which just moves the window); left named rather than half-built.
  ⚠ **CORRECTED IN PLACE, same day:** the final clause of that measurement — `audit_write_failures`
  back to **0** — no longer holds; the counter is now persisted and seeded at open, so a reopened
  store reports **2**. The rest of the measurement is unchanged and still true, and the
  "transactional outbox, not a resettable integer" judgement still governs **the marker**, which is
  what it was about. It does not govern the count: a lifetime count has no window to move, because
  it is written when the failure happens rather than riding the next entry.
- **MED, pre-existing, filed:** an exception during rotation (after the rename, during gzip or the
  manifest write) leaves an orphan whose sealed file is not adopted, and `_rotate_if_needed` then
  reads "active missing" as a successful rotation. Not introduced here — this release only changes
  whether the caller swallows that error.

New `TestFailureLandsAtDifferentPointsInTheWrite` exists specifically to vary the dimension the rest
of the suite holds constant. 1822 tests, mypy clean, ruff 63 (two below the 65 at HEAD).

### Fixed — L3 residuals, and one guard of mine that could never have fired

⚠ **THE L3 PASS WAS NOT COVERAGE AND IS RECORDED AS A GAP, NOT A CLEAN BILL.** codex timed out and
produced no review; glm was cut off part-way through the target. What follows is what two partial
seats reached. This change set stays on the bugfind list.

- **A queued audit kwarg could raise a `TypeError` out of a committed batch** (complement). The
  `_batch` flush passes `method=`/`committed=`/`stacklevel=`/`batch_aware=` explicitly and then
  splats the queued kwargs; a queued key with one of those names raises *at the call site*, after
  `commit_succeeded` — the "operation succeeded, caller told it failed" path again. Unreachable
  today (`actor=` is the only pass-through), refused structurally now.
  ⛔ **My first fix for it was a guard inside `_audit_log_after_commit`, and the test proved it could
  never fire** — Python binds every one of those names to the *parameter*, so they never reach that
  method's `**kwargs`. The assertion's subject was the callee's kwargs; the claim's subject is the
  caller's splat. **The day's class, one more time, inside the fix for a finding about it.** The
  check is now a free function run at *enqueue*, on both paths that feed the flush, with a test
  asserting both are covered.
- **A stray frozen schema was cleared but not named in the cancel audit** (glm, confirmed on disk).
  `had_any` counts four lifecycle keys; the payload named three. A store carrying only a stray
  `wrap_section_schema` — a crash between `wrap_started`'s schema INSERT and its token INSERT — fired
  the event with an EMPTY payload plus `partial_state`: a record saying *something* was cleared
  without saying what, on the exact recovery case the marker exists to flag. Recorded by presence.
  The comment above it said "none of the three keys" while the code checked four.
- **The `dropped_before` guarantee is conditional, and now says so** (both seats, independently).
  The pending count is process-local: a crash between the swallow and the next successful write loses
  it, `__init__` resets to 0, and `verify()` again reports `valid=True` over the gap. This closes
  swallow-only, **not swallow-then-crash**. The comment claiming a "chained FACT" was overclaiming
  and is corrected rather than quietly kept. Persisting it means issuing a write from inside a
  post-commit exception handler — a design question, not a patch — and is deliberately left.
- Measured while checking codex's focus questions: the drop count **survives a weekly rotation**,
  rides into the first entry of the new file exactly once, verifies across both files, and
  **accumulates without early reset** across repeated failures. Both pinned.

Also: `[tool.ruff] exclude = ["project_memory"]`. The project memory moved into this repo on
2026-09-04, bringing the archived Phase-1 hostile-testing scripts with it; ruff linted them and added
52 findings to a baseline that is otherwise a real signal. They are receipts of what was run then —
"fixing" one would edit the evidence.

### Fixed — a docstring that could not be COLLECTED on half the support matrix

CI went red on 2026-09-04: `SyntaxError: invalid escape sequence '\\`'` in `tests/test_integrity.py`,
on Python **3.10 and 3.11**, in a docstring added the same day. It is a *SyntaxWarning* on 3.12+ and
a hard *SyntaxError* under pytest's assertion rewriter on 3.10/3.11 — so the file could not even be
collected there.

⛔ **The full suite had passed locally, twice, on that file.** The dev machine runs 3.13; CI runs
3.10–3.13. **"Tests pass locally" was a claim about one interpreter out of four**, and the missing
three quarters were invisible rather than red — an instrument reporting health on an axis it does
not measure, which is this release's recurring shape.

`TestSourceCompilesCleanlyOnEveryTargetPython` now compiles every module with `SyntaxWarning`
promoted to an error, which **reproduces the 3.10 failure on any interpreter** and closes the version
gap for this class without needing the other versions installed. The pre-push hook runs it too, so
it is caught before the push rather than after. Mutation-checked by reintroducing the exact escape.

### Added — a pre-push hook, because the test alone still left the window open

The levain seat's read of the incident, and it is the sharper one: **the guard catches it at COMMIT
time, and nothing fires between "the stamp is wrong" and "it is public."** CI runs *after* the push,
which is after the damage. The flow action-boundary hook was the only thing in that window, and it
had just failed its one job.

`scripts/hooks/pre-push` runs the release-stamp gate and refuses the push. Install once per clone
with `bash scripts/install_hooks.sh` (it sets `core.hooksPath`, so a hook dropped in `.git/hooks/`
is ignored — the hooks that fire are the versioned, reviewable ones).

⛔ **It fails CLOSED.** A guard that degrades to a pass when it cannot run is the exact shape of the
defect it guards against — an instrument reporting health because it could not look. The escape is
explicit and visible rather than silent: `git push --no-verify`.

**Verified on the real path, not simulated**: reproduced the 0.9.9-on-a-post-tag-HEAD defect on a
scratch branch and `git push` was refused with the bump instructions.

### Added — a test that HEAD is not stamped at an already-released version

spore-710's policy — *the commit after a release bumps to the next `.devN`, or the release commit is
the last one on that number* — was written into this CHANGELOG on 2026-09-03, and **the very next
commit after the `v0.9.9` tag landed still stamped `0.9.9`**. The action-boundary hook surfaced
spore-710 before that push and the push happened anyway: the note was on screen, correct, and
specific, and it did not change the behaviour.

That is why this is now a test. Reading is not acting, and **structural invariants beat discipline** —
the 0.9.9 cut had already shown the mechanical half works, since a consistency test is the only
reason the *third* stamp site (`server.json`) was found at all.

It reads **git tags, not PyPI**, deliberately: an unreachable network oracle degrades to a PASS,
which is this defect's whole shape — an instrument reporting health because it could not look. Skips
loudly outside a git checkout or with no tags. Mutation-checked by restoring the exact defect.

⭐ Credit where it belongs: the levain seat built the equivalent guard the same morning, after the
identical shared defect. anneal had the policy and no test; levain had neither and now has both.

### Fixed — the AM-LEVELCAP tail was larger than 0.9.9 reported, and a peer's Unicode-arrow tip found it

0.9.9's notes said "eleven surfaces". That was an **undercount**, and the correction came from the
levain seat: their own capped-ladder sweep had missed a site because the grep was ASCII-only and the
text used `→`. Re-swept anneal across both arrow spellings plus the `2x/3x` and `(2 or 3)` phrasings
and found **twenty-two more**, in `graduation.py`, `continuity.py`, `types.py` and `store.py`.

Three were **false about current behaviour**, not merely stale: comments asserting `_GRADUATION_RE`
is `2x/3x-only`. It excludes 1x but has had **no ceiling** since AM-LEVELCAP — which the file already
said correctly at another site, warning in as many words *"it is 2-AND-UP WITH NO CEILING since
AM-LEVELCAP, not '2x/3x'"*. The rest were `(2x/3x)` used as a gloss for **Proven-tier**, which is
2-and-up, so the gloss silently re-taught the removed cap.

⚠ **Deliberately left alone**, because they are accurate: comments explaining *why the cap existed*
(that is the rationale for removing it), anything scoped `pre-0.4.6` or "BEFORE that", and
`_BARE_GRADUATION_RE`'s "bare 2x/3x graduation" — that regex genuinely **is** still `[23]` under
`spore-676`, so naming its range is correct rather than stale.

⚖ **The transferable half is the grep, not the fix.** A ceiling can be taught in ASCII (`->`) or
Unicode (`→`) arrows, as a range (`2x/3x`), as a set (`{2, 3}`, `(2 or 3)`), or as a parenthetical
gloss on a word that means something wider. A sweep for one spelling reports clean while the others
sit untouched — and two repos hit that same failure on the same day, independently.

## [0.9.9] — 2026-09-04

⚠ **VERSION STAMP POLICY, adopted 2026-09-03.** The commit after a release bumps to the next
`.devN`, or the release commit is the last one on that number. Both are acceptable; a published
number left standing on a moving `main` is not. **0.9.8 broke this**: PyPI's upload landed
2026-09-02 13:28 EDT from `a067a7d` (which the `v0.9.8` tag correctly points at), and three more
commits landed at 13:33, 13:41 and 14:09 while `pyproject.toml` still read `0.9.8`. So "0.9.8"
named two different trees and what a developer cloned was not what an adopter installed —
including a `tool-integrity.json` mismatch that makes anneal's own `verify_integrity` report
`possible tampering` on a clean install. Nothing below shipped in the published 0.9.8.

### Fixed — `wrap_cancel`'s read/clear window is now actually closed, not just described as closed

0.9.8 shipped the sentence *"the window is removed rather than narrowed"* without the statement
that makes it true. Under the store's default `isolation_level=""` the implicit `BEGIN` fires
before DML only, never before a `SELECT`, so `wrap_cancelled()`'s three metadata reads ran in
autocommit and a peer on another connection could replace the wrap between the last read and the
first write. Measured 2026-09-03 and driven to completion: the caller returned the OLD token with
`partial_state=False` while the peer's live wrap was destroyed — verbatim the outcome the release
note called impossible. `Store.wrap_cancelled()` now opens with `BEGIN IMMEDIATE`, so the reads
take the write lock and read-and-clear is atomic across connections.

The flock does not cover this path: `continuity_lock` guards the continuity *file*, its own
docstring says it does not span the wrap lifecycle, and none of the three `wrap_cancelled()` call
sites takes it. (`wrap_started` turned out to have the same defect and the same non-coverage —
see the next section — so both methods now take the lock; neither rests on that exclusion.)

### Fixed — `wrap_started`'s single-writer guard had the SAME false-atomicity claim, found by generalising

Not filed by the reviewer — found by asking whether the `wrap_cancelled` defect had siblings, which it
did, in the one method held up as documenting its own limit honestly. `wrap_started`'s **docstring**
said the guard reads `wrap_started_at` *"inside the SAME transaction as the writes, so the check-and-set
is atomic on this connection"*. Measured: `in_transaction` was `False` at the guard read. The inline
comment 120 lines below stated the limit **correctly** (*"there is no BEGIN IMMEDIATE and the SELECT
takes no write lock"*) and deferred the close to an external flock — but `continuity_lock` is taken
inside `validated_save_continuity` only, **never in `prepare_wrap`**, which is what calls `wrap_started`.
So nothing excluded the competing writer, and two connections could each pass the guard and one wrap
snapshot be silently clobbered. `BEGIN IMMEDIATE` now takes the write lock before the guard read.

⚠ Both descriptions were of the same code and only one was true. A reader who consulted the docstring
was told the window was closed; a reader who consulted the comment was told it was open and covered by
a lock that path never takes.

### Fixed — the audit trail and the receipt computed "is this partial state" two different ways

Eleven lines apart in one method: the audit half tested the **raw** metadata string, the receipt
half the **parsed** value. They agreed everywhere except on unreadable JSON — which is precisely
the recovery case the `partial_state` audit marker exists to flag. The receipt reported
`partial_state: true` while the tamper-evident record logged the same event as a routine
abandonment. One parse and one predicate now feed both. Valid JSON of the wrong *shape* (e.g.
`[1, 2]`) is now partial too, which the raw-string test had called healthy. ⚠ Precisely: only the
AUDIT half widened — the receipt already treated wrong-shape JSON as partial, because it always
filtered on `all(isinstance(x, str))`. The two halves now agree; the receipt's behaviour is
unchanged.

### Fixed — `WrapCancelReceipt.episode_ids` docstring contradicted itself in one sentence

It said `None` meant *"there were none or the stored JSON was unreadable"*, then that `[]` meant
*"a wrap really did freeze an empty list"* — the two cannot both hold. Measured: a wrap with no
episodes stores `"[]"` and reads back as `[]`, never `None`. A caller following the first clause
would branch `if episode_ids is None` and treat the **corrupt** case as the benign one, which is
the confusion `partial_state` was added to make loud.

### Fixed — two guards that passed without exercising what they were named for

- `test_report_cannot_name_a_wrap_it_did_not_clear` was documented as *"the race made concrete"*
  and contained **no concurrency**: the peer replacement ran sequentially, before the handler was
  entered. Renamed to `test_report_names_the_current_wrap_not_an_earlier_one` (it does prove the
  handler reports current state, which kills the pre-read mutant), and a genuinely interleaved
  test now injects a peer write on a second connection between the caller's reads and the
  caller's clear. Mutation-checked: removing `BEGIN IMMEDIATE` fails the new test **and nothing
  else** — all four pre-existing tests, including the one named for the race, stay green on the
  live defect. (Scoped: removing the `BEGIN IMMEDIATE` in `wrap_cancelled` SPECIFICALLY. There are
  now two such statements, and stripping both fails two tests.)
- SKILL.md — the depth doc an **agent** loads, and the file that actually rotted — was guarded by
  a single hardcoded `wrap_cancel` string literal, while README.md, which did not rot, carried an
  every-tool loop. Measured: erasing `delete_episode` from SKILL.md left the full suite green.
  `test_skill_documents_every_tool` now mirrors the README loop with the same `spore_*` exemption.

### Fixed — write-lock contention no longer reads as a broken database, on either surface

Both `wrap_cancel` transports now translate SQLite write-lock contention into a next action instead
of surfacing a raw `database is locked`. On the MCP side the lock is *signal*, not merely an error:
it proves a peer is writing right now, which is evidence the wrap is LIVE rather than stranded — the
one case the tool's own description says not to cancel — so the message says do NOT retry blindly.
On the CLI side, `Store.__init__` runs `INSERT OR IGNORE` on every write-capable open and that takes
the write lock even when the row exists, so a second process died at construction with
`SQLite schema_init failed on <path>: database is locked`. That is `anneal-memory wrap-cancel` — the
command an operator reaches for when a session is stuck — answering with what reads as corruption.

⚠ **Neither is a new failure mode**, and the first draft of this entry wrongly said so. Measured: the
pre-`BEGIN IMMEDIATE` code failed under the same contention at the first INSERT with the identical
error at 5.19s, versus 5.20s now. The lock statement only moved the failure ahead of the reads. What
was always missing was a reachable next action — 0.9.8's own defect class.

Contention is detected from the `sqlite3` error preserved as `__cause__`, keyed on
`sqlite_errorname` (guarded: `requires-python` is >=3.10 and the attribute is 3.11+). Never from the
wrapper's formatted message, which embeds the store path — a database under a directory named
`locked/` would fool a substring test. `cause_type_name` cannot do this job despite being advertised
as the retry-dispatch key: `SQLITE_BUSY` and a malformed database image are both `OperationalError`.

### Fixed — an in-progress wrap was refused only after waiting out the write lock

`BEGIN IMMEDIATE` made `wrap_started`'s single-writer guard cross-connection atomic and, as first
written, also put the write lock in front of a question it is not needed for. **"Is a wrap already
in progress" is a READ, and WAL readers never block** — but a caller whose correct answer was
`WrapInProgressError` instead waited out `busy_timeout` (5s by default) behind an unrelated writer
and got `StoreDatabaseError`: told the database was broken when the true answer was available
instantly. Measured at 0.85s and the wrong class against an 800ms timeout. Under several parallel
sessions this converts real refusals into stalls.

A refusal-only pre-check now runs before the lock is taken: **0.85s → 0.000s**, correct class, and
the clobber guard is unchanged because the authoritative check stays inside the transaction.

⛔ **The soundness turns entirely on the direction the fast path can err.** It can only REFUSE,
never grant. A stale "no wrap in progress" falls through to the real check inside the lock, so no
clobber is possible; a stale "wrap in progress" is a spurious refusal, which is safe and is exactly
what this method did before the lock existed. A double-check is sound only when the fast path errs
toward the safe answer — here that is *refuse*.

⚠ The first cut placed the pre-check ABOVE `_db_boundary` and the suite caught it at once: a SQLite
failure on that read escaped as a raw `sqlite3.OperationalError`, breaking the caller-consistency
primitive ("every store failure surfaces through `StoreError`") that boundary exists for. It sits
inside the boundary and before the transaction — the only placement that gets both. **An
optimisation outside the error boundary is a hole in the error boundary.**

### Fixed — the AM-LEVELCAP carried tail: eleven surfaces still teaching a ceiling removed in 0.9.7

0.9.7 lifted the `level in (2, 3)` cap because a pattern earned 4+ times could neither validate nor
crystallize out. **Eleven surfaces went on describing the cap for three weeks** — because a widening
emits no error signal anywhere downstream. Nothing breaks; every consumer keeps working correctly
against the narrower contract it already knows, and the only symptom is absence.

⛔ **One of them was CAUSATIVE, not cosmetic.** `crystal.py`'s consumer contract told readers that
`crystallize` requires `level ∈ {2, 3}` and that a consumer "MUST guard `level in (2, 3)`" — and at
least one consumer did exactly that, so the cap the release removed was **re-derived from the
documentation** by every reader who trusted it. Corrected to `MIN_PROVEN_LEVEL`, with the causal
chain recorded in place.

Also corrected: `SKILL.md` taught `1x → 2x → 3x` full stop, in the doc an **agent** loads — now the
open ladder with no top rung, and pinned by a new test, because the generated instructions had
`TestTeacherCoversReaderRange` and SKILL.md had nothing; `crystal.py`'s module header said patterns
graduate IN at 3x (it is `MIN_PROVEN_LEVEL`, 2); a `UserWarning` called an Nx pattern "top-tier
(3x)"; four field comments read "(2 or 3)"; and the citation-validator docstring said it scans
"2x/3x lines" when its regex has had no ceiling since 0.9.7.

⚠ **`_BARE_GRADUATION_RE` deliberately stays `[23]`** — widening it puts fourteen mature carried
patterns onto the bare-demotion path at the next re-stamp. But its justification said "the asymmetry
is inert", which was **measured false**: of flow's live pattern lines only three carry an
`[evidence:]` tag, fourteen are bare at level ≥ 4, and ten of those were dated to the wrap then in
progress. Today-dated bare 4x+ lines are the habit, not the exception the date-gate assumption
relied on. The deferral stands on blast radius; only its stated reason was wrong, **and a deferral
resting on a false premise is one somebody re-opens for the wrong reason**.

### Fixed — two assertions used for type narrowing did not survive `python -O`

`assert package is not None` and `assert cont_tmp is not None` enforced pipeline invariants that
vanish under `-O`, where the following line raised `TypeError`/`AttributeError` on None instead of a
typed library error — at a point where the DB has already committed. ⭐ The identical correction was
already made for `meta_tmp` and documented **twenty lines below `cont_tmp`**: it landed on one
sibling and not its neighbour. Both are explicit raises now.

### Fixed — an invented quotation, and a published claim that used the regex it was broken by

A comment attributed *"not a one-way 3x ratchet…"* to "the shipped methodology" in quotation marks;
the string appears nowhere but in that comment. Now cites the real site. And 0.9.7's release note
asserted the 1x floor while quoting `([2-9]|\d{2,})` — the regex whose `\d{2,}` matched a
zero-padded `01x` as level 1, i.e. the note asserts the property that bug broke. Corrected in place.

### Fixed — an "EXACTLY" test that checked one direction, and the one it named

`test_marker_kinds_taught_are_exactly_the_kinds_the_reader_accepts` proved only *accepted ⊆ taught*.
Its own docstring names the risk as "teaching a marker the reader silently drops" — the **other**
direction, and the unchecked one. The converse now round-trips every taught marker through the real
reader. Scoped to the teaching shape rather than every backticked glyph, because a naive scan fails
on correct text (the instructions also backtick the markdown bullet, the level separator, and `~` as
an explicit non-marker) — the same over-matching trap as the SKILL.md "CLI only" guard.

### Added — AM-WRAPCANCEL-CAS: `wrap_cancel` can be asked to prove the wrap is yours

Alex De Groodt's **A3**, reported 2026-08-04 and deliberately NOT shipped in 0.9.8, whose letter said
so rather than letting him assume it had landed: the lock recorded only `started_at` — no owner, no
PID, no expiry — so `wrap_cancel` could not refuse on the grounds that the wrap belonged to somebody
else. `WrapInProgressError` stops a second wrap *clobbering* the first; there was nothing stopping a
second session *cancelling* it.

`Store.wrap_cancelled(expect_token=...)` now clears the wrap only if the store's current token is
exactly that one, raising the new `WrapOwnershipError` and changing **nothing** otherwise. Reachable
from both transports — `wrap_cancel`'s optional `wrap_token` argument over MCP, `--wrap-token` on
`anneal-memory wrap-cancel` — because a guard the caller cannot reach is no guard, and the caller
here is precisely the agent Alex was.

⚡ **It is a real compare-and-swap, and it could not have been written before today.** The compare
and the clear run inside the `BEGIN IMMEDIATE` added above, so no peer can replace the token between
them. Written a day earlier it would have been a read-compare-write with a live window — a guard
carrying the exact defect it was written to close. Mutation-checked in both directions: removing
`BEGIN IMMEDIATE` fails the cross-connection atomicity test while the other four pass; removing the
comparison fails the refusal tests.

⛔ **What this does NOT do, stated because a lock invites the opposite conclusion:** it does not
establish liveness. Write-lock contention proves only that *something* is writing. Ownership is
answered by the persisted token or not at all — which is why the token, not the lock, is the guard.

`actual is None` is deliberately distinguishable from a mismatched token: the first means the
caller's own wrap already finished (retry-safe, nothing to do), the second means cancelling would
destroy another session's compression. Both transports report them differently. Omitting the token
keeps the historical behaviour and is the override — there is no separate `force`, because an
unproven cancel *is* a cancel with no claim, which is what every existing caller already does and
what the original stuck-wrap recovery needs.

⚠ **Still open, and still Alex's and Phill's call** (`spore-699`): the transport-layer *age refusal*
versus Alex's competing idempotent-`prepare_wrap` proposal. This change forecloses neither — both
need exactly this compare-and-swap underneath, and both must preserve the frozen-token contract.

### Fixed — six more the L3 mesh found in the CAS itself, one of them a lockout

The frontier seats reviewed the compare-and-swap above. **Both flagged the same defect** (glm HIGH,
codex MED), which is the strongest signal the mesh produces, and codex reproduced two others by
execution.

- ⛔ **A PARTIAL STORE WAS REPORTED AS AN IDLE ONE — Alex's original lockout, through the guard
  written to prevent it.** `actual = cancelled_token or None` collapsed "nothing here" and
  "something here but no usable token" into one answer. A store with `wrap_started_at` set and
  `wrap_token` empty (a crash, a hand edit) told the operator NO WRAP IS IN PROGRESS while
  `wrap_started_at` survived the rollback — so the next `prepare_wrap` failed with
  `WrapInProgressError` and the store looked permanently stuck, with the message insisting nothing
  was wrong. `WrapOwnershipError` now carries a three-way state and `actual is None` means IDLE and
  nothing else; the partial case names the one recovery that works (cancel *without* the token).
- **A receipt-building step after the destructive commit could fail.** The parse ran after the clear
  and caught only `JSONDecodeError`; an invalid-UTF-8 BLOB raises `UnicodeDecodeError` and a
  5,000-digit integer raises `ValueError`. The wrap was cleared, the caller got an exception, and no
  receipt or audit event existed. Parsing and classification now happen inside the transaction, so a
  failure rolls back instead. **The rule: nothing after a destructive commit may be able to raise.**
- **A warning filter set to error undid the audit guard.** Under `-W error` or `PYTHONWARNINGS=error`
  the `warnings.warn` added above *raises*, recreating exactly the committed-then-reported-as-failed
  path it was written to remove. ⚠ Its regression test masked this, because `pytest.warns` installs
  a capturing filter — the guard's own test made the guard look sound.
- **`WrapOwnershipError` could not be pickled** (keyword-only constructor, no `__reduce__`), so it
  crashed multiprocessing, RPC and serializing log handlers *while handling a refusal*.
- **Both token validators used `re.match`**, and `$` matches before a trailing newline, so a
  33-character token was accepted and then reported as an ownership mismatch rather than a malformed
  argument. Now `fullmatch`, matching `save_continuity`, with the JSON schema bounded to 32.
- **The concurrency tests proved the lock by timeout.** Peer-noncompletion within a window is
  evidence, not proof: a mutant that fails to schedule the peer produces the identical observation.
  All three now assert `in_transaction` at the injection point, which is true iff `BEGIN IMMEDIATE`
  ran and kills the mutant with no timing dependence.

⚠ **And the mutation run caught one more that review did not.** The regression test for
*non-`JSONDecodeError`* parse failures stored bytes whose length happens to decode cleanly as UTF-16
and then fail as a `JSONDecodeError` — the case the narrow catch already handled. It passed against
the mutant while its name certified the stronger claim; one character decided it (`utf-8` vs
`utf8`). Each payload is now asserted to raise the class it exists for, so it cannot drift back.

### Fixed — five defects the L3 mesh found in this change set's own fixes

The frontier seat (codex) reviewed the fixes above and found the same class inside them.

- **A committed cancellation could be reported as a failure.** `wrap_cancelled()` commits, then
  writes its audit event. An audit I/O failure — disk full, permissions, a failed rotation —
  propagated out with the metadata already cleared and no receipt returned: the operator is told the
  cancel failed when it succeeded, a peer finds its token gone, and no audit records why. The policy
  already existed in this file: `_batch` documents that audit-flush exceptions are swallowed after a
  successful commit because propagating one "would trick the caller's outer except clause into
  cleaning up tmp files that represent committed state — a data-loss path." Now warned, not raised.
- **The contention message claimed the pending wrap was live.** A write lock proves only that
  *something* is writing — an unrelated `record`, a prune, a schema init on a fresh open, or an
  abandoned transaction holds it identically while an old wrap stays stranded. Locks carry no
  ownership. ⚡ The test made the point by accident: it holds a raw `BEGIN IMMEDIATE` on an unrelated
  connection — the counterexample — while asserting the "live" conclusion. Both message and test now
  say what is actually known and defer ownership to `status`. (Real liveness needs persisted
  owner/lease data — that is the next round, not something a lock can supply.)
- **`wrap_cancelled` clears four lifecycle keys and classified on three.** A store holding only a
  stray `wrap_section_schema` reported "no wrap was in progress" and emitted no audit event at all —
  leftover state cleared with no record. It is counted as state now, deliberately not as
  *completeness*: pre-AM-SCHEMASNAPSHOT wraps have no frozen schema and are otherwise healthy.
- **The CLI contention translation was scoped to the store OPEN only**, so a peer taking the lock
  between a successful open and the command's own write still escaped as a raw traceback — from the
  command whose messaging claims to prevent exactly that. It now sits in one shared boundary in
  `main()`, covering every subcommand rather than the one that was noticed.
- **Two negative tests could not fail.** Both built a `StoreDatabaseError` with no underlying
  `sqlite3` cause, so the contention predicate exited at its first type check and a regression
  classifying *every* `OperationalError` as contention would have passed. They chain a real non-busy
  `OperationalError` now, and both kill that mutant.

⚠ **And the concurrency guards themselves could pass while starved.** Asserting only "the peer did
not finish inside the window" cannot distinguish *blocked on the lock* from *never scheduled* — a
thread starved for one second reproduces the healthy observation on the live defect. Both threaded
tests now open the peer's store and signal READY before the caller takes the lock (a `Store()` open
would itself block, so the barrier cannot sit after construction), assert that point was reached,
and only then release into the gap.

### Changed — from the three commits that landed after the 0.9.8 upload (never published)

- `cli.cmd_wrap_cancel` reports from the receipt, giving the CLI TOCTOU and partial-state parity
  with the MCP handler; `--json` carries the full receipt.
- The `wrap_cancel` tool description was de-shouted — it was the longest in the table and the only
  one in caps, while `delete_episode` carries a harsher consequence in flat prose.
- `docs/library-quickstart.md` points at the transports alongside the Python API.
- SKILL.md's stuck-wrap row no longer says `— (CLI only)`, which 0.9.8 made false the moment it
  shipped. ⚠ The published 0.9.8 sdist still carries the false row; only this tree is corrected.

## [0.9.8] — 2026-09-02

**The stuck wrap now has a way out from inside an MCP session.** Both items reported by [Alex De Groodt](https://github.com/Hurleveur) on 2026-08-04 against 0.9.6 and confirmed still open at 0.9.7. Additive: one new tool, one message rewrite. No API removals, no behaviour change to any existing call.

### Added — AM-MCP-WRAPCANCEL: `wrap_cancel` as an MCP tool

`wrap_cancel` existed as the `anneal-memory wrap-cancel` CLI subcommand and as `Store.wrap_cancelled()`, and as **neither** over MCP. So an agent that hit `WrapInProgressError` mid-session had no in-band way to resolve it: the wrap stayed open until a human opened a terminal. The reporter sat locked for three days with 31 episodes stranded behind it, while his harness advised him every prompt to run the one call that could only raise.

- Mirrors `cli.cmd_wrap_cancel`, including its fallback: a partial-state integrity failure (`StoreError` from `load_wrap_snapshot`) is **still cancellable**, because recovering from exactly that state is what the tool is for.
- Reports the cancelled token and how many episodes were released. Episodes are **not** deleted — cancelling discards only the frozen snapshot and its handshake token, and the next `prepare_wrap` picks the whole window up.
- Cancelling with no wrap open is not an error: an agent recovering from an unknown state must be able to call it blind.
- `tools/list` now advertises **17** tools (was 16); both the shipped and repo-root `tool-integrity.json` manifests are regenerated.

### Fixed — `WrapInProgressError` named a recovery path its most likely caller could not reach

The message read, verbatim, *"Finish it with validated_save_continuity, or abandon it with store.wrap_cancelled()"* — **two Python APIs**, offered to an MCP client that can call neither. The agent most likely to hit this error was the one least able to act on the instruction.

- Both halves carried the defect, not only the reported one: `validated_save_continuity` is as unreachable from MCP as `store.wrap_cancelled()` is.
- The message now names all three transports for both paths (MCP tool · CLI subcommand · Python API), from two module-level constants so a fourth site cannot drift.
- The **three sibling recovery hints** in `Store.load_wrap_snapshot`'s partial-state `StoreError`s had the identical defect and are fixed with it — a symptom-scoped fix would have left the states you most need to recover from still pointing at an unreachable method.
- A test pins the message against the real tool table, so a message naming an MCP tool that was renamed or never shipped fails the suite. Nothing pinned this string before.

### Fixed — `wrap_cancel` could clear a wrap it did not observe (found at review, same release)

The first cut of the handler read the snapshot to have something to report, then called `wrap_cancelled()` — which clears whatever is **current**. Between the two, a peer session can finish the observed wrap and start a new one, and the clear then destroys the NEW wrap while the response names the OLD token and count: the operator is told they cleaned up a corpse when they killed a live peer.

`Store.wrap_cancelled()` now returns a **`WrapCancelReceipt`** (`token`, `started_at`, `episode_ids`, `partial_state`) read inside the same transaction as the clear, and the handler reports from that. The pre-read is gone, so the window is removed rather than narrowed and the receipt cannot disagree with what was cleared. The return value is additive — existing callers that ignore it are unaffected.

> ⚠ **CORRECTION, 2026-09-03 — this paragraph was false as published.** The receipt was NOT read
> inside the clearing transaction: with `isolation_level=""` the implicit `BEGIN` precedes DML
> only, so the reads ran in autocommit and the window was **narrowed, not removed**. Verified by
> driving the race to completion. Fixed under [Unreleased] with `BEGIN IMMEDIATE`. Left in place
> rather than rewritten, because what shipped is what this section is for.

### Fixed — the partial-state path said "No wrap was in progress"

On the tool's **primary recovery case** — corrupt half-written wrap metadata — the response claimed no wrap existed, contradicting the very error that sent the operator there. It now reports that corrupt state was found and cleared. `wrap_cancelled()` works on exactly the states `load_wrap_snapshot` refuses, because it clears raw metadata and never parses it.

### Fixed — `status` now reports when the wrap started

`wrap_cancel`'s description tells the agent to check `status` first and not to cancel a wrap that began moments ago, since that is probably a live peer mid-compression rather than a corpse. `status` reported only a boolean, so the check it named could not be performed — advice pointing at a surface that cannot answer it, which is this release's own defect class.

### Fixed — a fourth recovery hint that named no reachable path

`load_wrap_snapshot`'s "decoded to an unexpected shape" branch (reached by valid JSON of the wrong type, e.g. `{}`) was the one integrity error still offering no way to clear the state. A test now asserts the property across **all** of them, rather than the cases that happened to be noticed.

### Known limitation — cancellation is not yet CAS-guarded

`wrap_cancel` still clears unconditionally: it cannot refuse because the wrap belongs to someone else, since it has no owner to compare against. The description warns, `status` now gives the start time to judge by, and the receipt reports truthfully — but prompt text is not a concurrency guard. The real fix is wrap-lock ownership (owner / PID / expiry), which was reported alongside these items and is deliberately **not** in this patch release: it interacts with the single-writer invariant the frozen token exists to protect, and deserves its own change rather than being bolted on beside four others.

### Also in this release — the last two surfaces of AM-LEVELCAP

⚠ **0.9.8 is not only the two items above.** Two commits sat on `main` after the `0.9.7` tag and ship here:

- **The generated wrap instructions taught a cap the library had removed** — at the moment of use, which is the worst place for a stale instruction to live.
- **The adopter-facing docs taught it too** — the last surface of that class.

Both are the same shape as everything else in this release: a description that disagreed with correct code.

### Notes

- Every fix here is mutation-verified (22 mutants, 22 killed). One of the new tests was itself defective and mutation caught it: `"wrap_cancel" in msg` passes on a message that names only `store.wrap_cancelled()`, so the assertion was a proxy that could not fail on the defect under repair.
- Levain 0.4.2 requires this release: its `[wrap blocked]` hook advice names the `wrap_cancel` MCP tool.


## [0.9.7] — 2026-08-14

**A two-part correctness fix to the graduation ceiling, plus the previously-unreleased salience-prefix fix.** No API removals; one new export (`MIN_PROVEN_LEVEL`). Adopters at 2x/3x see NO behaviour change — every fix here widens what the library ACCEPTS.

### Fixed — AM-LEVELCAP: a pattern at 4x or higher was silently invisible, and could not crystallize out

`_GRADUATION_RE` was scoped to `([23])x` and `CrystalStore._validate_level` gated on `level in (2, 3)`. Together those two ceilings put a well-earned pattern in a trap with no exit: **too high for graduation validation to see, and too high to crystallize OUT.**

- **The graduation half was SILENT, which is what made it dangerous.** A 4x+ line matched no branch at all — not validated, not demoted, not skipped, not counted. Nothing in `GraduationResult` could tell a caller the line had been seen and ignored. Because Hebbian co-citation is extracted *inside* the graduation path, those lines also formed **no associations**, so an affected store's association graph could only decay.
- **Found via an AM-LINKGATE warning** (`"no graduation offered a co-citation pair, so 0 Hebbian links formed"`) on a real store whose four co-citing pattern lines all sat at 4x/6x/7x/10x. The warning was accurate about the symptom and structurally unable to name the cause.
- **Measured on that store**, same text, same episodes, only the regex changed: `validated` 1 → 7, `direct_co_citations` 0 → 4, session pairs 0 → 6, and the real write path formed **6 associations where it had formed 0**.
- **Both halves ship together, deliberately.** Lifting only the graduation cap makes a 4x line legal and linkable in the working set while still denying it an exit — converting a silent-drop bug into an unbounded always-loaded working set, the exact failure the crystal store exists to prevent.
- **The floor is unchanged**: 1x is a developing pattern and belongs in the working set, not the deep store. `([2-9]|[1-9][0-9]+)` and `MIN_PROVEN_LEVEL = 2` both still exclude it.
  > ⚠ **CORRECTION, 2026-09-04 — this line shipped asserting the property it names, using the regex that BROKE it.** As published it read `([2-9]|\d{2,})`, and `\d{2,}` matches a zero-padded level: `| 01x` parsed as a validated graduation at `int("01") == 1`, so the deliberate 1x exclusion this sentence claims was bypassed by a leading zero. Fixed in 0.9.8 (`([2-9]|[1-9][0-9]+)`, parametrized regressions added); the text is corrected here rather than rewritten, because what shipped is what this section is for.
- **Why a ceiling was wrong here at all:** `crystallize()` documents raising level *"monotonically (never lowers it — a pattern's earned high-water mark holds)"*, and a high-water mark that saturates at 3 is not a high-water mark. Level is the **strength** axis (how many times lived experience re-earned the pattern); `last_activated_on` is the **recency** axis. Capping strength collapses a two-axis model to one.
- **Who this affected:** any consumer whose methodology counts past 3x. A consumer following the shipped 1x→2x→3x→crystallize lifecycle never produced an affected line, which is why this survived to 0.9.6 unnoticed.
- `VALID_LEVELS` is **retained as a public compat export** and is no longer the gate; it now only names the two levels at which a pattern typically first crystallizes. The CLI's `choices=VALID_LEVELS` becomes a `_proven_level` argparse type, since the valid set is open-ended.

### Fixed — the FlowScript salience prefix `!!!` made a pattern vanish (previously unreleased)

Landed on `main` as `fef6af0` and never published. `_NAMED_PATTERN_RE` offered `!!|!|?|✓|*` with **no `!!!` branch**, so a `!!!`-prefixed line did not parse to a wrong name — it did not parse AT ALL, and the pattern was invisible to `extract_pattern_names` and every consumer of the `## Patterns` section. Now **any run of `!` is a salience prefix**, so `!!!!` works too.

### Notes

- `MIN_PROVEN_LEVEL` added to the public API.
- Both fixes are pinned by mutation-verified tests. The suite was green **before and after** the level-cap fix (nothing pinned the ceiling), which is itself why the new tests assert the property — 2..27 including two-digit levels — rather than the one reported case.
  > ⚠ **2026-09-04 — the mutation measurement behind this line was never re-run**, and Diogenes carried it twice on file-text-unchanged, which his own rule forbids a third time. The historical half (what the suite did on 2026-08-14) is not re-runnable. The half that matters IS checkable and is now named rather than asserted: the ceiling is pinned by `TestTeacherCoversReaderRange::test_delivered_instructions_show_a_level_above_the_cap` and, since 2026-09-04, by `test_skill_does_not_teach_a_terminating_graduation_ladder` for the agent-facing doc that was pinned by nothing. An unverifiable claim replaced by a named test a reader can run.


## [0.9.6] — 2026-06-30

**The first public PyPI release of the 0.9.x line.** Releases `0.9.0`–`0.9.5` lived on `main` only — `0.9.0` (Slice B) shipped in SHADOW MODE and the rest rode the editable install; none were ever tagged or uploaded to PyPI (latest published was `0.8.5`). They collapse into this release. The version was bumped from the `main` label `0.9.5` to `0.9.6` because new public surface area (the `anneal_memory.sessions` module + API, AM-CONSOLIDATE-EFFERENT and AM-WRAP-GENERATED) landed after the `0.9.5` label was set, so the released artifact gets its own unambiguous number.

This release is intentionally **decoupled from Slice C** (graph-consuming recall, gated on the §9.2 replay-harness oracle): Slice B's pattern-association graph (`pattern_associations.py`) ships in SHADOW MODE — additive `CREATE IF NOT EXISTS` tables, zero existing-DB impact, and **nothing reads the graph for recall**, so it is inert until Slice C wires a graph-consuming channel in a later release. Adopters on `0.8.5` upgrading to `0.9.6` are surfaced the AM-WRAP-GENERATED migration entry. It is keyed at `0.9.6` — the first public version it ships in — rather than its `0.9.5` code-landing label (which was never published), so it also reaches a local `0.9.5`-acked operator upgrading to `0.9.6` (a `0.9.5` ack marker does not record which `0.9.5` build it saw).

### Added — AM-CONSOLIDATE-EFFERENT (spore-194): a structural single-consolidator invariant for parallel sessions

When N agent sessions run in parallel over one store, anneal already prevents two consolidates from both COMMITTING (the save-side `wrap_token` CAS under `continuity_lock`), but does not prevent N *sequential* consolidates from independently recomposing the shared felt/identity continuity layer from N narrow contexts — the "recency trap" (no corruption, but identity memory thrashes). This adds the authorization layer above corruption-prevention: capture (episodic append) is AFFERENT (ungated, parallel-safe); CONSOLIDATE is EFFERENT (mutates shared identity state) → gated by human authority, structurally, default-absent.

- **New `anneal_memory.sessions` module** — a SIDECAR (not DB) coordination layer extending the lock-sidecar idiom: a TTL'd heartbeat session registry (`<continuity>.sessions/`) + a single consolidate baton (`<continuity>.baton`). Public API: `register_session` / `heartbeat` / `close_session` / `live_sessions` / `claim_baton` / `release_baton` / `baton_holder` / `holds_baton` / `consolidate_authorized`. Keeping coordination state OUT of the SQLite store preserves the single-process/single-writer DB invariant — this layer enforces ONE consolidator; it does not make concurrent DB writes safe.
- **The invariant** (`consolidate_authorized`): a consolidate proceeds iff (sole live session) OR (this session holds the baton); else AUTO-DOWNGRADE to capture-only. A claimed baton OUTRANKS the TTL liveness inference — an idle-but-alive baton-holder that is TTL-reaped does NOT silently cede authority to a parallel lane reading itself "sole" (it downgrades with a distinct `downgraded-stale-baton-holder` reason). `sole-live-session → auto-authorized` means a single-session operator needs ZERO change and never sees the gate.
- **`prepare_wrap(store, *, session_id=None)` — OPT-IN.** The gate engages only when a caller passes `session_id`; every existing caller and single-session adopter is byte-identical (the registry is never consulted, no sidecar created). When engaged and unauthorized it returns the new `status="downgraded"` (`PrepareWrapResult.status` Literal widened `empty|ready` → `empty|ready|downgraded`) leaving the store UNTOUCHED — placed before AM-PREPARE-GUARD and `wrap_started`, so a downgrade never raises, never calls `wrap_cancelled`, and cannot clear another session's in-flight wrap. A consolidate-efferent caller MUST round-trip the returned `wrap_token` to `validated_save_continuity` (the gate throttles WHO starts; the token CAS makes the SAVE safe under a mid-flight baton reclaim — a tokenless save CASes against the current snapshot).
- **New `felt_currency(store) -> FeltCurrency`** — the seal-watermark read: `sealed_at` (last completed consolidate) / `episodes_since_seal` (post-consolidate drift) / `is_current` / `wrap_in_progress`. Surfaces the per-consolidate seal the wrap lifecycle already records, so a stale felt layer (work captured AFTER the day's consolidate) is verifiable, not invisible — no new DB column.
- **Fail-closed.** An unreadable/corrupt FRESH sidecar file is authorization-relevant UNKNOWN (not absent) → `consolidate_authorized` returns `downgraded-registry-error` rather than under-counting a live peer into a false sole-grant (an ABSENT file/dir still reads as empty/unheld — the no-data≠no-event distinction at the collector). SINGLE-MACHINE / local-FS assumption (wall-clock TTL over sidecar mtimes + `os.replace` atomicity); the baton is the structural mitigation for the one wall-clock edge (a forward clock jump > TTL).
- Full 4-layer apparatus: L1 + L2 caught the idle-baton-holder hole (fixed — baton outranks TTL); L3 cross-substrate — **codex (non-replaceable)** caught the CAS-is-hard-only-with-token-round-trip semantic (docstring corrected; the root `wrap_started` cross-connection hardening deferred to a follow-on) + the fail-closed gap + a real `__all__`/import bug; **complement** caught the `session_id=""` API leak; **nemotron**'s structural HIGH/MED claims were refuted against ground truth (don't-average). L4 live end-to-end of the recency-trap journey passes. 38 new tests; full suite green; mypy clean.

### Added — AM-SPORE-CAS: `expect_disposition` optimistic compare-and-set on `SporeStore.ascend`

`ascend` gained an optional `expect_disposition: str | None | _Unset = _UNSET` — the same optimistic CAS `update` already carries, now on the upward-resolve path. A host that enforces a disposition-aware policy in a SEPARATE, lock-free step (e.g. Levain's "a Keep note can't ascend" guard reads the disposition via `get`, then calls `ascend`) passes the raw value it saw; the CAS — checked INSIDE `ascend`'s own transaction (after `_require_open`, before kind-validation + `_resolve`) — aborts with `SporeError("disposition changed since read …")` if a concurrent (cross-process) writer changed it in that read→resolve window, closing the TOCTOU a separate-transaction guard otherwise has. `None` = expect a key-free loop; a string = expect that exact tag. Additive + backward-compatible: omitted (`_UNSET`) skips the CAS, so existing callers are byte-identical. Blind, like every disposition op here — a raw value compare, never an interpretation of the tag. (Surfaced by Levain's KEEP-NOTE LIFECYCLE cross-substrate review: the note-ascend guard's read and `store.ascend` were separate transactions, so a confirmed `loop→note` flip between them could slip a now-note past the guard. Levain's `_apply_spore_verb` now threads the guard-read disposition through this CAS.)

### Added — AM-SPORE-CAS-DESCEND (0.9.5): `expect_disposition` CAS on `SporeStore.descend`

`descend` gained the same optional `expect_disposition: str | None | _Unset = _UNSET` — completing the CAS family across all three disposition-dependent resolve/update verbs (`update` 0.9.1, `ascend` 0.9.4, `descend` 0.9.5). The motivating window is the *downward* mirror of ascend's: a control surface chooses a descend's RESOLVE FACE — Keep "remove" vs Tray "dismiss" vs loop "compost" — off a RENDERED disposition SNAPSHOT, then resolves after a human confirm. Unlike ascend (which reads the disposition server-side for its own `is_note` gate), `descend` has no server-side disposition gate, so the snapshot the FACE was chosen against is the only guard; the caller passes that snapshot and the CAS — checked INSIDE `descend`'s transaction (after `_require_open`, before kind-validation + `_resolve`) — aborts with `SporeError("disposition changed since read …")` if a concurrent writer re-routed the spore in the render→confirm→resolve window, so a now-live loop is not composted under a "remove this note" intent. `None` = expect a key-free loop; a string = expect that exact tag; omitted (`_UNSET`) skips the CAS (byte-identical for existing callers — e.g. a single-flock-atomic CLI). Blind raw-value compare, like the sibling sites. (Surfaced by Levain's spore-170 TUI write-parity review — codex L3 HIGH; fixed under spore-173. Levain's `_apply_spore_verb` descend branch + `_apply_spore_update` tier path now thread the client snapshot; the tier path rides `update`'s existing `expect_disposition`, so it needed no anneal change.)

### Added — AM-RECALL-IDF: corpus-IDF recall weighting + a √N distinctiveness anchor (the precision fix) + per-pattern `source` provenance

`retrieve_relevant`'s keyword weight was a corpus-BLIND length/punctuation proxy (`_keyword_weight`): a term in 30% of the episode corpus (a domain stopword like `work`/`commit`/`project`) scored the same as a genuinely rare term, so any prompt with a couple of process words floated whatever pattern was grounded in an episode it incidentally brushed — the promiscuous-recall failure measured on flow's receipt corpus (a fixed ~6-pattern set surfacing on nearly every prompt, including non-cognitive ones). Replaced on the Store-aware path with a real inverse-document-frequency weight, plus a structural anchor so common-word accumulation can't substitute for a distinctive match.

- **`_idf_weight(df, n) = max(IDF_FLOOR, log((n+1)/(df+1)) / log(n+1))`** — document frequency from the EXACT, uncapped `RecallResult.total_matching` captured in the SAME candidate-fetch calls (zero extra query). Engages only at `corpus_n >= IDF_MIN_CORPUS` (50); below that, and on the Store-free `retrieve_patterns` path, the length-proxy is kept unchanged — so every small-corpus / test / pre-IDF path is byte-identical (the `retrieve_patterns` parity contract holds). `df` is clamped to `corpus_n` (the two counts are separate `recall()`s, not one snapshot; a prune race that would yield `df > n` floors the term instead of going negative — caught by the L3 cross-substrate review).
- **The IDF regime has its own precision bar** `IDF_SCORE_THRESHOLD` (calibrated on flow's real receipt corpus) — separate from the proxy `SCORE_THRESHOLD` because the IDF weight band is lower; selected per-call and threaded through every tier (episodes, keyword-patterns, associative reach) so weights and bar always share one scale.
- **The distinctiveness anchor** `IDF_ANCHOR_WEIGHT` (0.5 on the normalized scale ⟺ df ≤ √N, the geometric-mean document frequency — corpus-size-RELATIVE, needs no per-regime re-calibration): in the IDF regime an item surfaces only if it MATCHED at least one keyword at/above it. This is the STRUCTURAL guard (`structural_invariants_beat_discipline`) against a long process-word-only prompt re-leaking via floor accumulation; the associative tier inherits it through its anchor-gated seeds.
- **`RelevantPattern` gains `source: str = "keyword"`** ∈ `{keyword, evidence_edge, graph_hop}` — the per-pattern provenance a receipt / baseline-isolation consumer needs (keyword = the pattern's own text matched; evidence_edge = a directly keyword-matched evidence episode; graph_hop = reached via one episode-Hebbian hop). Additive (the default keeps old constructors + adopter mocks valid); auto-surfaced in `crystal recall --json` (`asdict`); tie-broken toward the higher-confidence `evidence_edge` on equal reach.
- **⚠ `IDF_SCORE_THRESHOLD` / `IDF_MIN_CORPUS` are flow-CALIBRATED defaults** (a conceptual/partnership corpus regime — much repeated abstract vocabulary). An adopter on an entity-dense regime should re-sweep them against their own receipt corpus; the √N anchor does not drift. Per-call override, a distribution-relative bar, and a single-snapshot stats read are deferred enhancements.

### Added — AM-CONTLOCK: a shared cross-process continuity lock (`continuity_lock`)

The continuity file is written by anneal's own consolidate (`validated_save_continuity`) AND, in a complementary harness, by an external editor in **another process** (e.g. Levain v2's governed Class-A `State` write). A threading lock inside either process is blind to the other, so a wrap landing between the external editor's read and its `os.replace` silently clobbers it — or is clobbered. This is the shared advisory lock that closes that window — the same proven idiom `SporeStore`/`CrystalStore` already use for their JSON stores, extended to the continuity write.

- New public `continuity_lock(continuity_path)` context manager + thin `Store.continuity_lock()` convenience. Exclusive `fcntl.flock` on a sibling `<continuity_path>.lock` (so `memory.continuity.md` → `memory.continuity.md.lock`); auto-released when the fd closes or the process dies (a crashed holder can never strand it); POSIX-only, degrading to a no-op on non-POSIX / lock-less filesystems (atomic `os.replace` still protects a single writer there). NOT reentrant.
- `validated_save_continuity` now takes the lock around its Phase-3 externalization (the continuity + meta renames) — the physical race point. It deliberately does **not** span `prepare_wrap`→save (un-lockable across two invocations; the wrap-token CAS + arrow-of-time own that semantic window). The bare `Store.save_continuity` takes the same lock, so the invariant "every continuity-file writer holds the lock" holds for both paths.
- **Protocol for external editors:** the lock file is exactly the continuity path + `.lock`; take `LOCK_EX` across the entire read→modify→write. An adopter that depends on `anneal-memory` should `from anneal_memory import continuity_lock` rather than re-implement the idiom, so the lock-path derivation lives in one place and cannot drift. (Surfaced by Levain Slice 2b-i, whose interim `_commit` CAS fails *safe* but leaves a sub-`os.replace` race that only a shared lock closes airtight.)

### Fixed — concurrent-save tmp collision (the canonical pipeline's Phase-1 tmp path)

- The 2PC pipeline's Phase-1 continuity/meta tmp sidecars were named with the bare 12-char wrap-token prefix — deterministic, so two concurrent `validated_save_continuity` calls sharing one wrap snapshot wrote the SAME tmp path; since the tmp write precedes the wrap-token CAS and sits outside the new Phase-3 lock, the loser's bytes could be renamed under the winner's committed DB row (silent file/DB divergence). The earlier 10.5c.5 fix used a per-call uuid (unique) but the later "Fix #19" pairing change traded that away for the bare token (paired but no longer unique), re-opening the race. The tmp suffix is now a **`<token12>-<uuid8>` pair id**: the `<uuid8>` restores per-attempt uniqueness (each save renames its own tmp) and the `<token12>` prefix preserves both the continuity↔meta recovery pairing and the active-wrap orphan filter (which matches on the prefix). Caught by the L3 (cross-substrate) review of the AM-CONTLOCK change.

> Pending: MCP crystal **lifecycle** tools (`crystallize` / `get` / `list` over MCP) for full CLI symmetry — deferred, because crystallizing OUT is a WRITE surface that pulls in the AM-CRYSTAL-OPTIN + decision-channel governance and is the wrong shape for a single MCP verb (the READ surface — recall + index — shipped in 0.8.2). AM-CHIPSCHEMA stays deferred to the Levain v2 reload (it composes with the held AM-ATTENTIONZONE). See `projects/anneal_memory/next.md`.

## [0.9.0] — 2026-06-12

The **AM-LINKGATE-DECAY Slice B** release — the *cortical* (pattern-level) associative graph, built in **SHADOW MODE**. The sibling of the episode-level Hebbian layer one tier up: where that layer links EPISODES (volatile ids, co-CITATION at graduation, per-WRAP decay), this links graduated PATTERNS by their stable NAMES, strengthened on co-RETRIEVAL, decayed on calendar-DISUSE. Drive the associative layer by **USE + PROVENANCE**, not by sparse graduation-events + regime-variant wrap-count. Nothing READS the graph for recall yet — a producer logs co-surface events, a drain strengthens the graph at wrap time, telemetry observes it; recall stays graph-independent so an echo-chamber structurally cannot form. Graph-consuming recall (Slice C) is future and gated on a validation oracle.

### Added — the pattern-association graph (`pattern_associations.py`)

- Three new tables (additive via `CREATE IF NOT EXISTS`, zero existing-DB impact): `pattern_associations` (`CHECK (name_a < name_b)` canonical PK; effective strength via lazy calendar decay; an ACT-R fan-effect `direction` affordance column), `pattern_aliases` (rename + homonym generation), `processed_co_surface_events` (idempotency backstop).
- **Formation**: weak (~0.3) co-graduation seeding — recall-INDEPENDENT, the exploration / selection-bias channel keyword recall is blind to. Fires automatically POST-COMMIT in the wrap pipeline (a separate transaction, NOT inside the wrap's DB batch, so a seeding fault can never roll back the episode-Hebbian DML).
- **Strengthening**: the idempotent co-surface drain — `event_id` dedup (within-batch AND cross-drain), per-SESSION burst-damp (`log1p`), provenance-gated reinforcement (graph-mediated co-surfaces reinforce at 0 — the structural echo-chamber guard that exists in Slice B and binds in Slice C).
- **Decay**: lazy calendar decay (`effective = stored · decay^days_since_last_decay`), materialized on touch, regime-INVARIANT (no per-wrap sweep). Separate retrieval threshold (0.2 → goes silent) from GC threshold (0.03 → deleted) + homeostatic per-node-outgoing-budget normalization (single-pass, deterministic — the Matthew/concentration fix).
- **Lifecycle**: rename as a first-class alias (carries earned edges, preserving `first_linked_at`); the **homonym guard** — composting/severing a concept deletes its edges and bumps its generation so a future pattern re-using the NAME starts clean (`semantic_homonym_edge_contamination` structurally prevented).
- All logical-clock-threaded (`today`, never wall-clock inside the mechanics; decay floors at 0 days — the spore-081 discipline); the Store-wrapper date default is the LOCAL wrap clock, matching `validated_save_continuity`.

### Added — public API + CLI

- New `Store` methods: `seed_pattern_co_graduation`, `drain_co_surface_events`, `get_pattern_associations`, `pattern_association_stats`, `rename_pattern_association`, `sever_pattern_concept`, `gc_pattern_associations` (all `read_only`-rejecting + `_defer_commit`-aware). New `PatternAssociationPair` / `PatternAssociationStats` types. `GraduationResult.graduated_names` (the co-activation set, derived at the validated site).
- New CLI subcommand `anneal pattern-associations` (`--stats` graph health incl. the echo-chamber `concentration` canary; `--name` lists incident edges by effective strength). Shadow-mode telemetry surface.

### Fixed — AM-STATUS-HARDEN (spore-084)

- `Store.status()` did an unguarded `continuity_path.read_text(encoding="utf-8")` — a corrupt / non-UTF8 continuity (or a delete/permission race after the `exists()` check) faulted `status()` ITSELF with `UnicodeDecodeError`, breaking every `status()` consumer (health surfaces, dashboards). The read is now guarded; on failure `continuity_chars` degrades to `None` (already its value when the file is absent) instead of crashing the whole status call.

### Apparatus

Full 4-layer. L2 caught a rename provenance-corruption bug; **L3 codex (non-replaceable) caught two HIGH** — best-effort seeding rolling back the wrap's Hebbian DML inside the batch, and a producer-write vs spool-rotation race — both fixed (post-commit seeding; deferred-unlink rotation) with regression tests; plus the logical-clock-at-the-wrapper-default and per-drain burst-damp findings. kimi caught within-batch event_id dedup. L4 verified the assembled pipeline end-to-end (11/11) including the load-bearing shadow invariant (a recall-hook run leaves the pattern graph untouched). 34 new library tests (1502 total), mypy clean. The flow-side producer (recall hook spool) + drain (`anneal_dualwrite`) + validation oracle (`pattern_graph_oracle.py`) live in the flow harness, not the library (harness-neutral by design).

## [0.8.5] — 2026-06-12

The **AM-PROVENANCE** release (Slice A of the AM-LINKGATE-DECAY arc — the *grounding* half). A mature top-tier pattern can now record WHY it earned its level without being nagged to retire it every wrap. A 3x/2x Proven carried forward (re-stamped today, no fresh citation) is HELD by the v0.4.6/v0.5.0 carryforward machinery but then trips the assisted "graduate OUT or retire" `UserWarning` on EVERY wrap — a cry-wolf for a healthy stable pattern whose domain is low-variance (an ops entity wrapping nightly on near-identical telemetry — e.g. a stable email-triage rule — hit this every night). The escape it lacked: a way to stay grounded WITHOUT either re-citing near-identical evidence (which trips the cross-session-overlap "citation-pumping" gate) or going bare (no audit of why it's Nx).

### Added — the `[provenance: id, id]` marker

- An INERT grounding-audit marker: the founding episode ids that ORIGINALLY earned a pattern its level, frozen for audit after those episodes consolidate out of the live citation window. It is ignored by graduation validation, the cross-session-overlap immune gate, AND Hebbian co-citation (all key on `[evidence:]`) — so it forms no link, advances no `last_seen_at`, and trips no overlap check. Its only effect: a carried-forward pattern carrying provenance is EXCLUDED from the graduate-OUT notice (deliberately grounded, not stuck). It silences the NOTICE only — it does NOT override the warmth/level hold gate, so a cold provenance pattern still ages out (provenance is not immortality). `cited` is unaffected, so AM-WARN's dead-namespace alarm is neither masked nor fabricated.
- Threaded through all three carryforward paths (bare / cited / shared history-decision) and surfaced in the `carried_forward` result payload (`provenance: bool`). The graduate-OUT notice now filters `not provenance` and was reworded — the prior text claimed "ungrounded citation" even for bare carries that never had one — to name provenance as the actionable fix. `prepare_wrap` guidance teaches the marker, scoped to the low-variance-regime case, with explicit mutual-exclusivity ("provenance REPLACES evidence — never both on a line").

### Added — malformed tag-order guard (silent-data-loss class)

- A today-dated 2x/3x marker whose `[evidence:]` tag sits in its TAIL non-adjacent to the marker (e.g. `name | 3x (date) [provenance: x] [evidence: y]`) would route to the bare path and SILENTLY drop the live evidence (no validation, no link, no recency, no AM-WARN). Now flagged with a loud `UserWarning` and left UNCHANGED (non-destructive — fix the order next wrap). Tail-scoped, so a legitimate malformed multi-marker line whose evidence belongs to an EARLIER marker still sunsets normally.

### Apparatus

Full 4-layer. L1 caught a ReDoS in the new regex (adopted the `_CONTRADICTS_RE` non-backtracking idiom: 1100ms→0.1ms on a 32k-space unclosed marker), the cited path not threading provenance, and a guidance gap. L2 (immune-semantics) verified inertness is complete and the masking/fabrication hazards both respected — no HIGH. L3 (codex + complement + kimi) CONVERGED: the tag-order silent-drop needs a loud code guard, NOT a hardening of the load-bearing `_BARE_GRADUATION_RE` — implemented as the tail-scoped malformed guard (a too-broad first cut surfaced + fixed a real multi-marker regression). L4 reproduced the live scenario that motivated the slice end-to-end (bare nags → provenance silent → held + silent wrap-over-wrap). 1468 tests pass, mypy clean.

## [0.8.4] — 2026-06-12

Determinism fix for the AM-PRESERVE warm-preservation gate. `Store.upsert_pattern_history` wrote `last_seen_at` from wall-clock `datetime.now()`, ignoring the pipeline's `today`. The cross-session preservation carve-out (`_is_warm`: `today − last_seen_at`) therefore only held when `today` == wall-clock; under a deterministic/backdated run (the reason the `today` kwarg exists) the wall-clock baseline sat in the *future* of `today` → negative days → the warm carve-out could never fire → a warm-at-peak load-bearing antibody eroded one level per wrap. The same latent off-by-one existed in the production local/UTC evening-skew window (the pipeline's `today` is local `date.today()` while wall-clock UTC is already the next day).

### Fixed — `last_seen_at` anchored to the pipeline clock

- `upsert_pattern_history` gained a keyword-only `seen_at` (the pipeline's `today`); the canonical save pipeline passes it. `last_seen_at` is anchored to that logical date (midnight ISO-Z), coherent with the warmth gate in every case (production, evening-skew, and deterministic/backdated). The time component is not load-bearing — `_days_between` reads the date, the lexicographic recency clamp stays chronological, and precise write-time lives in the hash-chained audit trail. A full ISO-Z `seen_at` is normalized to its date; a malformed value degrades to wall-clock rather than storing an invalid timestamp.
- This makes the `today` kwarg's deterministic-dating contract actually hold for the warm-preservation gate — previously only the per-wrap dating and saved-line dates honored it.

### Apparatus

Full 4-layer on the pipeline change. L1 + codex L3 converged on a local-vs-UTC guard subtlety in the first cut → resolved by always-anchoring to the logical date (eliminating the dual-clock comparison) plus `[:10]` normalization + date validation. New `TestUpsertPatternHistorySeenAt` pins all branches; the previously-red end-to-end `TestWarmRewordedPreservationEndToEnd` (the only test exercising warm-preservation through the real pipeline with deterministic dates) is now green. 1463 tests pass, mypy clean.

## [0.8.3] — 2026-06-12

The **AM-LINKGATE** release: the immune system now surfaces the dominant Hebbian under-wiring habit. A graduation that cites a SINGLE episode validates the pattern but forms NO co-citation link — a direct link forms only between episodes co-cited in one evidence tag — so a single-id habit lets the association graph decay wrap after wrap until associative recall goes dark, and it never errors (the silent failure that collapsed a real graph 106 → 11 links across ~39 of 53 wraps before it was caught). This release adds a third immune signal plus corrected co-citation guidance in `prepare_wrap`, framed as a discipline reminder — not a structural defect — with an explicit no-padding carve-out.

### Added — AM-WARN Signal C (AM-LINKGATE)

- A third AM-WARN condition: when a wrap's graduations VALIDATE and their citations RESOLVE, but **no graduation offered a co-citation pair** on a multi-episode wrap (`len(episodes) >= 2`), 0 Hebbian links form and the graph only decays — the immune system now nudges the agent to co-cite 2+ episodes per graduating pattern. Unlike the structural, false-positive-free Signals A (citations resolve to nothing — dead namespace) and B (pairs available but the write path formed nothing), **Signal C is a discipline reminder, not a proven defect**: a graduation with a single genuinely-relevant episode is a benign cause, so the message carves it out and must NOT push toward padding with unrelated ids. v0.4.2 deliberately excused single-citation as "nothing to co-cite = healthy"; that excusal hid the habit. Return shape is unchanged — only the set of conditions that populate `association_warning` expanded.

### Changed — `prepare_wrap` co-citation guidance

- The PRIMARY pattern-line example and the temporal-graduation examples now show **2+ co-cited ids** (`[evidence: <id1>, <id2> ...]`) — agents copy the first example they see, and the single-id examples taught the under-wiring. The "For 2x/3x" line now makes the **evidence tag** the requirement (not a particular id count) and names co-citation as the link-forming mechanism, with the single-id case allowed only when one episode genuinely applies (no padding). The "wires nothing" claim is qualified: a lone single-id graduation wires no DIRECT link, while two single-id lines can still form a weaker cross-line SESSION pair.
- Removed the **unfollowable "re-cite an existing pair to strengthen every wrap" guidance**: wrapped episodes leave the current-wrap episode window, so a historical re-citation dead-ids. Strengthening existing links against decay (a use-driven counterforce) is a separate, unbuilt arc — the instructions now say so explicitly rather than teaching a path that cannot work through a wrap.

### Apparatus

Full 4-layer on the immune-system change (it caught real flaws in this exact code in the prior pass). L1 (session-code-review) verified the C-vs-B mutual exclusion (Signal C's `not cocitation_available` guard vs Signal B's `cocitation_available`), the false-positive guards (1x-only / single-episode wraps stay silent), and message accuracy on mixed validated/demoted wraps — and caught a real out-of-scope test fixture that the new Signal C began nudging (corrected to co-cite). **codex L3 (non-replaceable)** confirmed A/B-vs-C coherence, tested that a mixed wrap produced no false warning, and caught two instruction-text precision LOWs (the "REQUIRED" line conflated the tag with a 2-id cardinality → could teach padding; "a single episode wires nothing" was too absolute against the cross-line session-pair path) — both fixed. **L4** drove a live wrap end-to-end confirming the corrected instructions render to adopters, Signal C fires as a reminder with the carve-out, and a healthy co-citation forms a link silently. A new boundary test locks the C-vs-B case (two single-id lines forming a session pair → real link → silent). NB: Signal C addresses under-wiring DURING graduations; decay BETWEEN sparse graduations (links form only on graduation, decay runs every wrap) is a separate arc — a use-driven strengthening counterforce — tracked for a future release. 1458 tests pass (1 pre-existing unrelated red), mypy clean.

## [0.8.2] — 2026-06-08

The **MCP crystal-recall parity** release: the crystallized-pattern tier is now reachable over MCP. Two net-new read-only MCP tools give MCP-in-conversation adopters the AM-CRYSTAL-RECALL backend that library consumers got in 0.8.0 and CLI / subprocess adopters got in 0.8.1 — closing the last transport gap. The MCP server previously had **no** crystal tool at all (its `recall` tool is episodic), so this is net-new, not a backend swap.

### Added — `crystal_recall` + `crystal_index` MCP tools

- **`crystal_recall {query, max_patterns?, associative?}`** — on-demand recall of crystallized patterns relevant to a free-text query. **Associative (Hebbian) by default:** a pattern grounded in an episode the query matched surfaces even with zero query-keyword overlap (the keyword-orthogonal miss); `associative: false` forces the pre-0.8.0 keyword-only path. Reuses the server's already-open episodic store for the association graph — a read-only *access pattern* over the server's normal handle (`retrieve_relevant` only reads), so no second handle, unlike the CLI subprocess's separate `Store(read_only=True)`. **Fail-closed** on a corrupt crystal store (an error result); an episodic-graph fault **degrades quietly** to keyword-only with a logged stderr breadcrumb (the JSON-RPC stdout channel stays pristine). Precision-biased — a thin query (< `MIN_KEYWORDS` distinctive keywords) returns a disambiguating "query too thin" message rather than masquerading as an empty corpus.
- **`crystal_index {}`** — the always-on name + one-clause menu of the live crystal corpus, so an MCP adopter isn't blind to its own crystallized wisdom (the bodies fill on cue via `crystal_recall`). Deliberately thin (name + clause only — no level/activation/id, which would re-create the attention-doesn't-scale problem the crystal tier exists to cure). Sorted by name.
- Both are **READ** tools. The **write** surface (crystallize / get / list over MCP) stays deferred — crystallizing OUT pulls in the AM-CRYSTAL-OPTIN + decision-channel governance. `tools/list` now advertises **16** tools (was 14); the shipped + repo-root `tool-integrity.json` manifests are regenerated.

### Apparatus

Full 4-layer. L1 + L2 (MCP-transport lens) converged on a strict-bool footgun (a JSON-stringy `"false"` would silently stay associative) → an explicit `isinstance(bool)` guard mirroring the sibling `allow_shrink` / `top_of_mind` MCP flags; L2 also caught the empty-vs-thin-query retry-signal ambiguity (now disambiguated for the LLM consumer). **codex L3 (non-replaceable)** verified the runtime-API signatures, the read-write-handle reuse as concurrency-safe (single-threaded server + WAL; the CLI's read-only open is *not* a correctness requirement here), and the exception-routing namespaces as disjoint + complete — its one finding (a non-string `query` slipping a bare-truthy check) hardened to an `isinstance(str)` guard. complement L3 added a `crystal_index` fail-closed test; kimi's two speculative HIGHs were verified-rejected against the actual code (lazy `CrystalStore.__init__` does no I/O; the dispatch's catch-all `except Exception → is_error` means no handler exception crashes the server). **L4** drove the real `anneal-memory serve` over stdio end-to-end (initialize → tools/list → the associative cure firing through the live JSON-RPC server, the keyword/associative routing fork, validation, fail-closed). 1456 tests, mypy + ruff clean.

## [0.8.1] — 2026-06-08

The **CLI associative parity** release (the fast-follow to 0.8.0's backend): `crystal recall` now uses the associative (Hebbian) backend by default, so the constellation hub and CLI-pip adopters get AM-CRYSTAL-RECALL with no wrapper change — and two read-path error boundaries were hardened so a corrupt store degrades cleanly instead of crashing.

### Changed — `crystal recall` defaults to associative (Hebbian) recall

`anneal-memory crystal recall <query>` previously called keyword-only `retrieve_patterns` (no episodic store). It now routes to `retrieve_relevant(..., max_episodes=0, associative=True)` against the episodic db beside the crystal store, opened **read-only** (`Store(read_only=True)`, so a subprocess harness firing per-prompt can't contend with a concurrent single-writer wrap) — the same associative backend library consumers got in 0.8.0. A pattern grounded in an episode the query matched now surfaces even with zero query-keyword overlap. The `--json` field shape is unchanged (`[{name, level, explanation, tags, activation, score}]`); a subprocess wrapper (e.g. the constellation hub's codex-exec recall) gets the backend with **no invocation change**. Results are ordered keyword-matches first, then associative reaches (a keyword hit on a pattern's own text outranks an evidence-mediated reach, so the list is not strictly global-score-descending).

When no episodic db is resolvable (a crystal-only deployment) it **auto-degrades** to keyword-only `retrieve_patterns` — quietly, since that is an expected configuration. When a *present* episodic db can't open or faults mid-scan, it still degrades to keyword-only but emits a one-line **stderr breadcrumb** (the `--json` stdout stays pristine) so a genuinely broken backend isn't invisible. The crystal store stays the fail-closed primary: a corrupt crystal store still exits non-zero. A new `--no-associative` flag forces the prior keyword-only backend.

### Fixed — read-path error boundaries surface each store's own error type

- **`Store.recall` / `get` / `episodes_since_wrap`:** a corrupt/legacy/badly-imported episodic row whose `type` is not a valid `EpisodeType` previously raised a raw `ValueError` from `_row_to_episode` (which runs *outside* the SQL `_db_boundary`), escaping the store's documented error contract. It now raises `StoreError(operation="row_to_episode")`, so every reader (and downstream consumers like a per-turn recall hook) catches a data-integrity failure as the store's own error type. New `"row_to_episode"` member on the `StoreOperation` Literal.
- **`CrystalStore._load`:** a present-but-unreadable crystal file (permission denied, is-a-directory, I/O error — distinct from the absent-file `FileNotFoundError`, which still returns an empty store) now surfaces as `CrystalError` rather than a bare `OSError`, symmetric with the existing decode-error normalization — so a crystal-store fault is never misclassified as an episodic-store fault by a caller.

### Apparatus

Full 4-layer. L1 + L2 converged on a silent-degrade-masks-the-diagnostic finding (fixed: the quiet-vs-breadcrumb split). **codex L3 to convergence** caught the `_row_to_episode` raw-`ValueError` leak (the HIGH above) and a crystal `OSError` misclassification; the convergence pass verified zero blast-radius across the three `recall` / `get` / `episodes_since_wrap` callers. L4 ran the real `anneal-memory crystal recall --json` end-to-end (cure fires, `--no-associative` misses, quiet degrade, breadcrumb-on-fault, hub binary invocation). 1437 tests, mypy + ruff clean.

## [0.8.0] — 2026-06-08

The **AM-CRYSTAL-RECALL** release: the crystallized-pattern tier now recalls by *meaning* (associative / Hebbian), not just keyword overlap — and the episodic store can be opened read-only so a per-turn recall hook fires safely on every prompt.

### Added — AM-CRYSTAL-RECALL: associative (Hebbian) retrieval backend

`retrieve_relevant` now augments crystallized-PATTERN retrieval with the Hebbian association graph, fixing the keyword-orthogonal miss. A crystallized pattern is compressed to a sparse name + clause, so its relevance to a query is usually SEMANTIC, not lexical — weighted keyword overlap surfaces it on only a fraction of the prompts where it genuinely bears (a dogfood measurement found ~2% relevant pattern-recall: most keyword firings were coincidental token overlap while the genuinely-relevant patterns stayed cold). The backend rides the reliable episode tier into the sparse pattern tier: query → keyword-matched EPISODES (the "seed" set, already computed for the episode tier) → one Hebbian hop via `Store.get_associations` (the episode↔episode co-citation graph) → the crystallized patterns whose `evidence` cites any reached episode. A pattern grounded in an episode the query matched now surfaces even with **zero** query-keyword overlap with the pattern's own text.

New `associative: bool = True` parameter on `retrieve_relevant` (default on). **Strictly additive:** the associative pass fills only the pattern slots the keyword pass left unused (keyword-first — a lexical hit on a pattern's own text is never displaced by an evidence-mediated reach), under the same precision gate and `max_patterns` cap, returning the same `RelevantResult` shape with the same consumer contract — one backend lift for every harness, no adapter change. Pass `associative=False` for the prior keyword-only behavior. It needs the episodic `Store` (the association graph lives there), so the Store-free `retrieve_patterns` stays keyword-only by design.

Precision-first by construction (the invariant is "surface nothing rather than noise"): a pattern can surface only if the query first matched an episode (no seed → nothing); an **evidence-IDF** down-weights a hub episode cited by many patterns so it cannot float them all; surfacing is decided by the single strongest IDF-weighted reach (NOT the sum, which would reward citation breadth over relevance); a lone weak one-hop reach is discounted below the bar; and on a dense graph the strength-ranked fetch is a recall-only bound (per-seed-fair fetching is a documented scale follow-up — the hop tier is a marginal extension over the direct evidence-citation path). 11 new retrieval tests (1423 total). Full 4-layer apparatus; **codex L3 to convergence** — caught a seed-set/`reach` key-set conflation in the hop guard (a hop could overwrite a lower-ranked seed's authoritative direct reach), the strength-ranked fetch-budget fairness bound, and three non-total sort orders (now `(-score, -level, name)` / `(score, timestamp, id)` / `strength DESC, episode_a, episode_b`).

### Added — `Store(path, read_only=True)`: a pure-reader open for per-turn recall consumers

The associative backend needs the episodic `Store` (the association graph + the episode-id namespace crystal `evidence` cites both live there). A per-turn recall hook therefore opens the Store on **every prompt** — but the normal constructor runs `PRAGMA journal_mode=WAL` + `_init_schema` + migrations + a metadata `INSERT` + `commit`, i.e. it is **write-capable and writes on construction**, which contends with a concurrent single-writer wrap. `read_only=True` opens a read-WRITE handle (so the WAL `-shm` wal-index attaches — a true `mode=ro` open of a *live* WAL db is the fragile path) but sets `PRAGMA query_only=ON` and **skips all init writes** (schema/migrations/metadata/orphan-detection/WAL-pragma), so the connection cannot acquire a writer lock and cannot contend with a wrap; reads (`recall`, `get_associations`) run under WAL concurrently. A missing db raises `FileNotFoundError` (a reader must not create one); audit is disabled. 4 new tests. **codex L3 to convergence** confirmed `query_only` blocks writer-lock contention, the read methods are safe without `_init_schema` on the connection, and the early-return / context-manager-close / `-shm` / missing-db paths are all correct.

## [0.7.2] — 2026-06-07

The **AM-PRESERVE-VS-SYCOPHANCY** completion: the cross-session-overlap immune gate no longer erodes its own load-bearing antibodies.

### Fixed — the anti-sycophancy gate's autoimmune failure mode

The cross-session-overlap gate (and `_carryforward_decision`'s internal overlap refusal) used vocabulary-overlap-with-a-prior-explanation as the sole sycophancy signal, exempting ONLY byte-identical preservation. A load-bearing invariant re-grounded with FRESH evidence each wrap is RE-WORDED (its explanation references the new episode), so it is not byte-identical — yet its core vocabulary necessarily recurs *because the principle is stable* → ≥3-word overlap → demoted one level per wrap, even when it cited a fresh valid episode, validly grounded in it, and sat at its earned high-water mark. The immune system was attacking the most stable, highest-value patterns *because* they were stable.

The preservation exemption at both sites now widens from byte-identity to **byte-identical OR (non-inflating AND warm AND — at the grounded site — re-grounded with a fresh *specific*)**. "Warm + at-peak" is carryforward's own discriminator, applied consistently. The grounded (cross-session) site additionally requires **fresh-specific grounding**: the explanation must ground in a cited episode via at least one meaningful word ABSENT from the pattern's prior-corpus vocabulary — a genuine re-validation cites a new episode and carries its specifics; a cheap longevity-pump just recycles the principle's own words. This closes the warm-stickiness pump (a warm-held line VALIDATES → upserts `last_seen_at` → would otherwise stay warm forever on cheap fresh text) while preserving stable invariants.

Teeth retained for: COLD overlap (ages out — activation-aware), INFLATING level-ups (the `level <= max_level_reached` backstop), and re-worded overlap WITHOUT fresh-specific grounding. **Co-citation hygiene:** a preservation-exempt line that suppressed a would-be demotion now forms Hebbian links only among individually-grounding cited ids — no graph-poison edge to an unrelated co-cited episode. The determined adversary who manufactures one novel word echoed in a fresh episode is explicitly out of scope here — that is the poisoning layer's responsibility (source-diversity / quorum), not this gate's.

No public API change (new `_is_warm` / `_meaningful_words` private helpers). Full 4-layer apparatus; **codex L3 to convergence across three rounds** — it confirmed the warm-stickiness pump, caught a co-citation graph-poison both Claude-lineage reviewers missed, then caught an over-broad `is_preservation` flag in the first fix that would have dropped legitimate co-citations on normal warm lines. 1412 tests, including end-to-end coverage proving a load-bearing antibody survives a real two-wrap cycle and the pump is closed end-to-end.

## [0.7.1] — 2026-06-06

A documentation release — **no library behavior change**. It brings the human-facing and AI-facing docs up to the shipped 0.6.0-0.7.0 reality: the **spores** prospective layer (0.4.0) and the **crystallized-pattern tier** (0.6.0-0.7.0) were under-documented in the README and the agent-instruction surfaces.

### Documentation

- **README** — a new section *The Memory Architecture (Complementary Learning Systems)*: the four retrieval tiers (episodic -> working-set continuity -> crystallized store -> constitution), the attention-doesn't-scale problem the crystallized tier solves (graduation was a one-way ratchet; a bigger continuity is not a smarter one), the substrate-vs-harness boundary ("anneal is the substrate; the harness fires it"), and a *Prospective memory — spores* subsection. The intro and the *Architecture* substrate inventory now name the crystallized + spore sibling stores, and the comparison table gains an *Attention management* row. The "four substrate layers" (how the store works) and the four CLS retrieval tiers (where graduated wisdom lives) are explicitly distinguished so they don't conflate.
- **Agent-instruction snippets + Skill** — `examples/agent-instructions.full[.cli].example`, `.lean[.cli].example`, and `skill/anneal-memory/SKILL.md` now teach the crystallized tier: opt-in + harness-fired, the wrap-time crystallization-routing decision (crystallize / constitution / compost) and the **never-compost-timeless** safety rule, and manual recall via `crystal index` / `crystal recall` on the CLI path. The exact decision-block format is deferred to what `prepare_wrap` emits, so the snippets can't drift from the generator. The MCP snippet is explicit that dedicated crystal MCP tools are not yet exposed.
- **Self-migration** — a new `AM-CRYSTAL` entry in `MIGRATION_MANIFEST`, so `anneal-memory migrate check` proposes the crystallized-tier instruction-file edits to a driving AI on upgrade (the same mechanism that carried the spores boundary).

### Fixed

- `anneal-memory crystal` with no subcommand listed only seven of its nine subcommands — the `index` and `recall` surfaces added in 0.7.0 were missing from the usage hint. It now lists all nine.

## [0.7.0] — 2026-06-06

The **AM-CRYSTAL-SOLO-SAFETY** release: the crystallized-pattern tier (0.6.0) is now opt-in for solo CLI/MCP operators, ships an always-on index + a recall CLI surface, and carries a structured decision-channel parser. Together these let a subprocess-driven harness (e.g. a `codex exec` hub wrapper that shells `anneal-memory … --json`) drive crystallization end-to-end. Also rolls up the previously-`[Unreleased]` items (`retrieve_patterns`, the read-path `tags` fix, the crystal-read `OSError` fix).

### Added — AM-CRYSTAL-DECISION-CHANNEL: a structured routing-decision return

`parse_crystal_decisions(wrap_text) -> list[CrystalDecision]` parses a fenced ```` ```crystal-decisions ```` block of `name | route | permanence | activation_mode` rows out of a completed wrap, so a consumer (a harness's consolidate, a subprocess wrapper) can EXECUTE the composer's crystallization routing without re-reading free prose — anneal PARSES, the harness ROUTES. `route ∈ {constitution, crystallize, compost}`; `level` / `explanation` / `evidence_ids` are pulled best-effort from the pattern's own graduation line elsewhere in the wrap. The parser is tolerant (a malformed row — wrong cell count, unknown enum, a markdown header/separator — is SKIPPED, never raised) and is the STRUCTURAL home of the one non-negotiable forget-path gate: a `compost` + `timeless` row is REFUSED (excluded + a `UserWarning`), so a timeless pattern is never dropped — enforced once here for every consumer. `prepare_wrap`'s crystallization-routing instruction now teaches the block format inline. New public `parse_crystal_decisions`, `CrystalDecision`, `Route`, `VALID_ROUTES` (exported in `__all__`). Adversarial-input-hardened: the name match is anchored STRUCTURALLY (the name must be the first content token after the line's bullet/marker prefix) rather than by an enumerable character alphabet, and the evidence-tag scan is length-bounded + anchored at the first opener — no suffix false-match, no ReDoS, never raises on a `str` input.

### Added — AM-CRYSTAL-INDEX + AM-CRYSTAL-CLI: subprocess-reachable `--json` surfaces

`anneal-memory crystal index --json` → `[{name, clause}]`: the always-on crystallized-index menu (name + a one-clause summary ONLY — deliberately thin, sorted by name, so an always-injected menu doesn't re-bloat context). `anneal-memory crystal recall <query> --json` → scored `RelevantPattern`s (the CLI binding for `retrieve_patterns`; precision-biased, fail-closed on a corrupt store with a nonzero exit). Both are READ-ONLY (no file created, no lock on a non-existent store) — safe to inject every turn. These make the crystal tier reachable from a subprocess-driven harness that shells `anneal-memory … --json` rather than importing the library. `CrystalStore._load` now normalizes a non-UTF-8 `UnicodeDecodeError` to `CrystalError` at the source, so every reader (the wrap path AND these CLI surfaces) inherits the fail-closed contract.

### Changed — AM-CRYSTAL-OPTIN: the crystallized tier is opt-in on the CLI/MCP wrap path

In 0.6.0 the CLI and MCP wrap path auto-wired a `crystal_store`, so `prepare_wrap` surfaced crystallize-OUT proposals for any solo operator with cold Proven patterns — even with an empty/absent store. The tier is now OPT-IN: the CLI passes a `crystal_store` only when the operator has opted in (the `<db-stem>.crystal.json` file already exists — created when a pattern is first crystallized — OR `--crystal` is passed on the wrap), and the MCP server gates per-call on the file's existence. A no-retrieval operator's wrap is byte-identical to the pre-crystal pipeline (no proposals, no shrink-gate credit). A harness that passes `crystal_store` explicitly at the library layer (`retrieve_patterns` / `CrystalStore.crystallize`) is structurally unaffected. (`--crystal` enables the tier for that one wrap; persistent opt-in is actually crystallizing a pattern, which writes the file.)

### Added — `retrieve_patterns`: patterns-only on-demand recall (no episodic Store)

`retrieve_relevant(store, crystal_store, query, ...)` is the full recall contract (patterns AND episodes) but requires an episodic `Store` even with `max_episodes=0`. A harness's per-turn recall hook that wants ONLY the crystallized tier (its episodes live elsewhere) would otherwise construct + open a sqlite `Store` on every prompt purely to satisfy the signature — a real per-prompt cost and a write-lock contention risk against a concurrent single-writer wrap. `retrieve_patterns(crystal_store, query, *, max_patterns=MAX_PATTERNS, today=None) -> list[RelevantPattern]` is that hook's contract: the SAME shared `_score_patterns` scoring and precision bias as the pattern half of `retrieve_relevant`, with no `Store` touched. A test locks byte-parity (`retrieve_patterns(cs, q)` equals `retrieve_relevant(<any store>, cs, q, max_episodes=0, today=today).patterns`). It does NOT fail soft on a corrupt store — `CrystalError`/`OSError` propagate (the deliberate fail-closed-on-corruption design); a hook wanting "no recall beats a crash" wraps the call at its own layer. New public `retrieve_patterns` (exported in `__all__`).

### Fixed — read-path `tags` normalization (hardens the shared pattern projection)

A hand-edited crystal row with a non-`str`/non-list `tags` field could make the read path raise a raw `TypeError` from `' '.join` (bypassing the library's documented error boundary) or emit a `RelevantPattern` whose `tags` violated its `list[str]` contract (a `list[int]` leak); a bare-string `tags` was char-joined, silently weakening recall. A new `_pattern_tags` normalizer coerces to `list[str]` (bare string → one tag; non-`str` members dropped) in both `_pattern_text` and the `RelevantPattern` projection — shared by `retrieve_relevant` and `retrieve_patterns`. Structural store corruption still raises `CrystalError` upstream in `_load`; this only guards a malformed field in an otherwise-valid row.

(Both surfaced by the AM-WORKINGSET hook-half build — flow's recall hook is the first consumer; codex L3 caught the `tags` `TypeError` + the `list[str]` contract violation and vetoed a fail-soft swallow as conflicting with the fail-closed design. 1334 tests, mypy + ruff clean.)

### Fixed — crystal-read sites degrade-but-warn on `OSError`, never break the wrap

`_crystal_active_safe`, `_crystallization_credit`, and the `_build_wrap_package` re-warm path each caught `CrystalError` only. `CrystalStore._load` re-raises malformed JSON as `CrystalError` and returns the empty shape on `FileNotFoundError`, but lets an ordinary `OSError` (PermissionError, disk I/O, IsADirectoryError) escape — which would abort the wrap through any of those read sites, violating `_crystal_active_safe`'s own "a crystal-store fault must NEVER break a wrap" contract. All three now catch `(CrystalError, OSError)` and degrade to no-crystal behavior; `_crystal_active_safe` emits a `UserWarning` (degrade-but-surface — a guard must not silently mask the fault it protects against), and the credit path is DRY'd through it. The re-warm path (a cosmetic propose-not-auto hint) degrades silently. Two regression tests (the credit path + a prepare-side `active()` fault). (Surfaced by flow's AM-WORKINGSET B2 — the first real `crystal_store` consumer; codex L3 finding, convergence-clean.)

## [0.6.0] — 2026-06-06

### Added — AM-CRYSTAL: the crystallized-pattern tier (the on-demand graduated memory layer)

The continuity `## Patterns` section graduated patterns IN (1x→2x→3x) but had no OUT path — a one-way ratchet, so the working set grew monotonically and, past a point, an always-loaded list stops *working* (attention doesn't scale; the relevant pattern drowns in the irrelevant). AM-CRYSTAL adds the missing top tier: a **crystallized-pattern store** that holds every proven-and-stable pattern *retrievably*, surfaced on cue rather than always loaded, so a large body of graduated wisdom stays *effective* without clogging context. This is the **store-half** of the design (a discrete library pass); the per-turn surfacing hook is a harness adapter (flow / Levain), not this library — "anneal is the substrate; the harness fires it." Additive + backward-compatible: new module, new public API, two new optional params that default to pre-AM-CRYSTAL behavior.

**AM-CRYSTAL-STORE** — a new JSON `CrystalStore` (`crystal.py`), a deliberate SIBLING of `spores.py` (same atomic-write + fcntl multi-writer durability, read-time-computed tier never persisted, typed lifecycle, `AnnealMemoryError`-rooted `CrystalError`). Keyed by pattern `name` (upsert, monotonic level), not an auto-id. Lifecycle: `crystallize` (the membrane OUT of the working set) / `touch` (activation) / `update` (re-route / re-tag) / `retire` (→ audit-kept retired set; falsified/superseded/merged/obsolete) / `get` / `active` / `list_crystal` / `surface_rewarm_candidates`. Read-time `activation_tier()` (hot/warm/cold/dormant from `last_activated_on`) drives the bidirectional working⇄crystallized movement (a re-heating pattern is a re-warm candidate). 2-axis routing recorded on every row: `permanence` (timeless/phase-specific) × `activation_mode` (just-in-time/catastrophic); the store holds the timeless×just-in-time bulk.

**AM-CRYSTAL-RECALL** — `retrieve_relevant(store, crystal_store, query) -> RelevantResult` (`retrieval.py`): the unified on-demand recall surface a harness's per-turn hook calls — ONE function returning both kinds of relevant memory (distilled crystallized `patterns` + raw scored `episodes`), already scored/ranked/capped, with no harness-side query logic. Library-izes the precision-biased weighted-keyword scoring flow prototyped in its recall hook (so every adopter inherits it, and the same scan now also surfaces crystallized patterns). Keyword-first; an associative (Hebbian) backend is a documented seam staged behind the hit-rate measurement. New `RelevantResult` / `RelevantPattern` / `ScoredEpisode` dataclasses + public `extract_keywords`.

**AM-CRYSTAL-MIGRATE** — the crystallize/compost wrap integration. `prepare_wrap` gains an optional `crystal_store`: it surfaces cold-Proven **crystallization candidates** (route OUT: constitution / crystallize / compost — composer-judged, propose-not-auto) + hot **re-warm candidates** (pull back IN) as an instruction block + structured `PrepareWrapResult` fields, and extends the dedup/contradiction scans to read the crystal corpus (so a wrap can't silently re-fork or contradict a pattern that left `## Patterns` for the store). `validated_save_continuity` gains an optional `crystal_store`: the catastrophic-shrink gate now **credits** patterns that crystallized OUT of the graduating section, so a legitimate crystallization is read as a recoverable MOVE rather than a recency-trap collapse — **without** a blanket `allow_shrink`. The credit is grounded by *recoverability* (a pattern live in the store is recoverable, so its departure isn't catastrophic loss), keyed on each prior line's OWNER pattern, and SUBTRACTED from the protected baseline (`(prior − credit) × retain`) so the un-credited (recency-trapped) loss is gated independently; the whole-doc backstop excludes the graduating section so crystallization is neutral to it. Wired through library + CLI (`crystal` subcommands; `prepare-wrap`/`save-continuity` auto-pass the sibling `<stem>.crystal.json`) + MCP (`self._crystal_store` into prepare/save). `None` ⇒ byte-identical pre-AM-CRYSTAL behavior throughout.

Full 4-layer apparatus, run to convergence. **codex L3 was non-replaceable for the shrink-gate-credit class**, across two convergence passes: L1 caught the first over-credit hole (a prior line credited once-per-mentioned-name + substring matching + `[[sibling]]`-reference leakage); complement + kimi independently caught the mirror on the cancel-credit side (`new_owners` under-extraction — a survivor dodging the anchored first-marker regex via a column-0 or merged-second-marker line was wrongly credited as departed) plus the doc-credit fungibility (graduating credit offsetting an unprotected-section collapse); codex's first convergence pass then caught a residual HIGH *in the fix* (a second non-recoverable pattern's mass hitchhiking a credited owner's merged line), closed by a single-marker-only earn guard; codex's second convergence pass returned CONVERGED with no residual HIGH/MED. Each break is regression-gated. Known invariants (documented, bounded): a re-warmed in-store pattern whose `## Patterns` line materially grows without re-crystallizing over-credits by that one line's growth (re-crystallize on material edit); a sub-floor (<500-char) doc collapsing fully isn't gated (the thin-sections rule; young-entity edge). Deferred follow-ons: MCP `crystal` lifecycle tools + `retrieve_relevant` (library + CLI parity first); the associative-retrieval backend (gated on the keyword hit-rate measurement). 1326 tests, mypy clean.

## [0.5.0] — 2026-06-05

> The batched convenience-library release (per the cadence rule: convenience features that don't break an adopter batch, rather than dribbling near-empty per-release migrate-notify pings). Two prepare-package-integrity siblings — both surfaced by flow's own dogfood (`spore-013`) and both PASS the dogfood discriminator (any adopter hits them, not flow's N-of-1 setup). No breaking changes (additive: two new public functions, a new `PatternSummary` NamedTuple, a new `schema_warning` key on `PrepareWrapResult` — consumers read these dicts, they don't construct them).

### Added — AM-SEMDUP: surface the graduated corpus so the agent merges instead of forking

The cross-session immune system catches a pattern re-cited with overlapping *vocabulary* (citation overlap) and a pattern that *contradicts* an existing one (the contradiction scan), but NOT the same *principle* re-graduated under FRESH words and a NEW name — a silent duplicate that forks the pattern graph (two names for one principle, each accruing half the evidence). Fresh vocabulary is, by definition, LOW lexical overlap, so a lexical/embedding detector is structurally blind to exactly this case; and the library is zero-dep with no LLM/embeddings — the agent is the judge. So, like AM-CONTRASCAN-EMIT, the library SURFACES the corpus and the agent decides.

- `prepare_wrap`'s agent-facing instructions now carry a **Pattern Dedup Scan** block (sibling of the contradiction-scan block): the existing graduated patterns over ALL named levels (a fresh-vocab dup most dangerously enters as a NEW 1x under a new name), each as `name (Nx): one-line meaning`, plus a merge-don't-fork instruction. The meaning lets the agent judge *semantic* — not just name — overlap. Capped at 50 with an announced overflow (the full set is always in the in-package continuity; no silent truncation). This formalizes a discipline flow carried as a retired hand rule (the WRAP_PROTOCOL pre-wrap pattern recall) so no entity can drop it by editing a doc it no longer reads (`structural_invariants_beat_discipline`).
- New public `extract_pattern_summaries(text, graduating_headings=..., min_level=1, max_summary_chars=120) -> list[PatternSummary]` and the `PatternSummary` NamedTuple (`name`, `level`, `summary` — self-documenting field access, tuple-compatible). The meaning-snippet is robust across the real pattern-line formats (felt prose, the quoted `[evidence:]` explanation, bare developing lines, FlowScript marker prefixes, `[[wikilink]]` sibling-refs).

### Added — AM-ROLECHECK: warn when a valid-but-mis-roled schema silently thins the wrap package

The wrap package is built conditionally on section ROLES (the immune/pattern-line format + contradiction scan emit only for a `graduating` role; the felt proportion-check only for `narrative-timeless`). `validate_schema` already hard-refuses a 0-graduating or duplicate-heading schema at persist, and the v0.3.5 shrink gate refuses catastrophic felt collapse at save — but a schema that VALIDATES and keeps a graduating section yet is mis-roled *elsewhere* (the load-bearing case: `narrative-timeless` → `narrative`, silently dropping the felt proportion-check and the shrink gate's felt protection) slips between them. Once an entity trusts the generator and drops its static reference, nothing lets it notice the package came back thinner.

- New public `schema_role_warning(schema) -> str | None`: warns (1) on **role drift off a named schema** — a custom schema whose heading SET matches `default`/`partnership` but assigns a section a different role than that named schema does (naming the section + expected-vs-actual role + the fix); and (2) a backstop **no-graduating floor** for a raw/unvalidated schema passed directly. A mere REORDERING of a named schema's sections is NOT flagged (a legitimate custom profile). Known limitation (documented): a fully custom novel-heading partnership schema with a felt mis-role is not caught — there is no named reference to drift from; a role-shape heuristic was rejected as false-firing on legitimate ops-plus-extra schemas.
- `prepare_wrap` calls it after reading the section schema and surfaces the result both loudly (a `UserWarning`, mirroring AM-WARN's `association_warning`) and structurally (a new `schema_warning: str | None` key on `PrepareWrapResult` — `None` when known-good/benign and on the empty path).

Full 4-layer apparatus. **codex L3 was non-replaceable for the regex class** (the AM-SEMDUP meaning-snippet builder), running to convergence across four passes: it caught an evidence-explanation `]`-in-quotes garbage case and a quadratic-on-corrupted-input scan, then a residual the quote-aware fix reintroduced (unterminated quote), then a multi-marker cross-bind (a later marker's explanation binding the first pattern — the AM-PERNAME-LINEBIND principle) plus a no-`]` garbage leak, then an over-512 overflow leak — converging on the minimal provably-linear strip-tag form (an unclosed tag is consumed to end-of-line so `.sub()` never fail-rescans; 1MB malformed body in ~0.02s). L1 (session-review) caught the `[[wikilink]]` corruption (live in flow's neocortex); L2 (kimi) caught the broad-bracket strip deleting legitimate bracketed prose + the bare-tuple DX; L4 cold-read confirmed the agent-facing dedup block and the operator-facing schema warning both say something true and actionable end-to-end. 1227 tests, mypy clean.

## [0.4.8] — 2026-06-05

> Shipped now (not batched): AM-PRESERVE-BARE-PATH is an immune-system fix that any adopter carrying graduated Provens forward is hitting every wrap — so by the cadence rule it ships on its own rather than waiting for the convenience backlog. This release also carries AM-SKILL (the Claude Code Skill + lean snippets, already on `main` as repo/sdist artifacts).

### Fixed — AM-PRESERVE-BARE-PATH: carry a BARE Proven forward instead of eroding it

AM-CARRYFORWARD (0.4.6) holds a load-bearing Proven at its level when *this* wrap's **citation** fails to resolve — but only on the **cited** demotion path. The **bare-graduation sunset** path (a `name | Nx (date)` graduation with no `[evidence:]` tag, demoted once the store has seen citations) had **no** carryforward interception. So a stable Proven *carried forward without a fresh citation* — the common case: the agent didn't re-exercise the pattern this wrap, so it has no current-window episode to cite — and re-stamped to today eroded one level **every wrap**, by session-domain rather than importance: exactly the fault AM-CARRYFORWARD exists to stop, on the path it didn't yet cover. (Live repro: a wrap bare-demoted a 3x Proven to 1x while a cited Proven in the same wrap was correctly held.)

- The bare sunset now consults `pattern_history` before demoting (`_bare_carryforward_decision`): a bare line **at/below its earned `max_level_reached`** AND **warm** (last grounded within `carryforward_cold_days`) is **HELD** at its level with a `(carried-forward)` marker, not ratcheted to `(needs-evidence)`. A genuinely-new bald `name | Nx` (no history, above its earned mark, or cold) still sunsets — the `level <= max_level_reached` guard blocks inflation, so the fix never shields an unearned assertion.
- The cited and bare paths now share one level+warmth core (`_carryforward_history_decision`) so they cannot drift. The bare path binds the name via `_NAMED_PATTERN_RE` (a bare line has no evidence marker to anchor) and skips the sycophancy-overlap refusal — a bare line carries no explanation to re-word and forms no co-citation link, so neither the vocabulary-gaming nor the graph-poisoning risk can arise.
- **AM-WARN interaction (the mirror-image hazard):** a cited carry counts toward `cited_graduations` so the hold can't *mask* a dead-namespace alarm; a bare carry carried **no citation**, so counting it would *fabricate* a "citation resolved to zero episodes" alarm on a wrap with no citations. `CarriedForward` now records `cited` (True = cited path, False = bare path) and `cited_graduations` counts only cited carries — closing the false-positive without re-opening the masking hole (a real namespace bug still drives the alarm through its cited lines). The carried-forward audit payload exposes `cited` so the count is reconcilable.
- **Robustness (4-layer review, codex L3 + complement L1 convergent):** the name↔marker binding uses a **span-alignment** guard (the bound name's level-digit position must equal the matched marker's), not a level-string compare — so two markers sharing a level on a malformed multi-marker line can't cross-bind one pattern's history onto another's marker. `_BARE_GRADUATION_RE` no longer misclassifies an evidence-bearing line (incl. malformed-hex evidence) as bare. Re-holding is idempotent and marker-coherent: the whole leading run of generated status markers (`(carried-forward)` / `(needs-evidence)` / `(ungrounded)`) is stripped before re-marking, so a re-stamped held line neither accretes duplicate markers nor carries a contradictory stale demotion marker. The bare sunset now rewrites only the matched span (positional, like the hold) instead of a global `line.replace`, fixing a pre-existing duplicate-marker-text rewrite on malformed rows.
- Format conventions are unchanged; the fix keys on `pattern_history` + `_NAMED_PATTERN_RE`, which match the canonical dashed `- name | Nx` form and indented grouped members alike — any adopter carrying a Proven forward hits the same path, not a single setup. Opt out with `carryforward_cold_days=None` (disables carryforward entirely). No breaking changes.

### Added — AM-SKILL: a Claude Code Skill + lean agent-instructions snippets

Adopter-facing onboarding was a single 309-line `agent-instructions.example` — too long to paste into a `CLAUDE.md` — and there was no Claude Code Skill at all (both surfaced by an operator running anneal-memory live on their own hardware). This release adds two leaner on-ramps and demotes the long reference. The Skill and snippets are **repository artifacts** — they ship in the GitHub repo (and the source distribution), **not in the pip/uvx wheel**; fetch them from the repo. (A bundled `anneal-memory skill install` helper for pip/uvx adopters is a planned follow-up.)

- **`skill/anneal-memory/SKILL.md`** — a Claude Code Agent Skill (progressive-disclosure: model-invoked on-demand when the agent is doing memory work, primarily before decisions and on wrap). Carries the full workflow — the four layers, spores, recall-before-decisions, the `prepare_wrap` → compress → `save_continuity` sequence, the immune-system honest-scope summary, stuck-wrap recovery, and a CLI-primary / MCP-parallel commands table. Fetch `skill/anneal-memory/` from the repo and copy it into `.claude/skills/` (per-project) or `~/.claude/skills/` (global). It is depth-on-demand, *paired with* the lean snippet (which carries the always-loaded start-of-session step), not a replacement for it.
- **`examples/agent-instructions.lean.example`** (MCP) + **`examples/agent-instructions.lean.cli.example`** (CLI) — ~45-line always-loaded minimums for a `CLAUDE.md` / `AGENTS.md` / `GEMINI.md`: the act-correctly workflow (start-of-session load, record, recall-before-decisions, the wrap sequence), with depth delegated to the Skill / README / full example. Copy-paste text; self-contained.
- The prior comprehensive snippets are **renamed** `examples/agent-instructions.full.example` / `.full.cli.example` (the deep reference — content unchanged).

Docs-only: no library code changes. The README gains a "Claude Code / agent-harness adopters" quickstart, and a structural test asserts the repo's `SKILL.md` keeps a valid, routable frontmatter (name + description present) and that the lean snippets point adopters to the Skill.

## [0.4.7] — 2026-06-05

### Fixed — AM-PRESERVE-VS-SYCOPHANCY: stop demoting verbatim-preserved patterns

The anti-sycophancy defense used "high vocabulary overlap with a prior explanation" as the sycophancy signal at two sites — the cross-session-overlap gate in `validate_graduations` and `_carryforward_decision`'s internal guard. A pattern PRESERVED verbatim across a wrap (today's explanation byte-identical to a prior) is 100% overlap, so both sites treated preservation as sycophancy and demoted load-bearing patterns merely carried forward unchanged (observed: high-value patterns demoted across consecutive wraps). A sycophant RE-WORDS to fake fresh evidence; preservation is byte-IDENTICAL — so byte-identity is the discriminator.

- New `_is_verbatim_preservation(explanation, priors)` — true when the explanation is byte-identical (whitespace-normalized) to a prior. Both sycophancy sites now exempt verbatim preservation, while a re-worded high-overlap explanation still trips the gate.
- **Exemption is gated against inflation:** it applies only when the line is held **at/below its earned `max_level_reached`**. A byte-identical LEVEL-UP (claiming a new high with the exact prior words) is still demoted — preservation never inflates. (Site 1 enforces this via its existing `level > max_level` check; Site 2 via an inline level gate.)
- **Exemption requires current grounding** (`grounding_checked` — that `node_content_map` was actually present and evaluated, not `explanation_valid`'s optimistic default). This closes a graph-poisoning path where a byte-identical explanation citing live-but-ungrounding episodes would otherwise forge a Hebbian co-citation link between unrelated episodes (codex L3). A direct caller that omits `node_content_map` (or passes `{}`) gets no exemption.
- `prepare_wrap` now instructs the agent to KEEP the original date on a pattern it did NOT re-exercise this session (the validator only checks `date == today` lines, so a preserved line with its prior date never enters validation — the primary, structural prevention; the byte-identity exemption is the backstop for when the agent re-stamps today).

No breaking changes. Full 4-layer apparatus, codex L3 to convergence: codex caught a graph-poisoning HIGH that both Claude-lineage reviewers missed (they assumed resolving ids imply grounding), then a MEDIUM in the first fix (vacuous-grounding default), both fixed and pinned; the convergence pass confirmed airtight (None / `{}` / production paths). `detect_citation_gaming` still backstops repeated-citation gaming on grounded verbatim lines.

### Added — AM-RECALL-ALIAS: `recall` CLI verb (alias of `search`)

The library and MCP retrieval verb is `recall` (`Store.recall` / the `recall` MCP tool), but the CLI exposed it only as `search`. A CLI-only session — notably a Codex adapter with no MCP server loaded — following a memory seed that teaches `recall` as the canonical retrieval verb hit `invalid choice: 'recall'`. The `search` subcommand now also accepts `recall` as an alias: `anneal recall "<query>"` is identical to `anneal search "<query>"`. This is exact, not a relabel — `cmd_search` already calls `store.recall(keyword=...)`. One-surface verb consistency across the library / MCP / CLI; no behavior change to `search`, and the no-subcommand server-delegate path is unaffected (the alias sets `args.command="recall"`, still non-`None`).

### Docs — AM-SPORES-BOUNDARY: name the spores ↔ memory ↔ methodology boundary in the agent snippet

The 0.4.0 prospective-intention layer (`spores`) shipped its CLI and MCP surface, but the agent-instructions snippet an adopter pastes into their `CLAUDE.md` / `AGENTS.md` / `GEMINI.md` (`examples/agent-instructions.example`, `examples/agent-instructions.cli.example`) never introduced spores or placed them relative to the agent's *existing* instructions. An agent already carrying a methodology / workflow instruction set — a FLOW-style `CLAUDE.md`, say — could read the new spore tools as *conflicting with* its methodology rather than orthogonal to it.

- Both snippets now carry a **Spores — your prospective layer** section: a brief intro (plant with `spore_add`, resolve with `spore_descend` / `spore_ascend`; the three spore types) plus the boundary, framed as **two cuts** rather than one flat list — **memory vs spores** is a *lifecycle* cut (memory accretes and never completes; a spore must close — `tasks ≠ memory`), and **methodology vs both** is a *procedure-vs-item* cut (methodology is the active process you run; memory and spores are the two kinds of state it touches — `procedure ≠ item`). Spores are named as a *parallel store, not a fifth memory layer*; methodology **operates** the store rather than competing with it — so an adopter whose methodology already captures open loops routes that capture into the typed store instead of running a second tracker.

Adopter-facing documentation only — no code or behavior change.

### Added — AM-MIGRATE-NOTIFY: self-migration notices so adopters' instruction files don't silently drift

An operator hand-tunes their agent's core instruction files (`CLAUDE.md` / `AGENTS.md` / `GEMINI.md`), anneal-memory evolves underneath them, and the hand-tuned files silently drift — so a new feature can land as a *conflict* with stale instructions rather than an addition (exactly how `spores` first read as conflicting with a FLOW-style methodology). This adds a propose-diff migration path; anneal **never edits the adopter's files**.

- **`anneal-memory migrate check`** — reports the migration proposals newer than the adopter's last-acknowledged version (read-only; never creates or touches the db). Each proposal names what changed and the suggested core-file edit, with the canonical text inlined so adopters don't each paraphrase a different version. `--json` for programmatic use.
- **`anneal-memory migrate ack [version]`** — records that core files are reconciled up to a version (default: the installed version) in a `<db-stem>.migrate.json` per-store sibling marker. Refuses a version ahead of installed or an unparseable one — the failure direction that would silently suppress real proposals.
- **`MIGRATION_MANIFEST`** (`anneal_memory.migration`) — a version-keyed list of `{version, feature, summary, suggested_edit, files}`. Each release that wants to ping adopters appends an entry keyed to the *shipping* version (so an adopter who upgraded across a feature without reconciling still gets the proposal); a structural test asserts no entry is keyed ahead of `__version__`. This release ships two entries: the spores ↔ memory ↔ methodology boundary, and the migrate-notify upgrade habit itself.
- Granularity is per memory store (the marker is a db sibling); `ack` is per-version (co-shipped features are reviewed together). Both boundaries are documented as chosen limits.

Bumps `__version__` 0.4.6 → 0.4.7 (the manifest entries are keyed to this release). Full 4-layer apparatus: L1 session-review + L2 (complement/kimi) caught the ack-ahead fail-closed path, a `write_marker` fd-leak + missing dir-fsync, and a `_version_tuple` dotted-suffix leak; **L3 codex** caught an explicit-empty-version guard bypass; L4 (adopter-journey cold-read) drove manifest↔snippet parity (inline the canonical note text; reconcile *practice*, not just vocabulary). 50 new tests, full suite green, mypy clean.

## [0.4.6] — 2026-06-04

### Changed — AM-CARRYFORWARD: activation-aware demotion (stop eroding load-bearing patterns by session-domain)

Before 0.4.6, the citation check demoted any `2x`/`3x` `## Patterns` line one level whenever **this wrap's** evidence citation failed to resolve — a thin/paraphrased explanation, or (the common real cause) an id minted in another namespace. That conflated "this session's domain didn't cleanly re-ground the pattern" with "the pattern is fading," so a Proven that simply wasn't the topic this session ratcheted down. Demotion decayed by session-*domain*, not by importance.

- On the ungrounded-citation demotion path **only**, demotion now consults the pattern's `pattern_history`. If the line is **at or below its earned `max_level_reached`** high-water mark **and** was grounded recently (`last_seen_at` within `carryforward_cold_days`, default **7**), the line is **held** at its level instead of demoted — its `[evidence: …]` tag is replaced with `(carried-forward)` and the hold is recorded on `GraduationResult.carried_forward` / `SaveContinuityResult["carried_forward"]`.
- **The `(cross-session-overlap)` immune demotion is never carried forward.** Carryforward is also refused when the line's explanation sycophantically overlaps the pattern's prior history (the same per-prior overlap test the cross-session gate uses, run here independent of id-resolution so a dead-id sycophantic re-citation can't slip through). Forgetting stays ruthless where it should be; only domain-blind erosion of a genuinely-warm, genuinely-earned pattern is prevented.
- **Aging is self-driven, no new state:** because a held line loses its evidence tag, it does not upsert `pattern_history`, so `last_seen_at` does not advance. A pattern that keeps failing to ground decays toward cold on its own and eventually ages out — the recency signal *is* the failing-streak signal.
- A **top-tier (`max_level_reached >= 3`) carry** emits an assisted `"graduate OUT to partnership.md or retire"` `UserWarning` — a permanent truth that keeps needing the hold is surfaced for an explicit decision, never silently lost.
- Carryforward counts toward AM-WARN: `cited_graduations` includes `len(carried_forward)`, so the dead-namespace alarm (a citation resolving to zero episodes) still fires for held lines — carryforward protects the *level* without masking the root-cause namespace mis-wire.
- Opt out with `validated_save_continuity(..., carryforward_cold_days=None)`. Inert for any store with no `pattern_history` (the lookup returns `None` → demote as before), so adoption is gated by accumulated data.

New backfill surface `Store.seed_pattern_max_level(name, max_level, *, last_seen_at=None)` seeds a pattern's high-water mark (and a warm recency floor) **without** touching `explanation_corpus`, for reconstructing earned levels of patterns that predate `pattern_history` population (0.4.5). Fully monotonic — both `max_level_reached` and `last_seen_at` are `MAX`-clamped on conflict, so re-running the backfill or seeding an old date can never lower an earned mark or cold-out a genuinely-warm pattern.

### Fixed — AM-PERNAME-LINEBIND: per-name functions bind to the matched line, not a name-keyed map

Two pre-existing malformed-input edges in the per-name immune path (surfaced by codex L3 during the 0.4.5 review, deferred to this pass per the isolate-immune-changes discipline):

- The `pattern_history` upsert matched the name with an anchored `_NAMED_PATTERN_RE` and the evidence separately with an **unanchored** `_PATTERN_LINE_WITH_EVIDENCE_RE.search`. On a line carrying two `name | Nx [evidence:]` markers whose first marker had been demoted (evidence stripped), the unanchored search bound the **second** marker's evidence to the **first** name, polluting `pattern_history`. A new anchored combined regex `_NAMED_PATTERN_WITH_EVIDENCE_RE` captures name + level + date + ids + explanation in one match, making the binding structural. The cross-session sycophancy read and the AM-CARRYFORWARD decision use the same line-bound name, with a level-alignment guard so a leading `1x [evidence:]` marker can't bind its name to a later `2x`/`3x` marker the citation check actually matched.
- `detect_proven_without_declaration` built three independent name-keyed maps (level / date / contradiction-stance). On a duplicate-name line set, a `1x` dup's `[no-contradicts]` could satisfy a `3x` line's *missing* stance (a false-negative audit). It now builds one per-line record keyed to the highest-level line per name, so level + date + stance stay coherent. Behavior-identical on well-formed unique-name input.

No breaking changes (additive `carried_forward` field on `SaveContinuityResult`; new opt-out kwarg; new store method). Full 4-layer apparatus: L1 session-review + L2 immune-grammar lens (converged on the `seed_pattern_max_level` recency-monotonicity fix + the future-date conservative-rejection), then **L3 codex across three passes** — non-replaceable for this regex/state-machine class — which caught (and confirmed the fixes for) carryforward name cross-binding, dead-id sycophancy reaching the hold, a UTC-vs-local skew false-rejection (resolved with a 1-day tolerance), and a leading-`1x`-marker cross-bind in the first name-binding fix (resolved by the level-alignment guard, proven airtight on the convergence pass). 1094 tests, mypy clean.

## [0.4.5] — 2026-06-04

### Fixed — AM-HISTUPSERT-BULLET: the per-name immune system now sees bullet-less grouped patterns

`_NAMED_PATTERN_RE` — the regex the per-name immune system uses to find pattern lines in `## Patterns` — hard-required a leading `- ` dash bullet. An entity that groups its patterns under `{{topic: ...}}` header lines with **indented, bullet-less** operator-named members matched `_GRADUATION_RE` (the bullet-agnostic demoter) but NOT `_NAMED_PATTERN_RE` (the protector). The result: those patterns were demoted by the citation check yet **never protected** — `pattern_history` stayed empty (0 rows across 20+ wraps in the affected store), so the cross-session anti-sycophancy gate and the monotonic high-water mark never fired, and Proven patterns eroded by session-*domain* instead of importance. Healthy-by-surface, broken-by-structure. The `prepare` instruction even claimed "the immune system does not require any specific grouping syntax," which was false — the matcher silently required dashes.

- The leading `- ` bullet is now **optional**. A bullet-less line must instead carry an explicit pattern signal — a FlowScript marker (`!` `!!` `?` `✓` `*`) **or leading indentation** — followed by the `operator_name | Nx` shape. Indentation is what distinguishes a real grouped member (always indented under a `{{header}}`) from a column-0 prose line like `Throughput | 3x`, which is correctly rejected. The operator-name token alone is *not* a sufficient guard against column-0 prose; the dash/marker/indent signal is. (Verified empirically against a live grouped continuity: 15 named members matched, 0 spurious matches on group headers or prose.)
- All five `_NAMED_PATTERN_RE` call sites inherit the wider match: the cross-session sycophancy read, `extract_pattern_names`, `extract_contradiction_declarations`, `detect_proven_without_declaration`, and the `pattern_history` upsert. This re-symmetrises the demoter and the protector — the same lines one acts on, the other now anchors.
- Whitespace in the regex is matched as **horizontal only** (`[ \t]`, not `\s`), so a newline can never count as "indentation" if the helper is reused on raw multi-line text.
- The `_marker_reference()` instruction is corrected to state the real requirement (grouping is fine, bullet optional, but each line needs the `operator_name | Nx` shape, and a non-pattern note must not be written in that shape).

**Behavior note for grouped-format adopters:** because `detect_proven_without_declaration` now sees grouped Provens, an entity that graduates patterns to Proven tier in bullet-less grouped format will begin emitting the audit signal `proven_without_contradicts_declaration` for any such graduation lacking a `[contradicts: ...]`/`[no-contradicts]` stance. This is the methodology layer (AM-CONTRASCAN-EMIT, v0.4.3) correctly waking up for a format it previously couldn't see — not a regression. Add the contradiction stance `prepare` already instructs.

No breaking changes. The dash-bulleted canonical format is unaffected; `thought:` lines, `{topic: ...}` group headers, multi-word prose, and column-0 single-word prose are all correctly excluded. Full 4-layer apparatus (L1 session-review + L2 immune-grammar lens → M1 column-0-prose false-positive fixed; L3 codex → regex grammar/lookahead/ReDoS clean, one `\n`-as-indent footgun fixed, two pre-existing malformed-input edges in the per-name path documented for a follow-up pass, not bundled here; L4 end-to-end through the real save pipeline). 1058 tests, mypy clean.

## [0.4.4] — 2026-06-03

### Added — AM-INITSCHEMA: select the continuity section schema from the CLI

The persisted section schema (v0.3.4) was only settable by constructing a `Store` with `section_schema=` in library code — `anneal-memory init` always created a `DEFAULT_SCHEMA` (4-section ops) store, and there was no CLI path to choose or change it. A cognitive-partnership entity needs `FLOW_SCHEMA` (the 6-section felt shape), and the gap was silent: a partnership entity whose store stays on the default runs the ops schema with **no felt-layer proportion-gate** (it fires only for a `narrative-timeless` role, which `DEFAULT_SCHEMA` lacks) and an **under-sized budget** (`default_max_chars` only grants the felt headroom for the richer schema). Surfaced by Levain's partnership-entity install path.

- New `init --schema {default,partnership}` (default `default`, byte-compatible with prior behavior). `partnership` persists `FLOW_SCHEMA` at store creation, so the felt-layer gate + schema-aware budget are switched on from session one.
- New `set-schema {default,partnership}` subcommand — migrate an existing store's schema (for upgrading an ops store to partnership, or a standalone adopter who didn't pick a schema at `init`). Persists via the existing `Store.set_section_schema`; the continuity *content* is untouched (a promote-to-partnership requires the next wrap to grow `Active Threads` + `Understanding`).
- New public `anneal_memory.schema` surface: `SCHEMA_NAMES`, `schema_by_name(name)` (select), and `name_for_schema(schema)` (read-back) — the named ops-vs-partnership fork, reused by both CLI commands and available to adapters. The name→schema registry itself is module-private; `schema_by_name` returns a fresh copy so a caller can't mutate the shared schema constants.
- `init`'s human + `--json` output now report the chosen schema and its section headings; `status` (human + `--json`) now reports the persisted schema so a migration is verifiable.

No breaking changes. Existing `init` calls (no `--schema`) produce a byte-identical default-schema store.

### Fixed — AM-SCHEMASNAPSHOT: freeze the section schema for a wrap's duration

`prepare_wrap` and `validated_save_continuity` both read the *live* persisted section schema (via `Store.section_schema_for_wrap()`). A `set_section_schema` committing between them split the wrap — prepare built the compression package under one schema while save validated/graduated under another (the exact split the in-wrap `set_section_schema` guard claims to prevent, but with a TOCTOU because prepare reads the schema before `wrap_started`). Now the schema is frozen into the wrap snapshot, mirroring the episode-id freeze.

- `Store.wrap_started` gains an optional `section_schema=` keyword; it persists the frozen schema (the one `prepare_wrap` read to build the package, or the live schema for a direct caller) as a fourth wrap-in-progress metadata key (`wrap_section_schema`), inside the same transaction, and records it in the audit payload.
- `Store.section_schema_for_wrap()` returns the **frozen** schema while a wrap is active, the live schema otherwise — so prepare and save provably agree even under a concurrent/cross-process schema change. It fails **closed** (raises `StoreError`) during an active wrap whose frozen schema is corrupt OR absent (a wrap straddling a pre-AM-SCHEMASNAPSHOT upgrade) rather than silently reverting to the live schema; recovery is `wrap-cancel` + re-run `prepare_wrap` (lossless).
- The frozen schema is cleared alongside the other wrap-in-progress keys on both `wrap_completed` and `wrap_cancelled`. The `wrap_started` audit event records the full frozen schema (heading + role).

No breaking changes for callers on this version. `wrap_started` callers that omit `section_schema` freeze the current live schema (closes the common case). An in-flight wrap started by a prior version fails closed on its next save (cancel + re-prepare to get a defended wrap).

## [0.4.3] — 2026-06-02

Immune-system release: two changes that close gaps the 0.4.x arc opened — the cross-session demotion semantics and the contradiction-scan discipline's *delivery*. Both are immune-*trigger* changes (they alter what the immune system catches / what discipline it requires), deliberately held to their own dedicated apparatus pass. No breaking changes; additive + behavior-narrowing only. 1007 tests, mypy clean. Full 4-layer apparatus on the combined diff (L1 + L2 → fixes → codex L3 clean → L4 end-to-end through the real save pipeline).

### Fixed — AM-XSESSION-LINKGATE: the cross-session anti-sycophancy gate now follows the Hebbian link onto the demoted-grounding path

AM-QUOTEFOOTGUN (0.4.1) decoupled Hebbian co-citation link formation from the explanation-grounding gate, so links now form on the *demoted-grounding* path (a graduation whose explanation does not reference the cited episode's content). But the cross-session overlap check — the anti-sycophancy defense that refuses to strengthen the graph from a re-graduation reusing a prior session's vocabulary — was still gated on `explanation_valid`, so it never ran on that demoted path. A sycophantic re-graduation carrying a fresh-but-ungrounded explanation could therefore form an **unsuppressed** co-citation link.

- `validate_graduations` now computes the cross-session overlap whenever a cited id resolves (`ids_valid`) and the pattern has prior history — **independent of explanation grounding** — aligning the check with the link-formation precondition for operator-named patterns.
- A line that is both ungrounded **and** cross-session-overlapping now demotes with the more specific `(cross-session-overlap)` marker (was `(ungrounded)`), records a `CrossSessionCollision`, and has its co-citation link suppressed.
- **Narrowing only.** The single outcome that changes is that a demoted-grounding line which *also* recycles prior-session vocabulary is now caught (marker + link-suppression + collision audit). The validated path, the legitimately-paraphrased demoted path (AM-QUOTEFOOTGUN's decouple, which keeps its link), AM-WARN's gate-independent `any_citation_resolved` signal, and pattern-history persistence are all unchanged. Bare `[evidence: id]` citations and unnamed/freeform (`thought:` / `{topic:}`) lines remain outside the per-name immune layer — a pre-existing, documented blind spot this change does not claim to close.

### Added — AM-CONTRASCAN-EMIT: `prepare_wrap` emits the contradiction-scan *instruction*, not just its data

The methodology-layer contradiction-scan discipline — before graduating a new Proven, declare a `[contradicts: ...]` or `[no-contradicts]` stance against the existing Proven — used to live only in an external protocol doc (Levain `WRAP_PROTOCOL.md`). `prepare_wrap` surfaced the *data* (`uncovered_proven_to_check`, the existing Proven names) but never the *instruction* that consumes it, and the canonical text transport (`format_wrap_package_text`) did not even render that field. So when an entity retired its local copy of the protocol doc, the discipline silently vanished while the data kept shipping — an `invisible_infrastructure_failure`.

- `_build_wrap_package` now computes the existing-Proven list **once** and threads it into the agent-facing `instructions`, which emit a "Contradiction Scan" block listing the Proven names plus the exact `[contradicts: name_a, name_b]` / `[no-contradicts]` marker contract (verified against the save-side detectors `extract_contradiction_declarations` / `detect_proven_without_declaration` — the instruction teaches exactly what the detector parses). The block lives in `instructions`, so every transport renders it; emitted only when the schema has a graduating section and at least one prior Proven exists.
- New `WrapPackageDict.uncovered_proven` field: the list feeds both the emitted instruction and `PrepareWrapResult.uncovered_proven_to_check` from a single computation, so the discipline and its data cannot drift. `prepare_wrap` no longer recomputes it.
- The discipline now travels **with** the package as agent-facing text — `structural_invariants_beat_discipline`: no entity can drop the scan by editing a doc it no longer reads. Audit-only semantics preserved (a new Proven without a stance is flagged for operator review, not refused).

## [0.4.2] — 2026-06-02

Critical-path de-risk release: three independent hardenings for a **stranger-seeded partnership entity** (the Levain consumer), each a structural fix for a flat-default or single-caller assumption that does not hold once the library — not flow's CLI wrapper — is the integration surface. No breaking changes; additive throughout. 1000 tests, mypy clean.

### Added — AM-SCHEMA-BUDGET: schema-aware `max_chars` default for `prepare_wrap`

`prepare_wrap`'s continuity char budget is now **derived from the section schema** instead of a flat `20000`. The old default was calibrated for the 4-section ops `DEFAULT_SCHEMA`; a richer schema like `FLOW_SCHEMA` carries ~5k of *incompressible structural* content the flat ceiling never budgeted for — `## Understanding` (timeless, proportion-checked against the whole arc, must-not-compress) plus `## Active Threads` (live-awareness) — so the flat ceiling forced *felt* content to compress to fit, backwards.

- New `schema.default_max_chars(schema)` derives the budget from section roles. `DEFAULT_SCHEMA` → `20000` (byte-compatible invariant — ops entities are unaffected); `FLOW_SCHEMA` → `25500` (the felt floor: +4000 for `Understanding`, +1500 for extra live-state).
- `prepare_wrap`, `_build_wrap_package`, and `_build_wrap_instructions` take `max_chars: int | None = None` → schema-derived when `None`; an explicit value still overrides.
- **De-risks Levain Bucket 2:** the stranger's seeded 6-section entity gets the right budget with no host-side `max_chars` hack. Retires flow's interim `max_chars=24000`.

### Added — AM-WARN: loud signal when graduations form zero Hebbian links

`validated_save_continuity` now sets `SaveContinuityResult.association_warning` (and emits a `UserWarning`) when a wrap mis-wires the Hebbian graph — the `invisible_infrastructure_failure` where the graph silently stays dead across many wraps (the real "dead 10 wraps, zero surface signal" incident the 0.4.1 footgun caused). Two false-positive-free signals: **(A)** graduated patterns cite evidence but **zero** citations resolve to a store episode (a foreign id namespace — the canonical "cite this store's ids" mistake), and **(B)** co-citation pairs were available but **none** formed or strengthened. Silent when nothing graduated, or when a single citation resolves (the false-positive guard). The warning is advisory — the save still completes.

### Added — AM-PREPARE-GUARD: single-writer wrap refusal moved into the library

The continuity consolidate is **single-writer by design** (the opposite of the multi-writer spore store). Before this release, `prepare_wrap()` called directly would **clobber an in-progress wrap's token + frozen episode snapshot** — two library prepares both "succeeded," the second silently overwriting the first, and only the save-side compare-and-swap caught the stale token *after* the agent had already spent the compression. The single-writer refusal lived only in flow's CLI wrapper, so every other adapter (Levain wires `prepare_wrap` directly, plus MCP and the anneal CLI) was unprotected.

The refusal now lives in the **library**, at two points:
- **`prepare_wrap`** raises the new `WrapInProgressError` when a wrap is already in progress *and* there are real episodes to compress. The guard sits **after** the empty-path check on purpose: an empty wrap window can never strand real episodes, so the empty path keeps its stale-flag auto-recovery (a degenerate in-progress flag with no episodes is cleared, not refused).
- **`Store.wrap_started`** carries the same refusal at the true write-point — checked **inside** the write transaction (mirroring `wrap_completed`'s compare-and-swap) so the check-and-set is atomic on the connection and a direct caller can't reintroduce the clobber. New keyword `allow_restart: bool = False` opts into deliberately discarding the open wrap (equivalent to `wrap_cancelled()` + a fresh wrap, without the separate cancel audit event).

**New exception** `WrapInProgressError(AnnealMemoryError)` — a sibling of `StoreError`, **not** a subclass: it is a precondition/state refusal, not a store I/O failure, so an `except StoreError` handler does not swallow it. Exported at the package top level; carries `started_at`; pickle-safe. Recovery is in the message: finish the open wrap (`validated_save_continuity`) or abandon it (`Store.wrap_cancelled()`), then prepare again. MCP surfaces it as a clean `is_error` tool result (via the dispatch wrapper); the CLI `prepare-wrap` exits non-zero with the message rather than a traceback.

**Behavior change (structural, well-contained):** every adapter — Levain (which wires `prepare_wrap` directly), MCP, the CLI, any future direct caller — now inherits single-writer safety at **both** the `prepare_wrap` and `wrap_started` chokepoints, where previously the refusal lived only in flow's external CLI wrapper. The only thing that changes for a correct caller is that an *accidental* double-prepare (or a direct `wrap_started` on an open wrap) is now refused instead of silently overwriting — which is the point. The single production caller of `wrap_started` is `prepare_wrap`, which guards first, so the normal wrap path is unaffected. 16 new regression tests across the library guard, the `wrap_started` backstop, the exception taxonomy + pickle contract, and the CLI/MCP surfaces.

### Fixed — multi-write methods now roll back a partial transaction on failure

`Store._db_boundary` (the SQLite error boundary wrapping every store method) now **rolls back any open transaction** before surfacing the error, instead of re-raising and leaving uncommitted DML on the connection. A multi-write method like `wrap_started` (three metadata `INSERT`s + commit) could otherwise fail on the second write, leaving the first (`wrap_started_at`) uncommitted but live — a later unrelated `commit()` on the same connection would then flush it, producing exactly the partial wrap-in-progress state (timestamp set, token + snapshot missing) AM-PREPARE-GUARD exists to prevent. Rollback failures are swallowed so the primary exception still surfaces; the rollback is a no-op when no transaction is open (failed reads, refusals raised before any DML) and composes cleanly with the two-phase-commit `_batch()` path (whose outer rollback was already documented as a harmless double-rollback no-op). Surfaced by the cross-substrate (codex) review of this release.

## [0.4.1] — 2026-06-02

### Fixed — AM-QUOTEFOOTGUN: the documented quoted evidence format no longer silently kills the Hebbian graph

Hebbian co-citation link formation is now **decoupled from the explanation-overlap grounding gate**. Previously the co-citation extraction was bolted *inside* the validated branch of `validate_graduations` (`if ids_valid and explanation_valid and not cross_session_overlap_words`), so a quoted `[evidence: <id> "explanation"]` whose prose missed the ≥2-meaningful-word lexical-overlap check (`check_explanation_overlap`) was demoted for grounding **and formed zero association links**, while a bare `[evidence: <id>, <id>]` (no explanation → `explanation_valid` stays `True`) linked reliably. The net effect: anneal's own canonical, documented citation format could silently ship a dead Hebbian/limbic layer on any paraphrased explanation — healthy-by-metric, dead-by-structure.

The fix separates two concerns that were conflated:
- **Graduation grounding** (does the prose reference the cited episode?) — still governed by the explanation-overlap gate; the `validated`/`demoted` counters and line demotion are byte-for-byte unchanged. An ungrounded explanation still does not graduate.
- **Hebbian co-occurrence** (were these episodes cited together?) — a fact about what fired together, independent of prose quality. Both **direct** co-citation (≥2 real IDs on one line) and **session** co-citation (real IDs paired across lines in the same wrap) now form for any line citing real (valid) episode IDs, **regardless of `explanation_valid`**.

**What still gates the graph — stated precisely.** A link requires real episodes: citations to non-existent IDs form nothing. The **cross-session anti-sycophancy check** (Move #3) still blocks link formation when it fires — but note it is *computed only for grounded explanations* (`explanation_valid` is a precondition at its call site, since it is fundamentally a graduation-integrity check). So it gates links on the *grounded-but-rephrased* path only; on the *demoted-grounding* path (the footgun path), links now form from real-episode co-citation **without** a cross-session check. This is **not a new attacker capability** — bare unquoted `[evidence: id, id]` (no explanation) likewise never reached the cross-session check and always formed links; the per-ID citation-gaming counter still fires on both paths as an (informational) signal. Extending the cross-session gate to *also* run on the demoted path is tracked as a follow-up (**AM-XSESSION-LINKGATE**) for a dedicated immune-system session, since it changes the cross-session *trigger* semantics (demotion marker + `CrossSessionCollision` audit on the demoted path) and warrants isolation from this localized fix.

**Retires the interim "cite-unquoted" workaround.** Adopters (e.g. flow) that had dropped the quoted `[evidence: id "why"]` form to keep the graph alive can return to the documented format.

Localized to `anneal_memory/graduation.py` (`validate_graduations`); no public API or schema change. 4 new regression tests — `test_paraphrased_explanation_still_co_cites`, `test_paraphrased_session_co_citation_tracked`, the end-to-end `test_paraphrased_co_citation_forms_real_link` (`total_links` rises 0 → 1 on a demoted-but-real co-citation), and `test_cross_session_overlap_forms_no_link` (the cross-session gate still blocks where it runs). Plus 2 version-consistency guards (below). 965 tests, mypy clean.

### Fixed — version-string drift from the 0.4.0 ship

`anneal_memory/__init__.py` `__version__` and both `server.json` version fields were left at `0.3.5` when 0.4.0 shipped (only `pyproject.toml` was bumped), so `anneal-memory==0.4.0` reported `__version__ == "0.3.5"`. All version strings are now aligned at `0.4.1`.

## [0.4.0] — 2026-06-02

### Added — prospective-intention layer (`spores`)

A new parallel store for **prospective** memory, sibling to the episodic (biography) and the planned execution-memory (procedure) stores. Where the four retrospective layers *accrete and never complete*, a spore is an **open cognitive loop that must resolve** — the `tasks ≠ memory` distinction made concrete (prospective vs declarative memory are distinct cognitive systems).

- **`SporeStore`** (`anneal_memory.spores`, exported from the package top level) — a JSON-backed store of typed open loops: `task` (open doing) / `question` (open not-knowing) / `thought` (open idea), sharing one lifecycle: **plant → grow → resolve**. Resolve is either `descend` (compost — done/answered/explored/dropped) or `ascend` (transmute into the retrospective layers — records a pointer to what the spore *became*; v1 records the pointer, the actual episode write stays the host's act).
- **Germination tiers** (`germination_tier()`) — `growing`/`resting`/`dormant`/`parked`, **computed from `seen`/`next` at read-time, never stored** (a stored tier would drift the moment the clock moved). `parked` is deliberate dormancy; a `next:` on/before today forces `dormant`.
- **API:** `add`/`get`/`list_open`/`touch`/`update`/`descend`/`ascend`/`surface`; type-specific terminal kinds enforced (a `task` can't `descend answered`); `today`/`now` injectable for deterministic runs.
- **`SporeError`** (subclass of `AnnealMemoryError`) for store-state failures; `ValueError` for malformed arguments. Atomic writes (unique-tmp + fsync + rename + dir-fsync); a corrupt store **never silently re-inits** (raises, validating container/row types + `schema_version`); within-list and cross-list duplicate-id drift refuse loudly.
- **Concurrency-safe (multi-writer).** Unlike the episodic store's single-process invariant, the prospective layer is inherently multi-writer (parallel sessions + overnight wrappers planting/touching/resolving against one store). Every mutation serializes under an exclusive `fcntl` advisory lock on a sibling `<store>.lock` spanning the whole load→mutate→save — the document is (re)loaded *inside* the lock, so concurrent `add`/`touch`/`update`/`descend`/`ascend` cannot lose updates or collide ids; the unique-tmp + atomic `os.replace` keep reads lock-free and tear-free. Cross-process serialization is a local-POSIX guarantee (the lock no-ops on non-POSIX / network filesystems; a single-process writer is unaffected there).
- Zero-dep (stdlib only), mypy-clean. 73 new tests (incl. a multiprocessing cross-process concurrency repro).

**CLI + MCP surface.** Spores are now first-class on both transports (not library-only):
- **CLI:** `anneal-memory spore <add|get|list|touch|update|descend|ascend|surface>` — grouped subcommands over the library, `--json` on every action. The spore store is a `<db-stem>.spores.json` sibling of the episodic db, created on first write (independent of it — no `init` required).
- **MCP:** 8 tools (`spore_add`/`spore_get`/`spore_list`/`spore_touch`/`spore_update`/`spore_descend`/`spore_ascend`/`spore_surface`) with integrity-hashed descriptions. The server validates enum filters and rejects schema-violating inputs (no silent coercion of out-of-schema `salience`/`top_of_mind`). Tool count 6 → 14; `tool-integrity.json` regenerated.
- **Input hardening (all callers).** `add`/`update` now reject non-string `text`/`domain`/`pointer` and bool `salience` with a clear `ValueError` (previously a non-string `text` raised a confusing `AttributeError`); this benefits direct library consumers, not just the transports.

The `ascend`-auto-writes-an-episode membrane remains deferred to v2.

## [0.3.5] — 2026-05-31

Catastrophic-shrink gate for the felt / identity memory layers. A single wrap could pass `validate_structure` (every heading present) while gutting the content beneath it — compressing the latest session over the accumulated identity. A real incident: a partnership entity's wrap collapsed a ~19.7k-char continuity neocortex to ~1.6k, reducing the timeless `## Understanding` section to one paragraph and the graduating `## Patterns` section to one line, with nothing structural catching it. `validated_save_continuity` now refuses such a collapse at the save boundary unless the caller explicitly opts in.

**Backward compatibility.** The gate fires **only for partnership entities** — stores whose schema declares a `narrative-timeless` section (e.g. `FLOW_SCHEMA`). Ops entities on `DEFAULT_SCHEMA` (and any schema without a `narrative-timeless` section) are **byte-for-byte unaffected**: they wrap autonomously with no human to pass an override, they legitimately consolidate many graduated patterns into a few dense meta-patterns (a large Patterns shrink that is correct, not a collapse), and they have no felt layer to lose. The one tightening that applies to every entity is the structure check (below): an ambiguous header that merges two required sections is now rejected — previously-malformed input that should never have validated.

### Added — catastrophic-shrink gate (`structural_invariants_beat_discipline`)

- **`validated_save_continuity(..., allow_shrink=False)`.** For a partnership entity, a wrap that drops a protected section below its retain floor raises `ValueError` and leaves the wrap in progress (the agent re-wraps, or passes `allow_shrink=True` for a deliberate diet) — identical lifecycle handling to a structure-validation failure, so no episodes are stranded and no wrap state is corrupted. Retain floors: `narrative-timeless` (felt) and `graduating` (identity) sections must each keep ≥50% of their prior mass; the whole continuity ≥25%. Sections / documents below 500 prior chars are never gated (a young entity cannot meaningfully "collapse"). `narrative` (work-shape) and `live-state` sections are intentionally unprotected — they are meant to be rewritten fresh each wrap. The override is **fail-closed**: only a literal `True` bypasses the gate (a loosely-typed `"false"` / `1` does not silently disable a safety check).
- **Transport surfaces.** CLI `save-continuity --allow-shrink`; MCP `save_continuity` tool gains an `allow_shrink` boolean (coerced via `is True`). The MCP tool-integrity manifests are regenerated.

### Fixed — ambiguous merged headings (semantic-routing hole)

- **A single `## ` header that satisfies two required schema sections is now rejected.** The lenient word-bounded heading match (0.3.4) let one line like `## Patterns and Understanding` count as both required sections — passing `validate_structure` while merging two protected roles into one body, which would also have let a merged body fake mass for two roles and defeat the shrink gate. `validate_structure` now returns `False` for any such ambiguous header, `validated_save_continuity` raises a clear "Ambiguous section heading …" error before the generic all-sections check, and the section-mass measurement credits an ambiguous header to no section. Well-formed continuity (each section its own header) is unaffected. This closes both the gate-evasion path and the pre-existing structure-validation leniency hole. (Found by cross-substrate L3 review.)

### Fixed — round-2/3 cross-substrate L3 (two protected-layer fail-opens)

- **A corrupt persisted section schema no longer silently disables the gate on the wrap path.** `Store.section_schema` stays read-lenient (a corrupt persisted value falls back to `DEFAULT_SCHEMA` so display/read paths keep working) — but on that fallback a *partnership* store whose schema metadata corrupted would mis-scope as an ops entity, and the gate (which fires only when a `narrative-timeless` section is declared) would silently no-op. The wrap lifecycle now reads through a new fail-closed `Store.section_schema_for_wrap()`: `prepare_wrap` and `validated_save_continuity` **refuse** (raise `StoreError`) on a present-but-corrupt schema rather than degrade to an ungated default. The read distinguishes a *missing* row (no schema ever set — every pre-0.3.4 store + ops entities — falls back to `DEFAULT_SCHEMA`, backward-compat) from a *present-but-empty-or-garbage* value (corruption → fail closed); the previous `_get_metadata` read collapsed those two cases, so an empty corrupt value read as "absent" and slipped the gate (round-3 catch). This supersedes the v0.3.4 "a corrupt value also falls back" behavior on the wrap path only.
- **The retain floor is now per-role (the layer), not per-heading.** A schema may split a protected layer across several headings (two `narrative-timeless` sections, say). Each could sit under the 500-char floor while the layer as a whole is large and collapsing — the per-heading check skipped each as "too small to collapse" and missed the layer loss. The gate now sums a role's headings and checks the aggregate against the floor + retain fraction. For a single-heading-per-role schema (`FLOW_SCHEMA`) this is identical to the prior check, message included. (Both found by cross-substrate L3 round-2; the second was caught by an executed probe.)

### Tests

- **22 new tests** in `tests/test_continuity.py::TestCatastrophicShrinkGate`: the real wrap-collapse regression (refused, wrap left recoverable, prior continuity untouched), the `allow_shrink` override (and its fail-closed strictness against non-`True` values), partnership-vs-ops scoping, the schema-migration prior (felt section absent → skipped, no false positive), healthy growth + legitimate ops prune passing, narrative-churn passing, the char floor, the ambiguous-merged-heading rejection (unit + end-to-end), and the round-2/3 set — corrupt-schema lenient-read-vs-fail-closed-wrap (unit + end-to-end), the empty-string-present corruption (fail closed, not read as absent), and the multi-heading per-role aggregate collapse (refused) / modest-trim (passes). Full suite **851 passing**; mypy clean.

## [0.3.4] — 2026-05-31

Pluggable continuity section schema. Through 0.3.3 a continuity file's structure was hardcoded to exactly four sections — State / Patterns / Decisions / Context — in three coupled places: `validate_structure` (which sections are required), `_build_wrap_instructions` (what the agent is told to write), and the immune-system graduation gate `_is_patterns_heading` (which section the citation/graduation scan runs in). 0.3.4 makes that mapping a per-`Store` configuration.

**Backward compatibility.** Existing stores need no migration. Their stored data, structural validation, and graduation behavior are **byte-for-byte unchanged** under the default schema. The one intentional behavior change is the agent-facing wrap *prompt*: `_build_wrap_instructions` now emits PM-enriched compression discipline for every entity with a narrative section (see below). That is *guidance*, not data — an existing ops entity's next wrap is prompted slightly differently (and better); nothing about how its memory is stored, validated, or graduated changes.

### Added — pluggable section schema

- **New module `anneal_memory.schema`** (exported from the top-level package). A section schema is an ordered list of `{"heading", "role"}` specs. Roles: `live-state` (volatile current focus, never graduated), `graduating` (the immune system / graduation scan runs here; more than one is allowed), `decisions`, `narrative` (compressed *work* narrative — temporal), `narrative-timeless` (the felt relationship layer — dateless; partnership entities only, absent for ops entities so they carry zero extra weight), `frozen` (preserved verbatim). `DEFAULT_SCHEMA` reproduces the historical four-section model exactly. `FLOW_SCHEMA` is the reference partnership schema (adds `Active Threads` as `live-state` and `Understanding` as `narrative-timeless`). Helpers: `validate_schema`, `graduating_headings`, `required_headings`, `heading_marker`, `sections_by_role`. Zero new dependencies (stdlib only).
- **`Store(..., section_schema=...)` + `Store.section_schema` property + `Store.set_section_schema()`.** The schema persists in the store metadata table and is **persisted-authoritative** — it survives reconstruction (unlike `project_name`, which echoes the constructor value). A store with no persisted schema (every pre-0.3.4 store) falls back to `DEFAULT_SCHEMA`; a corrupt persisted value also falls back rather than breaking reads. Providing a schema at construction or via `set_section_schema()` validates eagerly (a bad schema raises `ValueError` before any DB work) and UPSERTs so the explicit value wins. The property always returns a fresh copy (never the module singleton) so caller mutation cannot corrupt the shared default, and its metadata read is wrapped in the store's `_db_boundary`. New `StoreOperation` Literal values `section_schema` / `set_section_schema`. **The schema is immutable for the duration of an active wrap** (between `prepare_wrap` and `validated_save_continuity`): `set_section_schema()` raises, and a constructor schema argument is ignored with a warning, so a wrap can never prepare under one schema and save/graduate under another.
- **`validate_structure(text, schema=None)`** now derives its required sections from the schema. **Every** section the schema declares must be present — which makes a `narrative-timeless` section like `Understanding` a *structural guarantee* for partnership entities, not a discipline. Matching preserves the historical leniency (a descriptive header `## State of Mind` satisfies a required `State`; an embedded substring `## Interstate` does not) and now uses `(?<!\w)…(?!\w)` instead of `\b…\b` so headings ending in non-word characters (`## C++`) match correctly. `validate_schema` rejects ambiguous schemas where one heading is a word-bounded substring of another (e.g. `State` + `State Machine`, or `Patterns` + `Anti-Patterns`), since one header line could otherwise satisfy two required sections. The rejection message lists the schema's actual sections.
- **`_build_wrap_instructions` is schema-aware and PM-enriched.** The agent-facing compression prompt is generated per-role. `narrative` roles inherit a gradient structure (This Session / Recent Arc / Foundation) plus the named failure-mode guards (Recency trap / Compression trap / Stateless reset) and an implementation-claims guardrail ("never write 'complete'/'shipped'/'done' unless confirmed this session" — which structurally suppresses shipped-log bloat and unverified-completion claims). `narrative-timeless` roles add the dateless relationship-shape guidance and a proportion-check against the full arc of the partnership. The pattern-line marker reference points at the schema's actual graduating section(s), not a hardcoded `## Patterns`. The historical default-schema output preserves the marker reference and all load-bearing substrings.
- **The graduation gate honors the schema.** `_is_patterns_heading` is generalized to `_is_graduating_heading(line, graduating_headings)` (the old name is retained as a backward-compatible alias). A `graduating_headings` frozenset — defaulting to `{"## patterns"}` — is threaded through `validate_graduations`, `detect_stale_patterns`, `extract_pattern_names`, `extract_contradiction_declarations`, `detect_proven_without_declaration`, and the wrappers `detect_pattern_omissions` / `extract_proven_patterns`. The continuity pipeline computes the set from the store's schema, so a schema whose graduating section is named something other than `Patterns` (or which declares multiple graduating sections) is scanned correctly. The v0.3.2 Anti-Patterns fix is preserved (exact-match-against-a-set). Library callers that pass no schema get exactly the 0.3.3 behavior.
- **44 new tests** in `tests/test_schema.py` covering the schema module (roles/defaults/validation/helpers/ambiguity rejection), store persistence (default / persisted-authoritative / set / legacy / corrupt / invalid / fresh-copy / active-wrap freeze), schema-aware `validate_structure` (multi-word, regex-special, leniency preserved), per-role wrap instructions (incl. custom graduating-section marker reference), the configurable + multi-graduating gate (and the preserved Anti-Patterns rejection), and end-to-end `FLOW_SCHEMA` + custom-graduating wrap cycles. Full suite **829 passing**; mypy clean.

### Fixed — LOW

- **Bare graduation demotion path was a partial fix of the v0.3.3 `_demote_line` defect** (Diogenes 2026-05-22 review of v0.3.3). `_BARE_GRADUATION_RE` accepts `\|\s*Nx` (space-optional), but the bare path in `validate_graduations` used `old_marker.replace(f"| {bare_level}x", ...)` which only matched the single-space form. On `|2x` input (no space) the counter incremented (`bare_demoted += 1`) while the text retained the old level — same state-corruption pattern the `_demote_line` HIGH fix closed in v0.3.3, but the bare path was not updated to match. Fixed by mirroring the `_demote_line` treatment: `re.sub(rf"\|\s*{bare_level}x", f"| {bare_level - 1}x", old_marker, count=1)`. Severity stays LOW because the bare path only fires when `citations_seen=True` (legacy agents not using evidence tags). One new regression test `test_bare_graduation_demoted_no_space_variant` covers the `|2x` variant; the existing space-variant test gained level-rewrite assertions (`"| 1x" in result.text` + `"| 2x" not in result.text`) so future regressions in the level-rewrite path can't sneak past a counter-only check.

### Operational — Diogenes contradiction sweep (PAIRED FOLLOW-UP #2)

- Sweep script + scheduler entry built laptop-side (not part of this repo's deliverable, recorded here for cross-reference). Operator-review layer for Move #4 contradiction-detection is now operational; first backfill verdict on flow's own 5+ month Proven corpus landed 2026-05-25 (0 contradictions, 7 closest tensions named and judged as layer-difference / specialization / scoped-application). Closes the Diogenes-side obligation tracked in `next.md` PAIRED FOLLOW-UPS.

## [0.3.2] — 2026-05-21

v0.3.2 is the Bold Stand 4-layer review release. The Bold Stand Phase 1 adversarial stress-test (2026-05-21 morning) surfaced Moves #1/#2/#3 as the closure path; the 4-layer review (session-code-review + multi-agent code consultation + multi-agent Move #4 design consultation + L1/L4 attention-mode) of those moves the same evening surfaced a load-bearing grammar mismatch (the new defenses protected the wrong pattern format), a structural false-positive defect in Move #3's corpus comparison, an Anti-Patterns section-detection bug, and the architectural reframe of Move #4. All of it bundled into this single release.

### Fixed — CRITICAL

- **Pattern-name regex widened to match the format the library actually teaches (Critical #1 from 4-layer review).** `_NAMED_PATTERN_RE` previously required `^\s*-\s+[A-Za-z]` — bullet-then-letter immediately. The library's documented agent-instruction template (`_marker_reference()`) emitted `thought: prose | Nx (date)` and FlowScript-marker-prefixed lines (`- !! pattern_name | Nx`), neither of which matched. Result before this fix: Move #2 omission audit and Move #3 cross-session check silently no-op'd in production against the library's own canonical agent output; pattern_history table sat permanently empty. Reproduction (Codex L3, verified end-to-end via 3-session SQLite run) showed `extract_pattern_names()` returning `{}`, `omitted_patterns=[]`, `cross_session_collisions=[]` for every wrap. Fix is two-sided: (a) `_NAMED_PATTERN_RE` widened to accept FlowScript marker prefixes (`!`, `!!`, `?`, `✓`, `*`) between bullet and operator-style name, and (b) `_marker_reference()` rewritten to teach `- pattern_name | Nx (date) [evidence: ...]` as the canonical format with explicit note that operator-style names are load-bearing for the cross-session immune system. Legacy `thought: prose | Nx` format still validates via `_GRADUATION_RE` (no behavior break) but is documented as not anchoring the per-name defenses since it has no stable identity across sessions. 9 new tests in `TestFlowScriptPrefixedPatterns` + `TestCanonicalTemplateFormatEndToEnd` pin the canonical template literal as a regression fixture.

- **`## Anti-Patterns` section no longer parsed as graduated-patterns section (Critical from 4-layer review).** Section-detection in `validate_graduations`, `extract_pattern_names`, and `detect_stale_patterns` previously used `"pattern" in line.lower()` which matched `## Anti-Patterns`, `## Other patterns`, `## Design Patterns`, `## Pattern Library`, etc. Result: anti-pattern bullets were eagerly extracted as graduated patterns, polluting validation / omission audit / staleness with content the agent was actively trying to suppress. New helper `_is_patterns_heading(line)` requires exact `## patterns` (case-insensitive) and is the single source of truth for all three callsites. 4 new tests in `TestAntiPatternsSectionRejection` confirm rejection across all three pipelines.

- **Move #3 corpus design reframe — per-prior-explanation max-overlap replaces whole-corpus union (CRITICAL convergent finding from 4 review agents).** The original v0.3.2-Unreleased implementation compared today's explanation against the FULL accumulated `explanation_corpus` (newline-joined union of every prior explanation). Four independent agents (Complement F2, Gemini observation 1, Contrarian Finding 4, Codex HIGH) converged: this structurally false-positives on legitimate long-lived Proven patterns whose domain vocabulary naturally recurs across multi-faceted evidence. Corpus union grows monotonically with sessions; chance of ≥threshold overlap with new legitimate explanations approaches 1 at 6-12 month horizons. Fix: compare today's explanation against each prior explanation INDIVIDUALLY and demote iff the worst-case per-prior overlap meets threshold. Legitimate distinct evidence passes against each prior individually even when accumulated vocabulary is large; lexical-rephrasing variant (Phase 1b probe #1 S5) still demotes when it heavily reuses any specific prior. 3 new tests in `TestCorpusGrowthDoesNotFalsePositive` exercise N≥10 and N≥20 legitimate-accumulation scenarios that the previous implementation would have silently demoted.

- **Corpus dedup normalized (WARNING #2).** `upsert_pattern_history` corpus dedup previously used exact-string `in` check. Trailing space, case differences, trailing punctuation all bypassed dedup and accumulated near-duplicate corpus entries, compounding the monotonic-growth FP defect. New helper `_normalize_explanation_for_dedup()` collapses whitespace, lowercases, and strips outer punctuation before the `in` check. Examples that now correctly collapse to the same key: `"PostgreSQL chosen"` / `"postgresql chosen"` / `"PostgreSQL chosen."` / `" PostgreSQL  chosen "`.

- **Cross-session history upsert gated to today's lines (Codex MEDIUM).** Previously the upsert path scanned the post-validation text regardless of date — carried-forward pattern lines whose explanation prose differed from the prior session's stored version would silently overwrite the canonical prior explanation in `pattern_history`. Now `validated_save_continuity` checks that the line's date matches `today_str` before calling `upsert_pattern_history`. `validate_graduations` already skipped non-today graduation lines; the upsert path now matches.

- **`OmittedPattern` docstring documents pattern-rename false-positive (WARNING #3).** Renaming a Proven pattern across wraps surfaces an OmittedPattern entry for the old name. The library cannot distinguish "renamed" from "silently dropped" without semantic comparison (no-LLM-as-judge axiom). Docstring now names this as known audit-signal-not-gate behavior so operators don't misread the signal.

- **Dropped dead `"<unnamed>"` fallback in cross-session collision recording (NOTE #1).** The cross-session-overlap branch in `validate_graduations` re-matched `_NAMED_PATTERN_RE` and had a `"<unnamed>"` fallback for a None match — but the branch only fires when the upstream match already succeeded, so the fallback was structurally unreachable. Cleanup: pass `pattern_name` from upper scope.

- **CI green on Python 3.12 + 3.13 (post-pre-release fix).** `Store.upsert_pattern_history` previously used `datetime.datetime.utcnow()` which raises `DeprecationWarning` on Python 3.12+. `pyproject.toml` `filterwarnings = ["error::DeprecationWarning"]` turned the warning into a test failure. Single callsite fixed to `datetime.now(timezone.utc).strftime(...)` — identical ISO-8601 Z-suffixed output, no other behavior change. Shipped as commit `c060bd6` before the rest of the v0.3.2 work landed.

### Added — Move #4 library layer

- **Library-layer contradiction-detection substrate added (architectural reframe of locked Move #4).** The original locked Move #4 design — manually-maintained `contradicts:` registry + token-similarity trigger at library — was reframed before build after the 4-layer Move #4 design consultation (Complement F1, Contrarian Finding 2, Daemon ADVERSARIAL-1 convergence) demonstrated the trigger structurally cannot close Phase 1b probe #1's divergent-vocabulary variant: pattern-name token overlap between `rapid_consensus_validates_decisions` and `partnership_challenge_at_X_boundary` is zero (semantic opposites, lexical strangers). No threshold tuning closes this. The right architecture splits the responsibility: **library = audit substrate** (this release), **methodology = discipline at graduation boundary** (Levain WRAP_PROTOCOL.md follow-up, separate repo), **operator-review = LLM-as-judge detection** (Diogenes weekly sweep, separate location). This release ships the library substrate.

  Concrete library additions:
  - **`prepare_wrap()` now returns `uncovered_proven_to_check: list[str]`** — sorted operator-style names of every Proven-tier (2x/3x) pattern already in the continuity. Methodology-layer discipline uses this to drive the mandatory contradiction-scan: before any new Proven graduation, agent considers each name and either declares `[contradicts: name]` or `[no-contradicts]` on the new pattern line.
  - **New `extract_proven_patterns(text, min_level=2) -> list[str]`** — exposed for downstream tooling.
  - **New `extract_contradiction_declarations(text) -> dict[str, list[str]]`** — per-pattern contradiction-stance extraction. `[contradicts: a, b]` → `{name: [a, b]}`; `[no-contradicts]` → `{name: []}`; no annotation → absent from dict.
  - **New `detect_proven_without_declaration(prior_text, new_text, min_level=2) -> list[ProvenWithoutDeclaration]`** — detects NEW Proven graduations (level >= min_level in new, was at lower or absent in prior) that lack contradiction-stance declaration.
  - **New `ProvenWithoutDeclaration` dataclass** (`name`, `level`).
  - **`SaveContinuityResult.proven_without_contradicts_declaration`** field — surfaces detection result on every save.
  - **`continuity_saved` audit-log payload** captures `proven_without_contradicts_declaration` when non-empty.

  **The library does NOT enforce** — no save refusal, no demotion. The signal flows to the audit chain and to operator-review (Diogenes weekly sweep, scheduled separately). This is the architecturally honest shape under the no-LLM-as-judge axiom: library audits, methodology disciplines, operator-review judges. 15 new tests covering all three new functions + edge cases (carry-forward not flagged, demotion not flagged, 1x→2x graduation correctly flagged when no declaration, explicit `[no-contradicts]` satisfies discipline).

### Test count

768 (up from 707 at v0.3.1 ship). All passing on Python 3.10, 3.11, 3.12, 3.13. mypy clean.

### Schema

Schema is additive — the v0.3.x `pattern_history` table from the (now-superseded) Unreleased work is preserved. No table changes in v0.3.2. Existing v0.3.x stores upgrade safely on first instantiation.

### Paired follow-up releases (not shipped with v0.3.2)

- **Levain WRAP_PROTOCOL.md update** (separate repo `levainhq/levain`) — adds mandatory contradiction-scan step at graduation boundary, using the library's new `uncovered_proven_to_check` field to drive the agent prompt. Without the Levain side, the library's `proven_without_contradicts_declaration` audit signal still fires (records that the agent skipped the scan), but no methodology-layer prompt drives the agent to perform the scan in the first place. Solo-anneal-memory users who want the scan discipline can adopt the agent-instructions snippet additions (also shipped paired).
- **Diogenes weekly sweep** (separate location `~/consultation/diogenes/` in the flow repo) — contradiction-detection pass on Proven pairs. Diogenes IS LLM-as-judge by design — that's its role, not an axiom violation. This is the layer that actually detects semantic opposition between graduated patterns; the library and methodology layers feed it the audit signal of which patterns to inspect.

The three layers must ship before any public claim of "anneal-memory closes Phase 1b probe #1's divergent-vocabulary variant" is honest. v0.3.2 ships the library piece; the other two follow.

## [0.3.3] — 2026-05-21 (later same evening)

Hotfix release responding to the 4-layer post-ship review of v0.3.2. Same-day cycle: v0.3.2 shipped without 4-layer self-review (test+mypy only); the review pipeline was run post-ship and surfaced 6 findings (2 HIGH code defects, 3 MEDIUM, 1 doc drift). All bundled here.

### Fixed — HIGH (state corruption / coverage gaps)

- **Anti-Patterns STILL pollute `pattern_history` via the upsert path** (Codex L3 v0.3.2 review). v0.3.2 fixed the loose `"pattern" in line.lower()` section-detection at the three `graduation.py` callsites (validate / extract / stale) via `_is_patterns_heading()`, but did NOT propagate the fix to the upsert loop in `continuity.py:965`. `## Anti-Patterns` bullets matching the widened `_NAMED_PATTERN_RE` still got upserted into the DB. Same family as the original Critical #1 — fix one substrate, miss another. v0.3.3 adds an `in_patterns_section` guard around the upsert loop that mirrors the canonical heading check.

- **`_demote_line` state corruption on no-space-after-pipe input** (Codex L3 v0.3.2 review). The widened `_NAMED_PATTERN_RE` in v0.3.2 accepts `|2x`, `| 2x`, and `|  2x` (any whitespace between pipe and level). But `_demote_line` used `.replace(f"| {level}x", ...)` — literal single-space form only. Result on `|2x`: counter said `demoted == 1` but text retained the old `2x` marker. Real state corruption. v0.3.3 swaps the literal replace for `re.sub(rf"\|\s*{level}x", ...)` so all whitespace variants demote correctly. 2 new regression tests pin this.

### Fixed — MEDIUM

- **Contradiction declarations spoofable inside evidence quotes** (Codex L3 v0.3.2 review). `extract_contradiction_declarations` searched the full line for `[contradicts: ...]` / `[no-contradicts]`, so `[evidence: abc12345 "we wrote [no-contradicts] in a log"]` was treated as an explicit no-contradicts declaration. v0.3.3 strips the `[evidence: ...]` block from the line before searching for declarations. 3 new tests (spoofed no-contradicts rejected, spoofed contradicts rejected, real declaration outside evidence still accepted).

- **`detect_proven_without_declaration` not today-aware** (Codex L3 v0.3.2 review). Function compared prior/new levels only; flagged restored/imported old-date Proven lines as "new graduation needing declaration." v0.3.3 adds `today: str | None` parameter (passed through from `validated_save_continuity` as `today_str`); when provided, only lines whose date matches today are eligible to be flagged. Backward compatible: `today=None` preserves v0.3.2 level-only comparison. 2 new tests.

- **`_normalize_explanation_for_dedup` order-of-operations bug** (session-code-review v0.3.2 review WARNING #1). Em-dash-wrapped explanations like `'— PostgreSQL chosen —'` ended up as `' postgresql chosen '` (WITH spaces) after the punct strip revealed whitespace the prior `.strip()` had consumed. Result: dedup MISSED these as equivalent to `'postgresql chosen'`, accumulating near-duplicate corpus entries that the v0.3.2 normalize was specifically intended to catch. One-line fix: apply `.strip()` again after the punct strip.

### Changed — LOW

- **`_NAMED_PATTERN_RE` FlowScript marker alternation tightened** (Codex L3 v0.3.2 review). v0.3.2's `[!?✓*]+` was wider than the prose said — it matched `!!!`, `!*?`, `??`, etc. v0.3.3 tightens to explicit alternation `(?:!!|!|\?|✓|\*)` so only the canonical marker set matches. The identifier character class also tightened from `\w` (Unicode-permissive after first ASCII letter) to `[A-Za-z0-9_.\-]` (strict ASCII). 2 new regression tests.

### Fixed — docs

- **CHANGELOG `[Unreleased]` section cleared** (session-code-review v0.3.2 review WARNING #3). The `[Unreleased]` block in v0.3.2's CHANGELOG still carried the SUPERSEDED descriptions of Moves #1/#2/#3 from before the 4-layer review repair — describing the whole-corpus union semantics that v0.3.2 explicitly reframed. Users reading the CHANGELOG saw `[0.3.2]` describing the per-prior reframe AND `[Unreleased]` describing the now-superseded whole-corpus approach. Exact same doc-vs-code mismatch class that v0.3.2 was responding to, recurring in the artifact about the fix itself. v0.3.3 promotes the agent-instructions-snippet docs entries to the `[0.3.3]` section (they ride this release per the original `[Unreleased]` plan), and removes the superseded Moves #1/#2/#3 narrative since those are correctly under `[0.3.2]`.

### Test count

783 (up from 768 at v0.3.2 ship). All passing on Python 3.10/3.11/3.12/3.13. mypy clean. Schema additive — no DB changes vs v0.3.2.

### Notes — not fixed in v0.3.3 (deferred / cosmetic)

- `_CONTRADICTS_RE` silently rejects malformed-list edge cases (trailing comma, empty entry, capital `Contradicts`, digit-leading names) — when invalid, declaration is treated as absent and `detect_proven_without_declaration` flags the pattern. Net effect is correct (audit fires when there's no valid declaration) but operator UX could be improved with explicit warning. Doc enhancement for next release.
- Move #4 integration tests (field-plumbing + audit-log roundtrip parity with `test_omitted_patterns_rides_into_audit_log`) — session-code-review NOTE #4. Unit + shape tests cover the contract; full integration parity adds in a non-hotfix cycle.
- Inaccurate comment line number, dead defensive code on level parse, redundant conditional in `prepare_wrap`, callback exception isolation — all session-code-review NOTEs. Cosmetic; ride in next minor.

### Changed — docs (snippets — these rode the v0.3.3 release; originally drafted under `[Unreleased]`)

- **Agent-instructions snippets: decision-boundary recall promoted to NON-NEGOTIABLE.** Both `examples/agent-instructions.example` and `examples/agent-instructions.cli.example` strengthen the "Before decisions" instruction with explicit **dead-store failure mode** framing + staleness-pairing primitive. The dead-store failure mode: wraps land, episodes write, the store grows, but architectural decisions get made blind to accumulated patterns — memory storage without recall is functionally dead, regardless of how many episodes it contains. Recall before any architectural decision is the closed-loop-learning primitive; skipping it produces "healthy by metric, dead in practice" state. Sibling compression-step instruction in the main snippet also promoted from "NOT optional" to "NON-NEGOTIABLE" for consistent load-bearing-discipline language. Discovered via operator-class peer production catch (2026-05-20) — 3-AI mesh self-surfaced that it had been writing wraps without recalling, making architectural decisions blind to accumulated patterns. Same recall-trigger primitive codified in parallel at Levain v1 methodology-core.

- **Staleness-pairing mechanism claim corrected (2026-05-21).** The initial snippet wording said "the decay metadata is already in the store — the methodology layer just has to ask for it." That is mechanistically wrong — the store's decay metadata is Hebbian association link strength (episode-to-episode); stale **Proven pattern** warnings come from `detect_stale_patterns()` in `graduation.py`, which scans continuity's `## Patterns` date markers and is only surfaced via `prepare_wrap()`. No on-demand MCP tool or CLI command queries stale Proven patterns at a decision boundary. Both example files corrected to point at the real existing mechanism — call `prepare_wrap` (MCP) / `anneal-memory prepare-wrap` (CLI) mid-session; the surface read returns the stale-pattern warnings and does not require a follow-up save. Caught by Diogenes review the day after the original snippet shipped.

## [0.3.1] — 2026-05-17

Phantom-re-save fix. `validated_save_continuity` now refuses to run when no wrap is in progress, closing a path where a second save in the same session — with no fresh `prepare_wrap` — would re-run the immune pass against an empty episode set, demote every citation, and inflate the session counter. The wrap is now structurally a once-per-session operation: `prepare_wrap` mints the snapshot, `save_continuity` consumes it, and a save with no snapshot is a hard error.

**Pre-1.0 policy reminder.** anneal-memory is in 0.x; breaking changes between minor *and patch* versions are possible. This release removes one return-dict field — see Breaking changes.

### Breaking changes

- **`validated_save_continuity` refuses a save with no wrap in progress.** Calling `validated_save_continuity` (or the MCP `save_continuity` tool / CLI `save-continuity` subcommand) with no wrap in progress now raises `ValueError("No wrap in progress…")`. "No wrap in progress" means any of: `prepare_wrap` was never called; `prepare_wrap` returned `status="empty"` for a zero-episode session (it cancels the wrap rather than starting one); or the session already completed its wrap (`wrap_completed` clears the snapshot). Previously a no-snapshot call fell through to a `skipped_prepare` path that re-fetched the full episode set and saved anyway — a documented foot-gun: after a completed wrap that set is empty, so graduation ran against zero valid episode IDs and demoted every 2x/3x citation, feedback an agent would "fix" by re-saving (a loop that also incremented `sessions_produced` each pass). A caller that runs `prepare_wrap` but does not check `status` before saving will now get this error on an empty session — guard with `if wrap["status"] == "ready"`. The wrap-state check is a precondition, evaluated *before* continuity-text validation, so a no-wrap save reports "No wrap in progress" rather than a misleading "missing sections" error. The canonical path is unchanged: `prepare_wrap` → compress → `validated_save_continuity`, once per session. Library users driving their own wrap lifecycle via a direct `store.wrap_started(token=…, episode_ids=…)` call are unaffected — that creates a snapshot.
- **`skipped_prepare` removed from `SaveContinuityResult`.** With the refusal above, the field could only ever be `False` — it is removed from the `SaveContinuityResult` TypedDict, the MCP `save_continuity` text response, and the CLI `save-continuity --json` output. Callers reading `result["skipped_prepare"]` will get a `KeyError`; drop the access — there is no longer a skipped-prepare state to report.

### Fixed

- **Phantom re-save inflated the session counter and re-ran the immune pass.** The structural refusal above closes this. The `wrap_token` machinery (minted by `prepare_wrap`, consumed by `wrap_completed`'s compare-and-swap) was already correct — v0.3.1 gates `validated_save_continuity` on the snapshot's presence so the consumed-once semantics are enforced, not merely available.

### Changed — docs

- **README MCP setup reworked; `server.json` updated.** The README's old single MCP config block lacked the `serve` subcommand and covered only one harness. v0.3.1 ships three verified, per-harness config blocks — Claude Code / Cursor / Windsurf (`mcpServers` JSON), Codex (`.codex/config.toml`), and Gemini CLI (`.gemini/settings.json`) — using the explicit `anneal-memory … serve` form, and `server.json` uses `serve` too. Note: bare no-subcommand startup (`anneal-memory --project-name X`) remains fully backward-compatible — `cli.main()` delegates to the server when no subcommand is given. `serve` is the explicit, recommended form, not a fix for a non-launching config.
- **"CLAUDE.md snippet" reframed to "agent-instructions snippet"** across the README, `docs/`, and the `examples/` snippet files, with placement guidance: `CLAUDE.md` for Claude Code, `AGENTS.md` for Codex, `GEMINI.md` for Gemini CLI. The snippet is harness-neutral, so the two example files are renamed to match — `CLAUDE.md.example` → `agent-instructions.example` and `CLAUDE.md.cli.example` → `agent-instructions.cli.example`. A stale "two-layer memory" line in those file headers was also corrected to "four-layer."
- **"Wrap once" guidance added** to both agent-instructions snippets and the README's Session Hygiene section: wrap exactly once per session, and a `save_continuity` report of demoted graduations is the immune system working, not an error to chase with a re-save.

### Test surface

- **704 → 707 tests.** Added `test_phantom_resave_after_completed_wrap_is_refused` (the core regression — a completed wrap followed by a second save raises, with no extra wrap row and no `sessions_produced` increment), `test_empty_prepare_wrap_then_save_is_refused` (an empty `prepare_wrap` is refused on save too), and `test_refusal_precedes_text_validation` (the wrap-state refusal wins over a structure error). The former `skipped_prepare` tests were repurposed — two now assert the refusal, one now exercises the low-level `store.wrap_completed` primitive directly. Cold `validated_save_continuity` / MCP-`save_continuity` call sites across the suite now run `prepare_wrap` first, exercising the canonical pipeline.

## [0.3.0] — 2026-05-01

Deprecation cleanup release. Removes the v0.2.0-deprecated `prepare_wrap_package()` public wrapper and the legacy no-arg form of `Store.wrap_started()`. Tightens both surfaces from runtime DeprecationWarning to call-site enforcement so the canonical pipeline has exactly one valid state machine. Bundles two Diogenes overnight LOWs and seven review-pass fixes from a four-layer code review pipeline (session-code-review + domain-expert + cross-substrate consultation + integration semantics).

**Pre-1.0 deprecation policy reminder.** anneal-memory is in 0.x. Breaking changes between minor versions are expected. Pin tightly (`anneal-memory>=0.2,<0.3`) if you depend on a specific public surface; the v0.2.x → v0.3.0 cycle removed two surfaces that emitted DeprecationWarning for one full minor cycle.

### Breaking changes

- **`prepare_wrap_package()` removed.** The public wrapper was deprecated in v0.2.0 and emitted `DeprecationWarning` directing callers to `prepare_wrap(store, ...)` for one full minor cycle (v0.2.0 → v0.2.3). It is now gone from `anneal_memory.continuity`, `anneal_memory.__init__`, and the package `__all__`. Callers using `from anneal_memory import prepare_wrap_package` or `from anneal_memory.continuity import prepare_wrap_package` will get `ImportError` on upgrade. Migration: use `prepare_wrap(store, *, max_chars=20000, staleness_days=7)` for the canonical pipeline (recommended), or call the private `_build_wrap_package()` helper directly if you genuinely need to construct a package from pre-fetched episodes without touching a store (no API stability guarantee — private symbol).
- **`Store.wrap_started()` signature tightened.** The legacy no-arg form was deprecated in v0.2.0 and emitted `DeprecationWarning("legacy call form")`. v0.3.0 removes the deprecation branch and tightens the signature: `wrap_started(*, token: str, episode_ids: list[str])` — both required keyword-only, no defaults. Calling `store.wrap_started()` with no args, or with only one of the two, now raises `TypeError` at the Python call site. Calling with `token=""` raises `ValueError("token must be non-empty")`. Calling with a non-list `episode_ids` (string, tuple, generator) raises `TypeError("episode_ids must be a list")`. The canonical pipeline (`prepare_wrap` → `validated_save_continuity`) was unaffected throughout the deprecation cycle; this signature tightening only affects callers that bypass the canonical pipeline by calling `wrap_started()` directly. Migration: pass `token=uuid.uuid4().hex, episode_ids=[]` for the empty-snapshot case, or `token=uuid.uuid4().hex, episode_ids=[<ep.id for ep in store.episodes_since_wrap()>]` for the snapshot case (or just call `prepare_wrap(store)` which does both for you).
- **`Store.wrap_started()` audit-log shape.** `wrap_started` audit events now always include `wrap_episode_count` and `wrap_episode_ids` fields (previously conditional — only present when `episode_ids` was non-empty). This restores forensic discrimination: an audit entry with `wrap_episode_count: 0` and `wrap_episode_ids: []` now means "agent explicitly started a wrap with no snapshot content" rather than "audit entry from a legacy version that didn't log these fields." Mixed pre-v0.3.0 / post-v0.3.0 audit logs (e.g. a long-running store upgraded mid-life) require shape-tolerant readers — branch on key presence with default value, not key-presence-as-signal. The asymmetry that justified the conditional logging (legacy no-arg form passed `None` and an empty list looked like the legacy default) no longer applies.

### Fixed — Diogenes overnight review (2 LOWs)

- **`store.py` `Store._batch()` rollback `_conn` guard.** Both rollback sites (`store.py` yield-wrapper at the `except BaseException:` block and the post-commit-failure rollback) called `self._conn.rollback()` inside `try/except sqlite3.Error: pass`. If `self._conn` is `None` (construction-failure path), `rollback()` raises `AttributeError`, which is NOT a `sqlite3.Error` subclass — the swallowing handler doesn't catch it, the `AttributeError` masks the primary exception. Both sites now guard with `if self._conn is not None:` before the rollback. The current invariant ("`_batch()` is unreachable when `_conn` is None") makes this defensive — but the guard preserves error-signal integrity if a future refactor widens the reachable state. The `AttributeError`-masks-primary-exception failure mode is real; the guard prevents it without changing any reachable code path today.
- **`store.py` `StoreError` "Raised by" enumeration drift.** The class-level docstring listed `_db_boundary`-wrapped methods inline and the enumeration omitted `wrap_completed` and `load_wrap_snapshot` (both public, both `_db_boundary`-wrapped, both hit the closed-store guard). v0.3.0 replaces the inline enumeration with a pointer to the canonical source of truth: grep at the call sites (`with self._db_boundary(...)`) — making the enumeration a structural lookup rather than a static list that can drift from the actual surface. The replacement narrative explicitly disambiguates the `_db_boundary`-wrapped subset (closed-store guard + SQLite errors) from file-write surfaces (`save_continuity`, `save_meta`, and their internal helpers `_prepare_continuity_write` / `_prepare_meta_write`) which raise `StoreError` from disk-full / permission failures rather than from the closed-store guard.

### Fixed — review-pass docstring + comment drift

The deprecation removal exposed several stale references to the removed APIs in places review of the API change itself didn't naturally surface. Layer 1+2 of the review pipeline caught these.

- **`load_wrap_snapshot()` docstring drift on Returns vs Raises.** Pre-v0.3.0 the docstring claimed Case 2 ("`wrap_started_at` set, `wrap_token` empty") returned `None` as a tolerated state. The implementation has raised `StoreError` on this state since v0.2.0 (10.5c.4 fix-pass). The docstring is now corrected: returns `None` only for the idle state; raises `StoreError` for partial-state metadata. Adds the explicit note that the canonical encoding for `episode_ids=[]` is the JSON string `"[]"` — accepted as a valid empty snapshot, not flagged as partial state.
- **`load_wrap_snapshot()` StoreError message references removed API.** The raise message named `store.wrap_started() with no arguments` as a possible cause. v0.3.0 removed that API path; the message now correctly names the remaining causes (mid-upgrade v0.1.x database with a stale legacy flag, or a manual metadata edit).
- **`validated_save_continuity` comment references removed API.** The comment in `continuity.py` at the snapshot-load boundary referenced "the 10.5c.4 Layer 1 finding where a caller could reach 'wrap_in_progress=True but snapshot absent' via a direct no-arg `store.wrap_started()` call." The no-arg call path no longer exists. Comment updated to reflect the v0.3.0 state: the API path that produced the partial state is removed; the `load_wrap_snapshot` integrity guard remains as belt-and-suspenders defense for mid-upgrade v0.1.x databases.
- **`_build_wrap_package` docstring used bare `store.wrap_started()` form.** Now uses canonical `store.wrap_started(token=..., episode_ids=...)` — the bare form would raise TypeError under v0.3.0.
- **`docs/library-quickstart.md` migration prose updated.** The deprecation notices for `prepare_wrap_package()` are now historical ("removed in v0.3.0") rather than active deprecation warnings. The canonical pipeline guidance is preserved unchanged.

### Fixed — review-pass code hygiene

- **`Store.wrap_started()` runtime type guard on `episode_ids`.** The signature requires `list[str]` but Python doesn't enforce type hints at runtime. Pre-fix, passing a string, tuple, or generator silently round-tripped through `list(episode_ids)`. The generator case was the load-bearing one: `list(generator)` exhausts the generator, then `len(episode_ids)` in the audit-log payload raises `TypeError` AFTER the SQL writes have already committed — leaving the store in a partial-state with no audit entry. The new explicit `isinstance(episode_ids, list)` guard fails fast at the entry point. The materialized `ids_list = list(episode_ids)` is now built once before the SQL transaction so the SQL path and the audit path see the same in-memory snapshot.
- **`test_prepare_wrap_canonical_pipeline_emits_no_deprecation` filter narrowed.** The regression gate previously caught any DeprecationWarning emitted during the canonical pipeline. Python stdlib upgrades (sqlite3, json, datetime, asyncio) sometimes surface DeprecationWarnings the canonical pipeline transitively touches; the broad gate would flake on those. Now filtered to anneal_memory-specific warnings (`if "anneal_memory" in (w.filename or "")`).

### Test surface

- **708 → 704 tests.** Net delta:
  - **Removed** (7): TestPrepareWrapPackage (9 tests on the deprecated wrapper) replaced 1:1 by TestBuildWrapPackage targeting the private helper (same coverage); TestPrepareWrapPackageDeprecation (7 tests on the deprecation machinery) replaced by 2 tests in TestCanonicalPipelineNoDeprecation (regression gate against any deprecated surface in the canonical pipeline); 3 deleted tests on the legacy `wrap_started()` no-arg form (`test_no_arg_wrap_started_then_canonical_save_raises`, `test_wrap_started_token_without_ids_raises`, `test_wrap_started_ids_without_token_raises`) — premises gone with the legacy form.
  - **Added** (3 structural-invariant tests): `test_wrap_started_missing_args_raises_typeerror` locks Python's required-kwargs enforcement at the call site (regression gate against accidentally re-adding defaults that would re-introduce the partial-state failure mode); `test_wrap_started_empty_token_raises` covers the remaining `ValueError` contract (empty token); `test_wrap_started_non_list_episode_ids_raises` covers the new isinstance guard including the generator atomicity hazard; `test_load_wrap_snapshot_empty_list_round_trip` locks the canonical empty-snapshot encoding round-trip (the whole correctness of `episode_ids=[]` hinges on `"[]"` being truthy in the partial-state guard, and pre-v0.3.0 no test exercised this round-trip — Layer 3 review caught the gap).
  - 12 test sites across `test_audit.py` (4) + `test_continuity.py` (1 + 1 still in the legacy-state-machine block + several new) + `test_store.py` (3) + `test_server.py` (2) + `test_associations.py` (1) rewritten from `with pytest.warns(DeprecationWarning, match="legacy call form"): store.wrap_started()` to canonical `store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])`.
  - All 704 passing.

### Meta — review-pipeline calibration

The four-layer review pipeline (session-code-review + domain-expert + cross-substrate consultation + integration semantics) caught two non-trivial mechanism-accuracy errors *in the v0.3.0 docstring rewrites themselves* — exactly the failure mode the v0.2.3 calibration finding (`feedback_consultation_blind_to_mechanism_accuracy_errors_in_code_describing_prose`) warned about. Layer 2 (domain expert) caught the first: the rewritten StoreError docstring claimed "the canonical list of wrapped operations is the StoreOperation Literal," but the Literal includes file-write operation identifiers that are NOT `_db_boundary`-wrapped. Layer 3 (Complement) caught the second: after Layer 2's fix, the docstring still claimed file-write ops "have their own bullets above" — true for `save_continuity` and `save_meta`, false for the `_prepare_*_write` internal helpers. Both fixes shipped in this release.

Pattern lesson: when a previous release ships a calibration finding about a specific failure mode, the next release that touches the same surface must explicitly re-verify that surface against the failure mode. Consultation review is necessary but not sufficient for prose-describing-code — code-level verification (open the named function, confirm prose matches) remains non-replaceable. v0.3.0 ran two rounds of code-level verification on every docstring claim about code mechanism in the diff; the second round caught the surviving error from the first.

## [0.2.3] — 2026-04-30

Mechanism-accuracy precision pass on top of v0.2.2's positioning expansion. Two doc-only fixes from Diogenes overnight review of v0.2.2 (commit `1f8d82c`). No public API changes. No behavior change. Drop-in upgrade from v0.2.2.

### Fixed

- **README § Memory poisoning resistance — point 2 mechanism description was wrong.** v0.2.2 shipped point 2 as *"Anti-inbreeding catches sustained near-duplicate poisoning. ... the explanation-overlap check rejects citations whose content is too similar to the graduation claim — sustained poisoning that just repeats itself doesn't accumulate evidence weight."* The actual `check_explanation_overlap(explanation, episode_content)` function in `graduation.py:230` does the opposite comparison: it requires at least 2 meaningful words from the **explanation** to appear in the cited **episode's content**, catching ungrounded/fabricated explanations rather than near-duplicate content. v0.2.2's prose conflated the explanation-overlap check (anti-fraud) with citation-reuse caps in `detect_citation_gaming` (anti-repetition). Point 2 now describes what the code actually does: *"Explanation-grounding check rejects ungrounded citations."* Heading and mechanism description both corrected; the security argument is preserved (poisoned trajectories where the attacker controls graduation-claim text but cannot rewrite the cited episode body still fail this check) but the framing is now anti-fraud rather than anti-repetition.
- **`StoreError` class "Raised by" enumeration was missing the cross-method closed-store guard.** Every `_db_boundary`-wrapped public method (`record`, `get`, `delete`, `recall`, `episodes_since_wrap`, `status`, `wrap_started`, `wrap_cancelled`, `get_wrap_started_at`, `get_wrap_history`, `record_associations`, `decay_associations`, `get_associations`, `get_association_context`, `association_stats`, `prune`) raises bare `StoreError("Cannot {operation} on a closed store", operation=..., path=...)` via the boundary's pre-yield closed-state check (`store.py:2397`). v0.2.2's docstring documented `_db_boundary`'s `StoreDatabaseError` behavior but omitted this parallel `StoreError` path; callers writing `except StoreDatabaseError:` around a method on a possibly-closed store would miss the closed-store guard. Docstring now enumerates the wrapped methods and explicitly notes that `StoreDatabaseError` is NOT raised on this path because no SQL ran.

### Pattern note

Both fixes are siblings of the v0.2.1/v0.2.2 docstring-drift family at the same surface (parallel docstrings within `store.py`). Same generalization stands: when fixing a docstring-drift bug, check parallel docstrings + class-level enumerations for the same class of error before declaring fix complete.

### Meta — calibration finding

Both v0.2.2 sections that needed correction here passed full 3-agent consultation review (complement + contrarian + anansi) before commit. The reviewers caught calibration over-claims (eTAMP "structural defense" → "structural inference"; HeLa-Mem "convergent" → "adjacent"; Article 12 "increasingly read as" → predictive hedge) but did NOT catch that point 2 described the wrong code mechanism — because consultation agents do prose review, not code review. Operational lesson: for prose that describes implementation mechanisms (Security/§-Validation/§-Audit sections, "the X check rejects Y" claims), consultation is necessary but not sufficient. Code-level verification — opening the named function and confirming the prose matches — is non-replaceable. Saved as a calibration finding in flow's feedback memory; future docs-touching sessions on this codebase route prose-describing-code through both gates.

## [0.2.2] — 2026-04-29

Documentation precision pass — public README positioning expansion + StoreError docstring completeness fix. No public API changes. No data migration. Drop-in upgrade from v0.2.1.

### Added — README positioning sections

- **Security § Memory poisoning resistance.** New subsection citing the eTAMP attack class ("Poison Once, Exploit Forever," Zou et al., [arXiv:2604.02623](https://arxiv.org/abs/2604.02623), April 2026 — environment-injected memory poisoning against ChatGPT Atlas + Perplexity Comet + OpenClaw, 32.5% ASR on GPT-4-mini) and the three-mechanism partial defense the architecture provides: single-shot poisoning stalls at 1x (no continuity-layer influence without independent citations), anti-inbreeding catches sustained near-duplicate poisoning, SHA-256 audit trail provides forensic surface. Explicit "structural inference, not empirical defense — anneal-memory has not been tested against eTAMP directly" disclaimer; sustained adversarial campaigns with diverse contaminated trajectories can still graduate (the immune system bounds *cost* of poisoning attacks, not the possibility).
- **Consolidation Landscape § April 2026 adjacent architectures.** Names HeLa-Mem (Zhu et al., [arXiv:2604.16839](https://arxiv.org/abs/2604.16839), ACL 2026 accepted, explicit Hebbian + Reflective Agent) and GAM (Wu et al., [arXiv:2604.12285](https://arxiv.org/abs/2604.12285), April 2026 preprint, hierarchical graph-based — *not* classical Hebbian). Distinguishes by architecture-class AND peer-review status. Both decouple encoding from consolidation; neither has citation-validated quality gates. The differentiator is increasingly *what gates the consolidation*, not whether consolidation happens.
- **Compliance § Provenance vs timestamps.** Descriptive distinction between timestamp-only logs and provenance chains for Article 12 traceability. anneal-memory ships at the provenance-chain level (SHA-256-chained audit + citation-required graduation). Predictive hedge: as regulatory guidance and case law develop through August 2026 enforcement and after, this distinction may become a differential compliance gate. AWS AgentCore reference date-stamped to "April 2026 architecture" so the contrast doesn't bind to a moving target.

### Fixed — Diogenes overnight review (2 LOWs)

- `store.py` `StoreError` class "Raised by" enumeration was incomplete. Documented `Store.save_continuity`, `Store.save_meta`, `Store.load_wrap_snapshot`; was missing `Store.wrap_completed` (raises bare `StoreError` when `episode_ids` exceeds the SQLite IN-clause variable limit at line 1544) and `Store.close` (raises bare `StoreError` when called inside an active `_batch()` context at line 3006). Both are public methods callers invoke directly. Trailing summary line widened from "file-write + integrity paths" to "file-write + integrity + invariant-guard paths" to accurately reflect the close() guard.
- `store.py` `close()` Raises section documented only `StoreDatabaseError`. Now also documents the `StoreError` path raised when called inside `_batch()`, including caller guidance to widen `except StoreDatabaseError:` to `except StoreError:` if the guard surface matters to error handling.

### Pattern note

Both LOWs are siblings of the v0.2.1 `_db_boundary` docstring drift fix — same family (parallel docstrings within the same file) at different surfaces (class-level enumeration vs method-level Raises). Generalizes: when fixing a docstring-drift bug, check parallel docstrings + class-level enumerations for the same class of error before declaring fix complete.

### Meta

The README positioning sections went through 3-agent consultation review (complement + contrarian + anansi) before commit. Initial drafts over-claimed on multiple axes — calibrations applied: eTAMP "structural defense" → "structural inference, not empirical defense"; HeLa-Mem + GAM "convergent validators" → "adjacent architectures"; Article 12 "increasingly read as" → descriptive distinction + predictive hedge. All three claims are framed as inferential-rather-than-empirical; targeted empirical evaluation (e.g., direct eTAMP variant testing) is on the future-work surface, not in this release.

## [0.2.1] — 2026-04-14

Documentation-verification pass + tooling hardening. Every one of the 12 framework integration guides has now been exercised end-to-end against a live `pip install` of the framework; every guide header is pinned with a "Verified against" line. Combined with 10.5d's prior run of the top 5 (LangGraph, CrewAI, OpenAI Agents SDK, Pydantic AI, smolagents), the final hit rate across all 12 guides was 9/12 had load-bearing drift — 15 integration bugs total fixed between v0.2.0 and v0.2.1.

No public API changes. No data migration. Drop-in upgrade from v0.2.0.

### Fixed — framework integration guides

- **google-adk.** `BaseMemoryService.search_memory` signature was wrong — the real ADK protocol is `(*, app_name: str, user_id: str, query: str) -> SearchMemoryResponse` (keyword-only three-tuple), not `(query) -> dict`. `MemoryEntry.content` is a `google.genai.types.Content` wrapper, not a plain string. Consumer-side `tool_context.search_memory(query)` returns `SearchMemoryResponse` with a `.memories` attribute, not a dict with `"results"`. Rewrote the `AnnealMemoryService` example and the `tool_context.search_memory` usage snippet against live `google-adk 1.30.0`. Verified with a real `MemoryEntry` round-trip.
- **llamaindex.** `BaseMemoryBlock.name` is a required field; guide's `AnnealMemoryBlock` failed to declare it and raised `ValidationError` at construction. `_aput` signature drift — real API is `_aput(self, messages: list[ChatMessage]) -> None` (a list of messages, no `**kwargs`). Guide had `_aput(self, message, **kwargs)` singular, which would have silently no-op'd on every flush (`hasattr(list, "content")` is False) and recorded zero episodes. Verified with a real `ChatMessage` list round-trip against `llama-index-core 0.14.20`.
- **haystack.** `Tracer.trace` signature missing `parent_span` — real protocol is `(operation_name, tags=None, parent_span=None)` and Haystack internals pass it as a kwarg; guide's two-arg signature would have raised `TypeError` on first real invocation. Guide's custom tracer was also missing `current_span()` (abstract on base `Tracer`) and the span class was missing `set_tags` / `raw_span` / `get_correlation_data_for_logs` (Haystack internals call all of them). `AgentBreakpoint` API was completely wrong — guide used `AgentBreakpoint(break_after_agent_step=3)` which is not a real kwarg; the real dataclass is `AgentBreakpoint(agent_name: str, break_point: Breakpoint | ToolBreakpoint)`. Rewrote the breakpoint example with the correct `Breakpoint(component_name, visit_count)` wrapper. Verified against `haystack-ai 2.27.0`.
- **camel-ai.** `TaskDecomposedEvent` has no `task_id` field — a decomposition describes the edge from a parent task into its children, so the real fields are `parent_task_id` and `subtask_ids`. Guide accessed `event.task_id` which would have raised `AttributeError` the first time a workforce decomposed a task. Rewrote the `log_task_decomposed` recording to surface `parent_task_id` + the list of `subtask_ids`. Verified with all 11 `WorkforceCallback` abstract methods implemented and real event objects against `camel-ai 0.2.90`.

### Verified clean (no drift)

- **autogen / ag2** — verified against `ag2 0.11.5`. All three hooks (`update_agent_state`, `process_all_messages_before_reply`, `process_message_before_send`) fire with the exact signatures the guide uses. Confirmed against `ConversableAgent._process_message_before_send` source.
- **dspy** — verified against `dspy 3.1.3`. All 5 `BaseCallback` lifecycle hooks, `dspy.configure(callbacks=[...])`, `ChainOfThought` / `ReAct` / `Retrieve` / `LM` / `MIPROv2` surface, and the `MemoryAwareRAG` subclass pattern all verified. `dspy.Module` tracks sub-modules without `super().__init__()`.
- **anthropic-agents (claude-agent-sdk)** — verified against `claude-agent-sdk 0.1.59`. `ClaudeAgentOptions(setting_sources, hooks)`, `HookMatcher(hooks=[callable])`, async hook callback signature, all four hook event names (`Stop`, `PostToolUse`, `PreCompact`, `UserPromptSubmit`) verified against the real `Literal` union, `query(prompt, options)` signature, `Store.status().episodes_since_wrap` accessor.

### Fixed — Diogenes overnight review (3 LOWs)

- `store.py` `_db_boundary` docstring opening line drift. Said "any `sqlite3.Error` subclass"; implementation catches `sqlite3.DatabaseError` specifically (`InterfaceError` API-misuse bugs propagate bare by design — documented lower in the same docstring). Opening line now matches implementation.
- `store.py` `close()` inside `_batch()` context. Previously raised `"Cannot batch_commit on a closed store"` which attributed the failure to the wrong operation. Added explicit guard at top of `close()` that raises `StoreError("Cannot close() while inside _batch() context", operation="close")`.
- `pyproject.toml` `[tool.pytest.ini_options]` gained `filterwarnings = ["error::DeprecationWarning"]`. Local dev has always caught `DeprecationWarning` via `-W error`; CI did not enforce the same gate. All 707 tests remain green with the flag set — CI now catches any deprecation regression the dev environment would catch.

### Internal notes

- `assert`-for-mypy-narrowing count held at 3 sites (`continuity.py:505`, `continuity.py:897`, `server.py:153`). No current risk (`python -O` is uncommon in this codebase's deployment). Gate: if this reaches 5+ sites, evaluate whether `if not X: raise StoreError(...)` is cleaner than the assert idiom.
- `StoreOperation` Literal unchanged from v0.2.0 (25 values). The 10.5c.6 drift test still runs on every CI matrix job.

### Meta

The v0.2.0 → v0.2.1 delta is almost entirely "documentation drift caught by exercising the docs against reality." This reinforces the framework-guide maintenance cadence committed in v0.2.0: every ~8 weeks OR on a major framework release, whichever comes first. 12-of-12 guides now have pinned version headers, so the next verification pass can diff against a concrete baseline instead of reading the prose cold.

## [0.2.0] — 2026-04-14

Library-first release. The library is now the canonical product; MCP server and CLI are thin adapters that delegate to the same pipeline. Every public integration guide was exercised against a live `pip install` before release (Session 10.5d). Substantial hardening of the wrap pipeline: session-handshake token closes the prepare/save TOCTOU window, two-phase file/DB commit survives crashes in every intermediate state, all SQLite failures surface through a typed exception hierarchy with pickle-safe cross-process retry dispatch.

### Breaking changes

- **Engine removed.** The automated compression engine is gone. Compression is cognition — it must involve the agent's own judgment, not a delegated "engine" LLM. Every access pattern (library, MCP, CLI) now runs the same agent-driven pipeline: `prepare_wrap(store)` → agent compresses → `validated_save_continuity(store, text, ...)`. If you were importing or subclassing `Engine`, it no longer exists; rewrite to the canonical pipeline.
- **Exception hierarchy rebuilt.** `StoreError` no longer subclasses `OSError`. New hierarchy:
  - `AnnealMemoryError(Exception)` — library base, catches everything
  - `StoreError(AnnealMemoryError)` — file/path failures (continuity write, meta sidecar, tmp sidecar)
  - `StoreDatabaseError(StoreError)` — SQLite failures (locked DB, disk full, corruption, integrity violations after retries)
  Code that caught `except OSError` on store operations must migrate to `except StoreError` or `except AnnealMemoryError`. Code that caught `except StoreError` continues to work unchanged (it now catches both file-origin and DB-origin failures via the subclass relationship). We deliberately do not mirror PEP 249 / DB-API 2.0 — anneal-memory is a library consuming a database, not a driver.
- **`validated_save_continuity` return shape.** `wrap_result` is now a plain `dict[str, Any]` (via `dataclasses.asdict`) instead of a `WrapResult` dataclass. The entire `SaveContinuityResult` is JSON-serializable top-to-bottom. Library users who want the typed object can reconstruct it via `WrapResult(**result["wrap_result"])`.
- **`Store.wrap_started()` signature.** The no-arg form now emits `DeprecationWarning`. Canonical form adds keyword-only `token` + `episode_ids` parameters, used by the library pipeline to persist the frozen wrap snapshot.
- **`prepare_wrap_package` deprecated.** The pure helper still works but emits `DeprecationWarning`. The canonical entry point is `prepare_wrap(store, *, max_chars=None, staleness_days=None)` which runs the full pipeline: snapshot freezing, handshake token, wrap lifecycle. Scheduled for removal in v0.3.0.

### Added

- **Library canonical + thin transport adapters.** `anneal_memory.continuity` holds the canonical `prepare_wrap` and `validated_save_continuity` pipelines. MCP server and CLI transports parse their transport-native inputs, call the library, and format their transport-native outputs. A cross-transport parity test locks equivalence as a structural invariant — any future drift between the three access patterns breaks CI. This was triggered by Diogenes catching the `validated_save_continuity` implementation diverging from MCP/CLI 12 hours after v0.1.9's `10.5c` doc migration shipped.
- **`Store.get_wrap_history() → list[WrapRecord]`** — public read API for wrap history. Replaces the prior private `Store._conn` access in the history/diff/stats/export CLI subcommands.
- **`Store.load_wrap_snapshot() → WrapSnapshot | None`** — returns the frozen wrap-in-progress snapshot (token + episode IDs) or `None` on the legacy skipped_prepare path. Raises `StoreError` on partial-state integrity failures. External callers can use it for stuck-wrap diagnostics.
- **`Store.get_wrap_started_at() → str | None`** — public read-only accessor for the currently-in-flight wrap timestamp. Used by the new `wrap-status` CLI subcommand.
- **`format_wrap_package_text(result) → str`** — canonical text formatter for the wrap package, extracted from the CLI transport so library users and custom transports can reuse it.
- **`today` parameter on `validated_save_continuity`** — optional deterministic date override for test/experiment runs. Defaults to wall-clock `date.today().isoformat()`.
- **`wrap_token` parameter on `validated_save_continuity`** — optional keyword for explicit commit-atomic verification. When the caller round-trips the token from the prior `prepare_wrap` response, a mismatch raises `ValueError`. Without the token, the frozen-snapshot filter still applies because the library consults the persisted snapshot whenever it's present.
- **Session-handshake token (`10.5c.4`).** `prepare_wrap` mints `uuid.uuid4().hex` and persists it alongside the frozen episode-ID list in store metadata via `Store.wrap_started(token=..., episode_ids=...)`. `validated_save_continuity` filters its re-fetched episode set down to the snapshot and verifies the token via compare-and-swap `UPDATE` inside `wrap_completed`. Episodes recorded between prepare and save stay with `session_id IS NULL` and appear in the NEXT wrap's compression window — no data loss, no silent absorption. Transports round-trip the token: MCP via `Wrap token: <hex>` trailer + `wrap_token` tool arg with JSON schema pattern constraint `^[0-9a-f]{32}$`; CLI via `Wrap token: <hex>` trailer + `--wrap-token` flag.
- **Audit chain-of-custody enrichment.** New audit fields on wrap lifecycle events: `wrap_token` on all three (`wrap_started`, `wrap_cancelled`, `wrap_completed`), plus `wrap_episode_ids` + `wrap_episode_count` on `wrap_started` and `wrap_cancelled`. The audit trail alone can now reconstruct "which episodes went into wrap #N" by matching tokens — useful for cross-process forensics.
- **Two-phase commit pipeline (`10.5c.5`).** `validated_save_continuity` is now fully transactional across continuity.md + meta.json + SQLite DML:
  - New `Store._batch()` context manager accumulates DML inside a single SQLite transaction and defers audit events until after commit.
  - `Store._prepare_continuity_write(text, token_hex)` and `Store._prepare_meta_write(meta, token_hex)` write tmp sidecars with uuid-paired suffixes (`<stem>.<12hex>.md.tmp` / `<stem>.<12hex>.json.tmp`) so concurrent writers cannot collide and operators can group tmp files by prefix on recovery.
  - `Store._fsync_dir(path)` POSIX durability helper fsyncs the containing directory after `os.replace()` so crashes don't revert externalized filenames.
  - `PRAGMA synchronous=FULL` on connection init so `commit()` fsyncs the WAL — required for the 2PC "DB commit ⇒ durable" invariant.
  - DB commit happens BEFORE the file renames. Any crash before commit → full rollback (DB reverts, tmp sidecars can be left or cleaned). Any crash after commit → operator recovery via the preserved tmp sidecars (they are NOT unlinked on post-commit failure paths).
  - Startup orphan detection emits `warnings.warn(UserWarning, ...)` for any orphan tmp files from prior crashed pipelines, grouped by wrap_token prefix, with ready-to-copy `mv` recovery commands. In-flight tmp files matching the currently-active `wrap_token` are filtered out to avoid false positives during another writer's batch window.
  - macOS durability caveat documented: `os.fsync` is weaker than Linux; true durability on macOS would need `fcntl(F_FULLFSYNC)`. (Correction 10-11: the claim here that stdlib doesn't expose it was false; `fcntl.F_FULLFSYNC` exists on macOS.)
  - `record()` and `delete()` are now batch-aware (check `_defer_commit` + route audit through `_audit_log`). Outside a batch their behavior is unchanged.
- **SQLite error wrapping (`10.5c.6`).** `Store._db_boundary(operation)` context manager wraps every SQLite-touching block in every public Store method. Any `sqlite3.DatabaseError` escaping the block (including `OperationalError`, `IntegrityError` after retry exhaustion, `DatabaseError`) surfaces as `StoreDatabaseError` with the underlying exception attached via `__cause__`. The boundary catches `sqlite3.DatabaseError` specifically — not `sqlite3.Error` — so `InterfaceError` API-misuse programming bugs propagate bare with accurate stack traces. `StoreOperation` `Literal` expanded from 4 values to 25 (one per wrapped method); a CI drift test grep-scans `store.py` for every `_db_boundary()` + `operation=` literal and cross-references against `typing.get_args(StoreOperation)` with bidirectional equality assertion — structural drift protection, not discipline.
- **`cause_type_name: str | None`** on `StoreError` / `StoreDatabaseError`. Populated at raise time with `type(exc).__name__` and survives pickle / `copy.deepcopy`. Callers who need to branch on "retryable OperationalError vs non-retryable IntegrityError" after the exception has crossed a process boundary can dispatch on this string. `__cause__` does NOT survive pickle (standard Python limitation) — `cause_type_name` is the pickle-safe bridge.
- **Single generic pickle reconstructor.** `_reconstruct_store_error(cls, ...)` replaces parallel per-subclass functions. Adding new `StoreError` subclasses no longer requires writing a new reconstructor.
- **Idempotent `close()`.** `Store.close()` uses a `_closed: bool` flag with post-close hierarchy guard. Calling `close()` multiple times is safe. We deliberately do NOT null `_conn` — doing so caused an earlier regression where post-close calls raised bare `AttributeError` before reaching the `_db_boundary`, bypassing the hierarchy contract.
- **Three operator-surface CLI subcommands for stuck-wrap recovery:**
  - `anneal-memory wrap-status` — shows current wrap lifecycle state (idle / in-progress, token, started_at).
  - `anneal-memory wrap-cancel` — cancels an in-progress wrap and clears the snapshot.
  - `anneal-memory wrap-token-current` — prints the currently-active wrap_token for scripted recovery flows.
- **CLI: 24 total subcommands.** Operator surface (status, integrity, export, import, history, diff, stats, wrap-status, wrap-cancel, wrap-token-current) plus agent-driven compression (`prepare-wrap`, `save-continuity`) plus the standard episode CRUD and associations/Hebbian/limbic queries. `CLAUDE.md` snippet teaches agents the full cognitive workflow.
- **Framework integration guides verified against live packages (`10.5d`).** Every one of the 12 integration guides has been pinned to a real version and the top 5 were exercised end-to-end with `pip install` + working example code:
  - **LangGraph / LangChain** — verified clean against `langchain 1.2.15` + `langgraph 1.1.6`
  - **CrewAI** — verified against `crewai 1.14.1`; fixed 2 load-bearing bugs (`event.result_summary` → `event.output.raw`, `event.worker_id` → `event.output.agent`) that had silently broken multi-agent attribution
  - **OpenAI Agents SDK** — verified against `openai-agents 0.13.6`; fixed 2 bugs (`response.output[i].text` single-level traversal → nested `item.content[j].text`, `tool.name` unconditional access → `getattr` with class-name fallback for hosted tool types)
  - **Pydantic AI** — verified against `pydantic-ai 1.81.0`; fixed 6 bugs (`wrap_run` attribute → `run`, all hook callbacks keyword-only after `ctx`, param renames `request_ctx` → `request_context` and `tool_call` → `call`, `WrapRunHandler` is zero-arg, `@Agent.tool` class-level decorator replaced with plain function)
  - **smolagents** — verified against `smolagents 1.24.0`; fixed 1 bug (`agent.model([{dict}])` → `agent.model.generate(messages=[ChatMessage(...)])`)
- **TypedDict return shapes.** `PrepareWrapResult`, `SaveContinuityResult`, `WrapPackageDict`, `StalePatternDict`, `WrapSnapshot`. Library users get autocomplete and mypy-level key-typo detection; transport adapters can annotate their boundaries precisely. Drift tests assert the declared keys match the runtime dict keys.

### Changed

- **Tmp sidecar filenames now include unique uuid suffixes** (`<stem>.<12hex>.md.tmp`). Previous naming would collide under concurrent writers.
- **Atomic-write invariant widened.** The broad-cleanup path now fires on `finally`, not just `except OSError` — non-OSError failures no longer leave orphan tmp files.
- **`get_wrap_history` legacy swallow tightened.** Still silently returns `[]` for "no such table" (legacy path preserved), but any other database failure now surfaces as `StoreDatabaseError` with `operation="get_wrap_history"` instead of bare `sqlite3.OperationalError`.
- **Structured context on transport-surfaced errors.** MCP `server.py` and CLI `cli.py` both catch `StoreError` and surface `.operation` / `.path` context in their transport-native error payloads.
- **Constructor wrap.** `Store.__init__` wraps `connect` + PRAGMAs + `_init_schema` + `_warn_orphan_tmp_files` in `_db_boundary("schema_init")` with a local try/except so orphan detection failure doesn't abort construction.
- **Tombstone description corrected.** `integrity.py`'s `delete_episode` integrity description + `Store.delete()` docstring rewritten with the honest field list + GDPR framing + opt-out pointer. Regenerated `tool-integrity.json` + regression test.
- **`_tool_status()` audit health visibility.** New `AuditTrail.stats()` + 4 new `StoreStatus` fields expose audit chain length / verification state / last-event timestamp via both the MCP `status` tool and the CLI `status` subcommand.

### Fixed

- **Diogenes: `test_carried_forward_not_validated skipped_non_today`** — assertion tightened to the invariant it was supposed to guard.
- **Diogenes: CLI `--wrap-token` format validation** — `_WRAP_TOKEN_RE` moved from `server.py` to `store.py`, imported into both transports (fixes cli→server import inversion).
- **`close()` nulling `_conn` regression.** An earlier iteration of the close-idempotency work nulled `self._conn`, which meant post-close calls raised bare `AttributeError` before reaching the hierarchy. Replaced with the `_closed` flag approach that preserves the hierarchy contract.
- **Replay race on wrap commit (L3 codex).** Verify-then-act sequence between `Store.load_wrap_snapshot()` and `Store.wrap_completed()` had a concurrent-replay window. Moved the verify INTO the commit's atomic boundary as a compare-and-swap `UPDATE` inside `wrap_completed`.
- **Auto-prune regression in 2PC.** The commit-ordering change briefly made the post-wrap auto-prune run before the DB commit, which could silently drop episodes on crash. Moved auto-prune to its correct phase.
- **Residual-window data loss in 2PC.** Early Pass-1 of the two-phase commit had a window between file rename and DB commit where a crash could leave the file visible with no DB record. Closed by flipping the phase ordering (DB commit first, then file rename).
- **Recoverability-identity pairing (L3 codex).** Pre-fix, multiple crashed wraps produced unpaired `.md.tmp` + `.json.tmp` files with no way to group them for operator recovery. The new uuid suffixes are derived from the `wrap_token`, so one deterministic batch_id pairs both tmp files — a single structural fix eliminated three surface-level symptoms (pairing + false-positive warnings + warning-text accuracy).

### Test coverage

- **707 passing tests** (from 514 at v0.1.9 — net +193 across the v0.2.0 arc).
- Full 5-review-pass on 10.5c.6: L1 session-code-review (11 findings) + L2 Python stdlib/exception design expert (10) in parallel + L3 3-agent consultation (10) + L3.5 codex post-fix (3, including a HIGH regression the fix itself introduced) + L4 integration semantics (21/21 pass). All 34 findings addressed before release.

### Session lineage

v0.1.9 → v0.2.0 arc: sessions 10.5a (core CLI) → 10.5b (extended CLI + engine removal) → 10.5c (library-first positioning) → 10.5c.1 (rule-of-three elimination) → 10.5c.2 (doc canonical-entry migration) → 10.5c.3 (exception hierarchy + TypedDict) → 10.5c.4 (session-handshake token) → 10.5c.4a (operator surface) → 10.5c.5 (two-phase commit) → 10.5c.6 (SQLite error wrapping) → 10.5d (framework integration verification).

---

## [0.1.9] — 2026-04-08

Pre-v0.2.0 stability release. `delete_episode` MCP tool, README rewrite (grounding thesis + production failures), security Layer 2 (host-verifiable manifest resource), Diogenes warmup fixes.

## [0.1.8] — 2026-04-07

Hebbian associations (v2 Deep Hebbian — co-citation during consolidation) + limbic layer (affective state tagging on associations).

## [0.1.6] — 2026-04-03

Hardening release.

## [0.1.5] — 2026-04-02

Compliance layer: hash-chained JSONL audit trail, weekly rotation, actor identity, content-hash-only (GDPR-compatible), `on_event` callback.

## [0.1.0] — 2026-04-01

Initial PyPI release. Two-layer memory (episodic SQLite + continuity markdown), graduation pipeline, immune system, MCP server (stdio transport, newline-delimited JSON).

[0.2.0]: https://github.com/phillipclapham/anneal-memory/compare/v0.1.9...v0.2.0
[0.1.9]: https://github.com/phillipclapham/anneal-memory/releases/tag/v0.1.9
[0.1.8]: https://github.com/phillipclapham/anneal-memory/releases/tag/v0.1.8
[0.1.6]: https://github.com/phillipclapham/anneal-memory/releases/tag/v0.1.6
[0.1.5]: https://github.com/phillipclapham/anneal-memory/releases/tag/v0.1.5
[0.1.0]: https://github.com/phillipclapham/anneal-memory/releases/tag/v0.1.0
