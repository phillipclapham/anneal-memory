---
name: wrap
description: Wrap the session into anneal-memory. Use when the user says the session is ending ("wrap up", "save memory", "we're done") or asks to update the memory file. Runs prepare_wrap, rewrites the memory file in a fresh context, then save_continuity.
---

# Wrap a session into anneal-memory

The memory file ("continuity") is rewritten once per wrap step from the old file plus one calendar day of episodes. Do the steps in order. Do not narrate the tool calls to the user; tell them the result.

1. **Call `prepare_wrap`.** It opens one step: the oldest day of episodes not yet wrapped. It returns the facts of the step, a **wrap token** and a **prompt**.
   - If it reports no episodes, there is nothing to do. Say so and stop.
   - If it says the wrap downgraded to capture-only, nothing is lost. Tell the user what the message says: how many episodes are waiting and the one command that lets a session consolidate (`anneal-memory baton claim NAME`). Consolidating is the operator's act. Never claim the baton yourself, and stop here.
   - If it refuses because a wrap is already in progress, call `status` first. A wrap that began moments ago may be a live peer session. Do not call `wrap_cancel` unless the user tells you to.
2. **Run the prompt in a fresh context**, with the prompt text and nothing else. In Claude Code that means a subagent that you give only the prompt, with no tools. Do not run it in your own conversation (you carry the whole session with you), and do not add your own commentary to the prompt.
3. **Call `save_continuity`** with the subagent's **whole reply** as the text and the wrap token from step 1. The reply is the complete new memory file, not a diff and not a summary of changes.
4. If the save is refused, nothing was written and the step is still open. The refusal says why (empty, over the character limit, or not the step that was opened). If it says what to append to the prompt on a retry, do that, run the step again and save again.
5. If the save result says more days are waiting (`pending_count` or `steps_remaining` not zero), prepare again and repeat. A catch-up over several days is several steps in order, never one merged log.

A second save with no fresh `prepare_wrap` is refused by design.

Before any architectural decision, design choice or rule change, call `recall` on the area first and use what comes back. If nothing relevant returns, say that recall came back empty.
