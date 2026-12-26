# LangGraph / LangChain Integration

anneal-memory integrates with LangGraph through **middleware** — the recommended extension mechanism in LangChain 1.0+. Middleware hooks fire at agent and model lifecycle boundaries, giving you full control over when to record, recall, and compress memory.

> Both examples were run in December 2026 against `langchain` 1.7.1 / `langgraph` 1.3.6 / `langchain-core` 1.9.6 (Python 3.14) and `langchain` 1.4.10 / `langgraph` 1.2.25 (Python 3.10), with a scripted fake chat model in place of `ChatAnthropic`: a tool-trust episode stays out of the system prompt, a miss clears the last match, block-list user content recalls, a tool-only reply records its calls, and the callback records the tool's content.

## Install

```
pip install anneal-memory langchain langgraph langchain-anthropic
```

## Integration Pattern

LangGraph's `AgentMiddleware` provides four lifecycle hooks:

| Hook | Fires | anneal-memory use |
|------|-------|-------------------|
| `before_agent` | Once, before agent loop starts | Load continuity, inject memory context |
| `before_model` | Before each LLM call | Enrich prompt with recalled episodes |
| `after_model` | After each LLM response | Record agent decisions/observations as episodes |
| `after_agent` | Once, after agent loop ends | Trigger wrap sequence |

## Complete Example

```python
from anneal_memory import Store, EpisodeType, prepare_wrap, validated_save_continuity
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from typing_extensions import NotRequired


class MemoryState(AgentState):
    # The graph keeps only declared keys: an undeclared one returned by a hook is dropped.
    memory_context: NotRequired[str]
    recalled_context: NotRequired[str]


class AnnealMemoryMiddleware(AgentMiddleware):
    """Lifecycle middleware that gives LangGraph agents persistent memory."""

    state_schema = MemoryState

    def __init__(self, db_path: str, project_name: str):
        self.store = Store(db_path, project_name=project_name)

    def before_agent(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Load continuity at session start."""
        continuity = self.store.load_continuity()
        if continuity:
            # Inject memory context into agent state
            return {"memory_context": continuity}
        return None

    def before_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Recall relevant episodes before each LLM call."""
        # The latest user message: after a tool call the last message is the
        # tool's reply. .text, not .content: content can be a list of blocks.
        users = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
        if users:
            query = users[-1].text[:100]
            # No text to search by (an image alone): an empty keyword would
            # return whatever is newest.
            found = self.store.recall(keyword=query, limit=5).episodes if query.strip() else []
            # Only the agent's and the operator's own episodes go into the
            # system prompt. Episodes recorded with trust "tool" or "external"
            # are relayed content: read as instructions they could steer the
            # model, so they stay out (pass them as labelled data if you need them).
            trust = self.store.effective_trust_map(ep.id for ep in found)
            context = "\n".join(
                f"[{ep.type.value}] {ep.content}"
                for ep in found
                if trust.get(ep.id, "agent") in ("agent", "operator")
            )
            # "" on a miss: the state keeps the key, and the last match would
            # otherwise reach every later call.
            return {"recalled_context": context}
        return None

    def wrap_model_call(self, request, handler):
        """Put the memory in the system prompt: state alone never reaches the model."""
        memory = [request.state[k] for k in ("memory_context", "recalled_context") if request.state.get(k)]
        if memory:
            prompt = "\n\n".join(([request.system_prompt] if request.system_prompt else []) + memory)
            request = request.override(system_message=SystemMessage(content=prompt))
        return handler(request)

    def after_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Record the agent's response as an episode."""
        messages = state.get("messages", [])
        if messages:
            last = messages[-1]
            # .text, not .content: a tool-calling reply's content is a list of blocks
            content = last.text if hasattr(last, "text") else str(last)
            # A reply that only calls tools has no text: record the calls.
            if not (content and content.strip()) and getattr(last, "tool_calls", None):
                content = "Called " + ", ".join(
                    f"{call['name']}({call['args']})" for call in last.tool_calls
                )
            if content and content.strip():
                # Determine episode type from content
                self.store.record(content[:500], EpisodeType.OBSERVATION)
        return None

    def after_agent(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Run the wrap sequence at session end."""
        # One step per day of waiting episodes. Each step's prompt runs in a
        # fresh context: a plain chat-model call with this system and user
        # message and nothing from the agent's conversation. `llm` is any
        # LangChain chat model you have configured.
        while True:
            wrap = prepare_wrap(self.store)
            if wrap["status"] != "ready":
                break
            step = wrap["step"]
            reply = llm.invoke([("system", step["system"]), ("user", step["user"])])
            result = validated_save_continuity(
                self.store, reply.content, wrap_token=wrap["wrap_token"],
                prepare_id=wrap["prepare_id"],  # prepare_id: 4.2 or later
            )
            if result["pending_count"] == 0:
                break

        return None


# Usage
memory = AnnealMemoryMiddleware("./memory.db", "my-langgraph-agent")

agent = create_agent(
    model="anthropic:claude-sonnet-4-20250514",
    tools=[...],
    middleware=[memory],
)
```

## Using the Classic Callback System

If you're using LangGraph's `StateGraph` directly (not `create_agent`), the classic `BaseCallbackHandler` from `langchain_core` works as an observability layer:

```python
from langchain_core.callbacks.base import BaseCallbackHandler
from anneal_memory import Store, EpisodeType


class AnnealMemoryCallback(BaseCallbackHandler):
    def __init__(self, db_path: str, project_name: str):
        self.db_path = db_path
        self.project_name = project_name

    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        """Load memory context when graph starts."""
        pass  # Inject via state or prompt

    def on_tool_end(self, output, *, run_id, **kwargs):
        """Record tool results as episodes."""
        # Fires on the tool's worker thread, and a Store works only on the
        # thread that opened it: open one here.
        with Store(self.db_path, project_name=self.project_name) as store:
            # output is usually a ToolMessage: record its content, not its repr.
            text = getattr(output, "content", output)
            store.record(str(text)[:500], EpisodeType.OUTCOME, trust="tool")

    def on_chain_end(self, outputs, *, run_id, parent_run_id, **kwargs):
        """Record graph node outputs."""
        if parent_run_id is None:  # Top-level chain = full run complete
            # Trigger wrap sequence here
            pass


# Pass to graph invocation
graph.invoke(input, config={"callbacks": [AnnealMemoryCallback("./memory.db", "my-agent")]})
```

## Key Considerations

- **Middleware vs Callbacks:** Middleware can mutate state and control execution flow. Callbacks are read-only observers. Use middleware for full integration, callbacks for logging-only.
- **Threads:** a `Store` works only on the thread that opened it; from any other thread every call is refused, and a lock does not change that. With `agent.invoke`, the middleware hooks run on the calling thread, so one Store opened in `__init__` serves them. Tools, and callbacks such as `on_tool_end`, run on a worker thread: open a Store inside them, as the callback above does.
- **Wrap timing:** The `after_agent` hook fires once per `create_agent` invocation — this is the natural session boundary for wraps.
- **The wrap is a separate model call.** Don't run the wrap prompt inside the agent's conversation. It is built to run with nothing but the memory file and one day's log, so give it its own call, as above. The model can be the same one the agent uses.
- **Baton.** On a store made by `anneal-memory init`, pass `session_id=` to both calls (see the [library quickstart](../library-quickstart.md#the-baton)).
