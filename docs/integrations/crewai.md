# CrewAI Integration

anneal-memory integrates with CrewAI through the **event bus** — a `BaseEventListener` that listens for task and crew lifecycle events. The example below records task outcomes and tool observations without changing the agents.

> The original examples were run against `crewai` 1.15.54 on Python 3.13 and 3.10 in December 2026 (the Complete Example again on 3.14 and 3.10, with its memory reaching the task prompt and the wrap finished before exit), with a scripted OpenAI-compatible model (`crewai.LLM(model="openai/...", base_url=...)`). Sync event handlers run on CrewAI's own worker threads, not the thread that built the listener. A tool call can also put `step_callback` on another thread. Open a store on the thread that uses it, even in a callback.
>
> **Python compatibility:** earlier releases of CrewAI's `tiktoken` dependency had no prebuilt wheel for Python 3.14; in December 2026 `crewai` 1.15.54 installed and ran on it.

## Install

```
pip install anneal-memory crewai
```

## Integration Pattern

CrewAI's event bus emits structured events at every lifecycle boundary:

| Event | Fires | anneal-memory use |
|-------|-------|-------------------|
| `CrewKickoffStartedEvent` | Crew begins | Load continuity, set up store |
| `TaskStartedEvent` | Before each task | Recall relevant episodes for task context |
| `TaskCompletedEvent` | After each task | Record task output as episode |
| `AgentExecutionCompletedEvent` | Agent finishes | Record agent-level observations |
| `ToolUsageFinishedEvent` | Tool completes | Record tool results |
| `CrewKickoffCompletedEvent` | Crew finishes | Trigger wrap sequence |

## Whose answer is it?

A tool with `result_as_answer=True` can supply the task's answer directly. In CrewAI 1.15.54 a test tool generated a fresh meter reading **after** the model spoke. Both `TaskCompletedEvent.output.raw` and the task callback's `output.raw` held that reading. Both still named the agent's role in `.agent`.

The `source` argument to `store.record()` tracks the returning role. It does **not** establish authorship. `TaskOutput` has no direct-answer flag.

Even a task with **no tools** can return a tool's words. We gave only the first of two tasks a direct tool and assigned both to the same agent. On the text tool path in 1.15.54, CrewAI kept the first reading in `agent.tools_results` and returned it in place of the model's second answer.

Both examples check the tools on the task and its agent **and** look for retained direct answers. If a tool could have supplied the outcome, `task_trust` marks it `external` (relayed data), even if the model actually answered. A wrap that includes it will carry the notice. A known tool observation gets `tool`.

**Limits:** assume fixed, fully listed tools, the assigned agent doing its own work, and no concurrent reuse or reset of that agent. For dynamic tools, delegation, MCP or other setups where you can't check the source, use `trust="external"` for outcomes instead of `task_trust`. This labels what CrewAI returned; it doesn't repair an overwritten answer.

## Complete Example

Use this listener in a process dedicated to one project. The event bus is shared. The listener saves up to 500 characters per outcome and 300 per tool observation; omit `on_tool_done` and its decorator if you don't want tool logs. A direct answer can appear in both places. For task outcomes, both examples strip surrounding whitespace, skip blank answers and then take up to 500 characters.

**One writer at a time.** Even with sequential tasks, tool and task handlers can overlap. On Windows there's no file lock to protect the audit trail. Use one listener **or** the task callback, not both. Each example shares one lock across its workers, from opening the store through closing it. That lock can't protect against another process or code that bypasses it. On Windows keep other writers off this store.

```python
from contextlib import contextmanager
from threading import Lock

from anneal_memory import Store, EpisodeType, prepare_wrap, validated_save_continuity
from crewai import Agent, Crew, Task, Process
from crewai.events import BaseEventListener, crewai_event_bus
from crewai.events import (
    CrewKickoffStartedEvent,
    CrewKickoffCompletedEvent,
    TaskStartedEvent,
    TaskCompletedEvent,
    ToolUsageFinishedEvent,
)


def task_trust(task):
    # No task match, missing tool list or unknown flag? Treat as relayed.
    for owner in (task, getattr(task, "agent", None)):
        tools = getattr(owner, "tools", None)
        if tools is None or any(
            getattr(tool, "result_as_answer", None) is not False for tool in tools
        ):
            return "external"
    # A prior task's direct answer can carry over on this agent.
    # CrewAI 1.15.54 omits the key on ordinary tool results.
    results = getattr(task.agent, "tools_results", None)
    if results is None or any(
        not isinstance(item, dict) or item.get("result_as_answer", False) is not False
        for item in results
    ):
        return "external"
    return "agent"


class AnnealMemoryListener(BaseEventListener):
    """Event listener that gives CrewAI agents persistent memory."""

    def __init__(self, db_path: str, project_name: str):
        # CrewAI runs sync handlers on its own worker threads, and a Store
        # works only on the thread that opened it.
        self.db_path = db_path
        self.project_name = project_name
        self.store_lock = Lock()
        super().__init__()  # register only once the handlers can use the store

    @contextmanager
    def open_store(self):
        with self.store_lock, Store(self.db_path, project_name=self.project_name) as store:
            yield store

    def setup_listeners(self, crewai_event_bus):
        @crewai_event_bus.on(CrewKickoffStartedEvent)
        def on_crew_start(source, event):
            """Log the memory's size at kickoff.

            Logging only: a handler's return value goes nowhere, so nothing
            here reaches the crew. The memory reaches it through kickoff's
            inputs (below).
            """
            with self.open_store() as store:
                continuity = store.load_continuity()
            if continuity:
                # Available for agents to reference via crew context
                print(f"Memory loaded: {len(continuity)} chars")

        @crewai_event_bus.on(TaskStartedEvent)
        def on_task_start(source, event):
            """Log how many episodes a recall would find (logging only, as above)."""
            if hasattr(event, "task_id"):
                with self.open_store() as store:
                    result = store.recall(limit=5)
                if result.episodes:
                    print(f"Recalled {len(result.episodes)} episodes for task")

        @crewai_event_bus.on(TaskCompletedEvent)
        def on_task_done(source, event):
            """Record task output as an episode."""
            # TaskCompletedEvent carries a TaskOutput object on event.output
            # with .raw (the rendered task output text) and .agent (the role
            # string, even for a direct tool answer). Use these — there is no
            # .result_summary or .worker_id on the event itself.
            if event.output is None:
                return
            text = (event.output.raw or "").strip()
            if text:
                with self.open_store() as store:
                    store.record(
                        text.strip()[:500],
                        EpisodeType.OUTCOME,
                        source=event.output.agent or "crew",
                        trust=task_trust(source),  # source here is the Task
                    )

        @crewai_event_bus.on(ToolUsageFinishedEvent)
        def on_tool_done(source, event):
            if event.output is None:
                return
            text = str(event.output).strip()
            if text:
                with self.open_store() as store:
                    store.record(
                        text.strip()[:300], EpisodeType.OBSERVATION, source="crew-tool", trust="tool",
                    )

        @crewai_event_bus.on(CrewKickoffCompletedEvent)
        def on_crew_done(source, event):
            """Run wrap sequence when crew finishes."""
            while True:
                with self.open_store() as store:
                    wrap = prepare_wrap(store)
                if wrap["status"] != "ready":
                    break
                step = wrap["step"]
                # Release the store lock before calling the model.
                # `llm` is a model client you have configured (CrewAI's own
                # `llm` from the crew config works). One call per step, with
                # this prompt and nothing from the crew's run.
                reply = llm.call(
                    [
                        {"role": "system", "content": step["system"]},
                        {"role": "user", "content": step["user"]},
                    ]
                )
                with self.open_store() as store:
                    result = validated_save_continuity(
                        store, reply, wrap_token=wrap["wrap_token"],
                        prepare_id=wrap["prepare_id"],  # prepare_id: 4.2 or later
                    )
                if result["pending_count"] == 0:
                    break


# Instantiate listener (registers automatically)
memory_listener = AnnealMemoryListener("./memory.db", "my-crew")

# Define crew as usual
researcher = Agent(
    role="Researcher",
    goal="Find and synthesize information",
    backstory="Expert research analyst",
)

task = Task(
    description=(
        "Research the latest trends in AI memory systems.\n\n"
        "Your memory from prior sessions:\n{memory_context}"
    ),
    expected_output="A comprehensive summary of findings",
    agent=researcher,
)

crew = Crew(
    agents=[researcher],
    tasks=[task],
    process=Process.sequential,
)

# The memory reaches the agents as an input: kickoff fills {memory_context}
# in the task description.
with memory_listener.open_store() as store:
    continuity = store.load_continuity()
result = crew.kickoff(inputs={"memory_context": continuity or "(none yet)"})

# CrewAI runs the kickoff-completed handler on a worker thread, and it is
# often still wrapping when kickoff() returns: wait for it, or a script that
# ends here cuts the wrap off and leaves it open.
crewai_event_bus.flush(timeout=None)
```

## Alternative: Task Callback

For a single crew (replace the `...` below with your agents and tasks), use CrewAI's built-in task callback. In 1.15.54 the task callback gets the same output object the task holds. Match by identity, not role, text or which step ran last. No match means `external`.

This version records **outcomes only**. Don't count tool calls with `step_callback`: in 1.15.54 the text path delivered `ToolResult` there but native function calling didn't. For observations use the listener above instead. We saw `ToolUsageFinishedEvent` on both paths, with and without direct answers.

```python
from contextlib import contextmanager
from threading import Lock

from anneal_memory import Store, EpisodeType
from crewai import Crew


def task_trust(task):
    # No task match, missing tool list or unknown flag? Treat as relayed.
    for owner in (task, getattr(task, "agent", None)):
        tools = getattr(owner, "tools", None)
        if tools is None or any(
            getattr(tool, "result_as_answer", None) is not False for tool in tools
        ):
            return "external"
    # A prior task's direct answer can carry over on this agent.
    # CrewAI 1.15.54 omits the key on ordinary tool results.
    results = getattr(task.agent, "tools_results", None)
    if results is None or any(
        not isinstance(item, dict) or item.get("result_as_answer", False) is not False
        for item in results
    ):
        return "external"
    return "agent"


store_lock = Lock()  # shared by parallel tasks, not by other processes


@contextmanager
def open_store():
    with store_lock, Store("./memory.db", project_name="my-crew") as store:
        yield store


def on_task_complete(output):
    """Record each task's output as an episode."""
    text = (output.raw or "").strip()
    if text:
        task = next((t for t in crew.tasks if t.output is output), None)
        with open_store() as store:
            store.record(
                text.strip()[:500], EpisodeType.OUTCOME,
                source=output.agent or "crew", trust=task_trust(task),
            )


# Create the database before any parallel tasks start.
with open_store():
    pass

crew = Crew(
    agents=[...],
    tasks=[...],
    task_callback=on_task_complete,
)
```

## Using with CrewBase Decorators

```python
from crewai import Crew
from crewai.project import CrewBase, before_kickoff, after_kickoff, crew
from anneal_memory import Store, EpisodeType, prepare_wrap, validated_save_continuity


@CrewBase
class MyCrew:
    store = Store("./memory.db", project_name="my-crew")

    @before_kickoff
    def load_memory(self, inputs):
        """Inject memory context into crew inputs."""
        continuity = self.store.load_continuity()
        if continuity:
            inputs["memory_context"] = continuity
        return inputs

    @after_kickoff
    def save_memory(self, output):
        """Wrap session after crew completes."""
        while True:
            wrap = prepare_wrap(self.store)
            if wrap["status"] != "ready":
                break
            step = wrap["step"]
            # Your model client, one fresh call per step (see the listener above).
            reply = llm.call(
                [
                    {"role": "system", "content": step["system"]},
                    {"role": "user", "content": step["user"]},
                ]
            )
            result = validated_save_continuity(
                self.store, reply, wrap_token=wrap["wrap_token"],
                prepare_id=wrap["prepare_id"],  # prepare_id: 4.2 or later
            )
            if result["pending_count"] == 0:
                break
        return output

    @crew
    def crew(self) -> Crew:
        return Crew(agents=[...], tasks=[...])
```

## Key Considerations

- **Event bus vs callbacks:** The event bus (`BaseEventListener`) is richer — it captures tool usage, agent execution, and LLM calls in addition to task events. Use it for full integration. Callbacks are simpler for task-level-only recording.
- **CrewAI's built-in Memory:** CrewAI has its own `Memory` class with LLM-based extraction and consolidation. anneal-memory differs in what it keeps: an append-only episode log, one memory file rewritten a day at a time with every version kept, and a hash-chained audit trail. It can run alongside CrewAI's memory or replace it.
- **Multi-agent recording:** `source` tracks the returning role. Set `trust` separately (see “Whose answer is it?”).
- **The wrap:** The event listener records episodes automatically. The wrap is a separate model call per step, made after the crew finishes.