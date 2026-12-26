# CrewAI Integration

anneal-memory integrates with CrewAI through the **event bus** — a `BaseEventListener` that listens for task and crew lifecycle events. This is the cleanest integration path: non-invasive, no monkey-patching, captures everything.

> The examples were run against `crewai` 1.15.54 on Python 3.13 and 3.10 in December 2026 (the Complete Example again on 3.14 and 3.10, with its memory reaching the task prompt and the wrap finished before exit), with a scripted OpenAI-compatible model (`crewai.LLM(model="openai/...", base_url=...)`). Sync event handlers run on CrewAI's own worker threads, not the thread that built the listener; `task_callback` and the `CrewBase` hooks ran on the kickoff thread.
>
> **Python compatibility:** CrewAI's `tiktoken` dependency has no prebuilt wheel for Python 3.14 as of this writing — use Python 3.10–3.13. If you need 3.14, you'll need a Rust toolchain for the source build.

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

## Complete Example

```python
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


class AnnealMemoryListener(BaseEventListener):
    """Event listener that gives CrewAI agents persistent memory."""

    def __init__(self, db_path: str, project_name: str):
        super().__init__()
        # CrewAI runs sync handlers on its own worker threads, and a Store
        # works only on the thread that opened it: open one per event.
        self.db_path = db_path
        self.project_name = project_name

    def open_store(self):
        return Store(self.db_path, project_name=self.project_name)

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
            # string of the agent that produced it). Use these — there is no
            # .result_summary or .worker_id on the event itself.
            if event.output and event.output.raw:
                with self.open_store() as store:
                    store.record(
                        event.output.raw[:500],
                        EpisodeType.OUTCOME,
                        source=event.output.agent or "crew",
                    )

        @crewai_event_bus.on(ToolUsageFinishedEvent)
        def on_tool_done(source, event):
            """Record tool results as episodes."""
            # Tool results often contain valuable observations
            pass

        @crewai_event_bus.on(CrewKickoffCompletedEvent)
        def on_crew_done(source, event):
            """Run wrap sequence when crew finishes."""
            with self.open_store() as store:
                while True:
                    wrap = prepare_wrap(store)
                    if wrap["status"] != "ready":
                        break
                    step = wrap["step"]
                    # `llm` is a model client you have configured (CrewAI's own
                    # `llm` from the crew config works). One call per step, with
                    # this prompt and nothing from the crew's run.
                    reply = llm.call(
                        [
                            {"role": "system", "content": step["system"]},
                            {"role": "user", "content": step["user"]},
                        ]
                    )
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

## Alternative: Task and Step Callbacks

For simpler integrations, use CrewAI's built-in callback parameters:

```python
from anneal_memory import Store, EpisodeType
from crewai import Crew

store = Store("./memory.db", project_name="my-crew")


def on_task_complete(output):
    """Record each task's output as an episode."""
    store.record(output.raw[:500], EpisodeType.OUTCOME, source=output.agent)


def on_agent_step(step):
    """Record each reasoning step."""
    if hasattr(step, "output") and step.output:
        store.record(str(step.output)[:300], EpisodeType.OBSERVATION)


crew = Crew(
    agents=[...],
    tasks=[...],
    task_callback=on_task_complete,
    step_callback=on_agent_step,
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
- **Multi-agent recording:** Use the `source` parameter on `store.record()` to attribute episodes to specific agents — this matters for per-agent identity tracking.
- **The wrap:** The event listener records episodes automatically. The wrap is a separate model call per step, made after the crew finishes.