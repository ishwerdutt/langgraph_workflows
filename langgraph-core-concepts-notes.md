# LangGraph Core Concepts — Detailed Notes

**Source note:** The video is titled *LangGraph Core Concepts | Agentic AI using LangGraph | Video 4*. Its caption track did not return transcript text, so these notes cover the topic and are supplemented with the [official LangGraph Graph API documentation](https://docs.langchain.com/oss/python/langgraph/graph-api). They are not a verified, timestamp-by-timestamp account of the video.

## 1. The basic idea

LangGraph models a workflow as a graph whose components share and update state:

- **State** holds the data the workflow needs.
- **Nodes** perform work using that data and return updates.
- **Edges** determine which node runs next.

A useful shorthand:

> **State is the shared data; nodes do the work; edges control the flow.**

Unlike a simple linear chain, a graph can branch, loop, and route work conditionally. This makes it useful for agents that need to decide what to do, call tools, inspect the result, and decide what to do next.

```text
START → node A → node B → END
                   ↘ node C ↗
```

## 2. State: what moves through the graph

State is the shared snapshot available to graph nodes. It is usually defined with a schema such as a Python `TypedDict`. Each field is a state channel: for example, `query`, `messages`, `tool_result`, or `answer`.

Nodes generally return **partial updates**, not a replacement for the entire state. If the state is:

```python
{"query": "Where is my refund?", "intent": "", "answer": ""}
```

and a node returns:

```python
{"intent": "billing"}
```

then only `intent` changes; the other fields remain available.

### Reducers: how updates combine

Each state field has a rule for applying updates:

- **No reducer:** the new value replaces the old value.
- **Reducer configured:** the new value is combined with the existing value.

For example, `operator.add` appends list updates:

```python
from typing import Annotated
import operator
from typing_extensions import TypedDict

class State(TypedDict):
    steps: Annotated[list[str], operator.add]
```

A node returning `{"steps": ["classified query"]}` adds that item to the existing list. Reducers matter especially when multiple nodes update the same field in one step.

For chat history, LangGraph provides `add_messages`. Unlike plain list addition, it can also update messages by ID. Use the reducer that matches the kind of updates your state needs.

## 3. Nodes: the work units

A node is a function that reads state and returns an update. It might:

- classify a request;
- call a model;
- call an API or another tool;
- validate or transform data;
- produce a response.

A node should generally return only the fields it changed:

```python
def classify(state: State):
    intent = "billing" if "refund" in state["query"].lower() else "general"
    return {"intent": intent}
```

Nodes can be synchronous or asynchronous. A node may call an LLM, but it does not have to—ordinary Python functions can be nodes too.

## 4. Edges: the control flow

Edges decide which node runs after another:

- **Normal edge:** always moves to a particular node.
- **Conditional edge:** selects the next node based on state or another routing function.
- **`START`:** the special entry point for the graph.
- **`END`:** the special exit point.

An agent loop often looks like this:

```text
                    ┌───────────────┐
                    │               │
START → model → tool call? → tools ─┘
           │
           └── no tool call → END
```

The model node can request a tool; the graph routes that request to the tools node. The tool result is added to state, then control returns to the model. The loop ends when the model produces a final response instead of requesting another tool.

**Important:** a loop needs a condition that eventually exits. If a node keeps routing back to itself or an earlier node, the graph may run until it hits a recursion limit.

## 5. A small end-to-end example

This graph classifies a support request, routes it to a handler, and records the steps. The routing is intentionally simple and rule-based so the graph structure is easy to see.

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph


class SupportState(TypedDict):
    query: str
    intent: str
    answer: str
    steps: Annotated[list[str], operator.add]


def classify(state: SupportState):
    intent = "billing" if "refund" in state["query"].lower() else "general"
    return {
        "intent": intent,
        "steps": ["classified request"],
    }


def route_by_intent(state: SupportState) -> str:
    return state["intent"]


def handle_billing(state: SupportState):
    return {
        "answer": "For refund help, contact the billing team with your order number.",
        "steps": ["handled billing request"],
    }


def handle_general(state: SupportState):
    return {
        "answer": "Please describe what you need help with.",
        "steps": ["handled general request"],
    }


builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("billing", handle_billing)
builder.add_node("general", handle_general)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route_by_intent,
    {
        "billing": "billing",
        "general": "general",
    },
)
builder.add_edge("billing", END)
builder.add_edge("general", END)

graph = builder.compile()

result = graph.invoke({
    "query": "Where is my refund?",
    "intent": "",
    "answer": "",
    "steps": [],
})

print(result["answer"])
print(result["steps"])
```

The example shows the main pieces working together:

1. `StateGraph(SupportState)` defines the state schema.
2. `add_node` registers the functions.
3. `add_edge` sets fixed transitions.
4. `add_conditional_edges` chooses a path using the current state.
5. `compile()` builds the runnable graph.
6. `invoke()` runs it with the initial state.

## 6. Build first, then compile and run

A typical graph-building sequence is:

1. Define the state schema.
2. Write the node functions.
3. Add nodes to a `StateGraph`.
4. Add normal and conditional edges.
5. Compile the graph.
6. Run it with `invoke()` or stream its execution.

Compilation is required before execution. It also provides the point where runtime features such as checkpointers can be attached.

- **`invoke()`** runs the graph and returns its result.
- **Streaming** lets an application observe results or events as execution progresses.

## 7. Execution and parallel work

LangGraph execution proceeds in discrete steps, sometimes described as **super-steps**. Nodes that are ready at the same time can run in parallel; nodes connected in sequence run in later steps.

When multiple nodes update shared state, reducers define how those updates combine. This is one reason to decide deliberately whether a field should be overwritten, appended to, or merged another way.

## 8. Persistence and threads

A graph’s state during one run is not automatically long-term conversation memory. To save graph state between runs, configure a **checkpointer** when compiling and use a consistent `thread_id` for runs that belong to the same conversation. Without that persistence setup, treat each invocation as its own run.

## 9. Practical design tips

- Keep state limited to information that later nodes actually need.
- Keep nodes focused on one task, such as deciding, retrieving, or responding.
- Use conditional edges for clear routing decisions.
- Use a reducer when updates should accumulate; otherwise, allow replacement.
- Make loop exit conditions explicit.
- Test each route, including the path that ends the workflow.
- Start with a small graph and add persistence, parallelism, or human review only when the workflow needs them.

## References

- [Video: LangGraph Core Concepts](https://www.youtube.com/watch?v=D5KhiCDM9XQ)
- [LangGraph Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
