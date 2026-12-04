# Agentic AI using LangGraph — Detailed Visual & Code Notes

> **Source & Scope:** Based on **CampusX — *Agentic AI using LangGraph*** by Nitish Singh:
> - **Chapter 1 (Video 4):** *LangGraph Core Concepts* ([YouTube](https://www.youtube.com/watch?v=D5KhiCDM9XQ))
> - **Chapter 2 (Video 5):** *Sequential Workflows in LangGraph* ([YouTube](https://www.youtube.com/watch?v=bAWujyAl1Kk))
> - **Chapter 3 (Video 6):** *Parallel Workflows in LangGraph* ([YouTube](https://www.youtube.com/watch?v=O6ryuSpqdOw&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL&index=7))
> - **Chapter 4 (Video 7):** *Conditional Workflows in LangGraph* ([YouTube](https://www.youtube.com/watch?v=I-dvZqTz-Wc&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL&index=8))
> - **Chapter 5 (Video 8):** *Iterative Workflows in LangGraph* ([YouTube](https://www.youtube.com/watch?v=7CbSqrovcsE&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL&index=9))
> - **Chapter 6 (Video 9):** *How to build a Chatbot using LangGraph* ([YouTube](https://www.youtube.com/watch?v=51Ve2tE3Zns&t=5s))
>
> Expanded with patterns, visualizations, and code examples from the official **LangGraph Python Graph API** documentation.
> *(Note: Since raw video/caption streaming was not directly available, the chapter structure and topic flow follow the indexed video breakdowns, while code examples and runtime details are aligned with official LangGraph docs.)*

---

## Chapter 1: LangGraph Core Concepts (Video 4)

### Video Chapters Overview

| Timestamp | Topic |
| :--- | :--- |
| **00:00** | Introduction |
| **01:14** | What is LangGraph? |
| **05:43** | LLM Workflows (Overview & Design) |
| **09:07** | Pattern 1: Prompt Chaining |
| **11:17** | Pattern 2: Routing |
| **13:14** | Pattern 3: Parallelization |
| **16:11** | Pattern 4: Orchestrator-Workers |
| **19:48** | Pattern 5: Evaluator-Optimizer |
| **23:00** | Graphs: Nodes and Edges |
| **30:53** | State |
| **36:07** | Reducers |
| **44:38** | The LangGraph Execution Model (Pregel & Supersteps) |

---

## 1. What is LangGraph? (01:14)

Traditional LLM pipelines (like simple chains) are **linear DAGs** (Directed Acyclic Graphs): Step A $\rightarrow$ Step B $\rightarrow$ Step C. They work well for predictable tasks, but **agentic AI systems** need to:
- Branch conditionally based on an LLM's decision
- Run multiple subtasks in parallel
- Loop back to retry, refine, or call tools multiple times
- Remember and update shared context across every step

**LangGraph** is a framework for building **stateful, multi-actor, cyclic LLM workflows** modeled as graphs.

```mermaid
flowchart LR
    subgraph Linear["Traditional Chain (Linear)"]
        direction LR
        A1[Prompt] --> B1[LLM] --> C1[Output]
    end

    subgraph Graph["LangGraph (Stateful & Cyclic)"]
        direction LR
        S((START)) --> N1[Agent / LLM]
        N1 -->|needs tool| T[Tool Node]
        T -->|observe result| N1
        N1 -->|done| E((END))
    end
```

### The Core Mental Model
* **State:** The shared memory/snapshot passed through the graph.
* **Nodes:** Python functions that read state, do work (call an LLM, run a tool, validate data), and return state updates.
* **Edges:** Control flow rules that decide which node(s) run next.

---

## 2. Five Essential LLM Workflow Patterns (05:43 – 23:00)

Before writing LangGraph code, it helps to recognize the **five standard workflow architectures** used in production LLM systems.

---

### Pattern 1: Prompt Chaining (09:07)
A **sequential pipeline** where each step processes the output of the previous step. You can also place **validation gates** between steps.

```mermaid
flowchart LR
    S((START)) --> G1[1. Generate Outline]
    G1 --> V{Valid Length?}
    V -- Yes --> G2[2. Write Full Blog]
    V -- No --> G1
    G2 --> G3[3. Polish & Format]
    G3 --> E((END))
```

#### Example: Blog Outline $\rightarrow$ Draft
```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class BlogState(TypedDict):
    topic: str
    outline: str
    draft: str

def generate_outline(state: BlogState):
    # In real code, call an LLM here
    return {"outline": f"1. Intro to {state['topic']}\n2. Core Idea\n3. Summary"}

def write_draft(state: BlogState):
    return {"draft": f"Draft based on:\n{state['outline']}"}

builder = StateGraph(BlogState)
builder.add_node("generate_outline", generate_outline)
builder.add_node("write_draft", write_draft)

builder.add_edge(START, "generate_outline")
builder.add_edge("generate_outline", "write_draft")
builder.add_edge("write_draft", END)

graph = builder.compile()
result = graph.invoke({"topic": "LangGraph"})
print(result["draft"])
```

---

### Pattern 2: Routing (11:17)
A **conditional branching** pattern. A router (rule-based or LLM-based) classifies the input and sends it to **one specialized path**.

```mermaid
flowchart LR
    S((START)) --> R[Classifier / Router]
    R -->|billing| B[Billing Agent]
    R -->|technical| T[Tech Support Agent]
    R -->|general| G[General FAQ Agent]
    B --> E((END))
    T --> E
    G --> E
```

#### Example: Support Ticket Router
```python
from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class TicketState(TypedDict):
    query: str
    category: str
    response: str

def classify_ticket(state: TicketState):
    q = state["query"].lower()
    if "refund" in q or "invoice" in q:
        return {"category": "billing"}
    return {"category": "technical"}

def route_ticket(state: TicketState) -> Literal["billing_node", "tech_node"]:
    if state["category"] == "billing":
        return "billing_node"
    return "tech_node"

def billing_node(state: TicketState):
    return {"response": "Routing to Billing: Here is your refund status."}

def tech_node(state: TicketState):
    return {"response": "Routing to Tech Support: Try restarting the service."}

builder = StateGraph(TicketState)
builder.add_node("classify", classify_ticket)
builder.add_node("billing_node", billing_node)
builder.add_node("tech_node", tech_node)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_ticket)
builder.add_edge("billing_node", END)
builder.add_edge("tech_node", END)

graph = builder.compile()
print(graph.invoke({"query": "Where is my refund?"})["response"])
```

#### Handling Overlapping / Ambiguous Tickets (e.g., Both Billing & Tech Support)
In the example above, `route_ticket` returns a single node name, and `classify_ticket` has an implicit tie-breaker (`"billing"` takes priority if `"refund"` or `"invoice"` is present). To handle tickets that belong to **both** categories:

1. **Parallel Routing (Send to Both):** Return a `list[str]` from `route_ticket` (e.g., `["billing_node", "tech_node"]`) and use a reducer on `response` (e.g., `Annotated[list[str], operator.add]`) so both responses are collected instead of overwriting each other.
2. **Tie-Breaking Rules (Single Path):** Define explicit priority in the LLM prompt/structured output (e.g., *"If both apply, choose `billing`"*), or add a `"both"` category that routes to a dedicated triage node.
3. **Human-in-the-Loop (HITL):** If both categories apply or confidence is low, route to a node that calls `interrupt(...)` so a human can pick the right team or split the ticket before continuing.

---

### Pattern 3: Parallelization (13:14)
Splitting work into **independent branches that execute concurrently**, then **aggregating** their outputs into a single final result.

* **Sectioning:** Split a task into independent subtasks (e.g., evaluate essay clarity, grammar, and factual accuracy simultaneously).
* **Voting:** Run the same prompt multiple times / across multiple models and take a majority vote.

```mermaid
flowchart LR
    S((START)) --> Split[Input Text]
    Split --> C1[Check Grammar]
    Split --> C2[Check Tone]
    Split --> C3[Check Policy]
    C1 --> Agg[Aggregate Report]
    C2 --> Agg
    C3 --> Agg
    Agg --> E((END))
```

#### Example: Parallel Evaluation with Fan-Out & Fan-In
```python
from typing import Annotated
import operator
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class ReviewState(TypedDict):
    text: str
    # Reducer: each parallel node appends its feedback instead of overwriting
    checks: Annotated[list[str], operator.add]
    final_verdict: str

def check_grammar(state: ReviewState):
    return {"checks": ["Grammar: OK"]}

def check_tone(state: ReviewState):
    return {"checks": ["Tone: Professional"]}

def check_policy(state: ReviewState):
    return {"checks": ["Policy: Compliant"]}

def aggregate(state: ReviewState):
    return {"final_verdict": " | ".join(state["checks"])}

builder = StateGraph(ReviewState)
builder.add_node("check_grammar", check_grammar)
builder.add_node("check_tone", check_tone)
builder.add_node("check_policy", check_policy)
builder.add_node("aggregate", aggregate)

# Fan-out from START to all 3 checks in parallel
builder.add_edge(START, "check_grammar")
builder.add_edge(START, "check_tone")
builder.add_edge(START, "check_policy")

# Fan-in to aggregate
builder.add_edge("check_grammar", "aggregate")
builder.add_edge("check_tone", "aggregate")
builder.add_edge("check_policy", "aggregate")
builder.add_edge("aggregate", END)

graph = builder.compile()
print(graph.invoke({"text": "Hello team!", "checks": []})["final_verdict"])
```

---

### Pattern 4: Orchestrator-Workers (16:11)
Unlike static parallelization (where branches are fixed at design time), in **Orchestrator-Workers** the number and nature of subtasks are **decided dynamically at runtime** by an orchestrator LLM.

LangGraph supports this cleanly with the **`Send` API** (map-reduce).

```mermaid
flowchart TD
    S((START)) --> Orch[Orchestrator: Plan Subtasks]
    Orch -->|Send task 1| W1[Worker 1]
    Orch -->|Send task 2| W2[Worker 2]
    Orch -->|Send task N| WN[Worker N]
    W1 --> Synth[Synthesizer: Merge Results]
    W2 --> Synth
    WN --> Synth
    Synth --> E((END))
```

#### Example: Dynamic Map-Reduce with `Send`
```python
from typing import Annotated
import operator
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

class ReportState(TypedDict):
    topic: str
    sections: list[str]
    completed_sections: Annotated[list[str], operator.add]
    final_report: str

class WorkerState(TypedDict):
    section_title: str

def orchestrator(state: ReportState):
    # Dynamically decide sections based on topic
    return {"sections": [f"{state['topic']} - Overview", f"{state['topic']} - Use Cases"]}

def assign_workers(state: ReportState):
    # Fan out one worker per section dynamically
    return [Send("worker", {"section_title": s}) for s in state["sections"]]

def worker(state: WorkerState):
    return {"completed_sections": [f"## {state['section_title']}\nContent written."]}

def synthesizer(state: ReportState):
    return {"final_report": "\n\n".join(state["completed_sections"])}

builder = StateGraph(ReportState)
builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("synthesizer", synthesizer)

builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", assign_workers, ["worker"])
builder.add_edge("worker", "synthesizer")
builder.add_edge("synthesizer", END)

graph = builder.compile()
print(graph.invoke({"topic": "LangGraph", "completed_sections": []})["final_report"])
```

---

### Pattern 5: Evaluator-Optimizer (19:48)
An **iterative feedback loop**: one node generates a response, and another node evaluates it. If it doesn't meet the criteria, feedback is sent back to the generator to try again.

```mermaid
flowchart LR
    S((START)) --> Gen[Generator]
    Gen --> Eval[Evaluator / Critic]
    Eval -->|Rejected + Feedback| Gen
    Eval -->|Approved| E((END))
```

#### Example: Iterative Code/Joke Refiner
```python
from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class LoopState(TypedDict):
    topic: str
    draft: str
    feedback: str
    approved: bool
    attempts: int

def generator(state: LoopState):
    attempt = state.get("attempts", 0) + 1
    feedback = state.get("feedback", "")
    draft = f"Attempt {attempt} on '{state['topic']}' (addressed: {feedback or 'initial'})"
    return {"draft": draft, "attempts": attempt}

def evaluator(state: LoopState):
    # Approve on attempt 2 or later for demonstration
    if state["attempts"] >= 2:
        return {"approved": True, "feedback": "Looks great!"}
    return {"approved": False, "feedback": "Make it more concise."}

def should_continue(state: LoopState) -> Literal["generator", "__end__"]:
    if state["approved"]:
        return END
    return "generator"

builder = StateGraph(LoopState)
builder.add_node("generator", generator)
builder.add_node("evaluator", evaluator)

builder.add_edge(START, "generator")
builder.add_edge("generator", "evaluator")
builder.add_conditional_edges("evaluator", should_continue)

graph = builder.compile()
result = graph.invoke({"topic": "Stateful Agents", "attempts": 0, "approved": False})
print(result["draft"], "| Attempts:", result["attempts"])
```

---

## 3. Graphs: Nodes and Edges (23:00)

In LangGraph, every workflow is constructed using `StateGraph`:

```mermaid
flowchart TD
    START((START)) -->|Normal Edge| A[Node A]
    A -->|Conditional Edge| R{Router Function}
    R -->|condition 1| B[Node B]
    R -->|condition 2| C[Node C]
    B -->|Normal Edge| END((END))
    C -->|Loop Edge| A
```

### Key Building Blocks
1. **`START`**: Special entry-point constant (`from langgraph.graph import START`). Edges from `START` define where execution begins.
2. **`END`**: Special terminal constant (`from langgraph.graph import END`). Routing to `END` stops that execution branch.
3. **Nodes (`builder.add_node(name, fn)`)**:
   - Regular Python functions (sync or `async`) that accept `state` (and optionally `config`) and return a `dict` of state updates.
4. **Normal Edges (`builder.add_edge(source, target)`)**:
   - Unconditional: when `source` finishes, `target` always runs next.
5. **Conditional Edges (`builder.add_conditional_edges(source, path_fn, path_map)`)**:
   - Dynamic: `path_fn(state)` inspects the state and returns the next node name, a list of node names, `Send(...)` objects, or `END`.

---

## 4. State (30:53)

### What is `State`? (The "Shared Clipboard" Analogy)
In normal Python, functions pass values directly from one to the next:
```python
# Normal Python: each function must know what the next function needs
subtotal = calc_subtotal(items)
total = apply_discount(subtotal, coupon)
receipt = format_receipt(total, items, coupon)
```
As workflows grow, passing 5–10 arguments between functions becomes messy. And if two branches run in parallel or loop back, direct function chaining breaks down.

**LangGraph solves this with `State`.** Think of `State` as a **shared clipboard (or Python dictionary) passed from desk to desk**:
- Every node **reads** whatever fields it needs from the clipboard.
- Every node **writes back only the new/updated fields** it computed.
- LangGraph **automatically merges** those updates into the clipboard before handing it to the next node.

```mermaid
flowchart LR
    S((START)) -->|"State: {items, coupon}"| N1["Node 1: calc_subtotal"]
    N1 -->|"returns ONLY {subtotal: 100}"| M1(("Merge into State"))
    M1 -->|"State: {items, coupon, subtotal: 100}"| N2["Node 2: apply_discount"]
    N2 -->|"returns ONLY {total: 90}"| M2(("Merge into State"))
    M2 -->|"State: {items, coupon, subtotal: 100, total: 90}"| E((END))
```

---

### Defining `State`: `TypedDict` vs. Pydantic `BaseModel`

A `State` schema simply tells LangGraph **which keys exist** in the shared dictionary and **what types** they hold.

#### Option A: `TypedDict` (Standard & Lightweight)
At runtime, a `TypedDict` is just a regular Python `dict`, but it gives you type hints and IDE autocomplete.

```python
from typing_extensions import TypedDict

class OrderState(TypedDict):
    price: float
    quantity: int
    coupon: str
    subtotal: float
    discount: float
    final_total: float
```

#### Option B: Pydantic `BaseModel` (When You Want Runtime Validation)
If you want LangGraph to validate data types at runtime (e.g., reject `"abc"` for `quantity: int`), use Pydantic:

```python
from pydantic import BaseModel

class OrderState(BaseModel):
    price: float
    quantity: int
    coupon: str = ""
    subtotal: float = 0.0
    discount: float = 0.0
    final_total: float = 0.0
```
*(Note: With `BaseModel`, nodes access fields as attributes like `state.price`, whereas with `TypedDict`, nodes access fields as dictionary keys like `state["price"]`.)*

---

### How Partial `dict` Returns Work (And Why You Don't Return the Whole State)

When a node runs, it receives the **entire current state**, but it only needs to return a **partial dictionary** containing the keys it wants to add or update.

**Think of what LangGraph does behind the scenes (when no reducer is set):**
```python
# Simplified mental model of what LangGraph does after a node finishes:
node_output = my_node(current_state)   # e.g. {"subtotal": 200.0}
current_state = {**current_state, **node_output}
```

#### Three Rules to Remember
1. **Return only what you changed:** If `calculate_subtotal` only computes `subtotal`, return `{"subtotal": 200.0}`—do **not** copy and return `price`, `quantity`, etc.
2. **Don't mutate `state` in place:** Write `return {"subtotal": 200.0}` instead of `state["subtotal"] = 200.0; return state`. Returning partial updates is required for **parallel nodes** and **reducers** to work properly.
3. **Unknown keys are ignored:** If your node returns `{"random_key": 123}` and `random_key` is not defined in your `State` schema, LangGraph will ignore it.

---

### Full Concrete Example: 3-Step Order Checkout

Here is a complete example showing how 3 nodes each read different fields and return **partial `dict`s**:

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class OrderState(TypedDict):
    price: float
    quantity: int
    coupon: str
    subtotal: float
    discount: float
    final_total: float

# Node 1: Reads 'price' and 'quantity' -> returns ONLY 'subtotal'
def calc_subtotal(state: OrderState) -> dict:
    subtotal = state["price"] * state["quantity"]
    return {"subtotal": subtotal}

# Node 2: Reads 'coupon' and 'subtotal' -> returns ONLY 'discount'
def calc_discount(state: OrderState) -> dict:
    if state["coupon"] == "SAVE20":
        return {"discount": state["subtotal"] * 0.20}
    return {"discount": 0.0}

# Node 3: Reads 'subtotal' and 'discount' -> returns ONLY 'final_total'
def calc_final(state: OrderState) -> dict:
    return {"final_total": state["subtotal"] - state["discount"]}

builder = StateGraph(OrderState)
builder.add_node("calc_subtotal", calc_subtotal)
builder.add_node("calc_discount", calc_discount)
builder.add_node("calc_final", calc_final)

builder.add_edge(START, "calc_subtotal")
builder.add_edge("calc_subtotal", "calc_discount")
builder.add_edge("calc_discount", "calc_final")
builder.add_edge("calc_final", END)

graph = builder.compile()

# You only pass the initial inputs; computed fields start empty/unset
result = graph.invoke({"price": 50.0, "quantity": 4, "coupon": "SAVE20"})
print(result)
```

**What `state` looks like at every step:**
1. **At `START`:** `{"price": 50.0, "quantity": 4, "coupon": "SAVE20"}`
2. **After `calc_subtotal` returns `{"subtotal": 200.0}`:**
   `{"price": 50.0, "quantity": 4, "coupon": "SAVE20", "subtotal": 200.0}`
3. **After `calc_discount` returns `{"discount": 40.0}`:**
   `{"price": 50.0, "quantity": 4, "coupon": "SAVE20", "subtotal": 200.0, "discount": 40.0}`
4. **After `calc_final` returns `{"final_total": 160.0}`:**
   `{"price": 50.0, "quantity": 4, "coupon": "SAVE20", "subtotal": 200.0, "discount": 40.0, "final_total": 160.0}`

Notice how you didn't even have to pass `"subtotal": 0.0` in `graph.invoke(...)`—the nodes populate those keys as the graph progresses!

---

## 5. Reducers (36:07)

**Reducers** answer a critical question:
> *"When a node returns an update for a state key—or when multiple parallel nodes update the same key—how should the new value be combined with the existing value?"*

---

### 5.1 Why Reducers Matter: Overwrite vs. Merge

#### Without a Reducer (Default = Overwrite)
By default, every state key uses **overwrite** semantics:
```python
class State(TypedDict):
    count: int
```
- Current state: `{"count": 1}`
- Node returns: `{"count": 2}`
- Result: `{"count": 2}` *(old value is replaced)*

If **two parallel nodes** both try to update `count` in the same superstep without a reducer, LangGraph raises an **`InvalidUpdateError`** because it doesn't know which value should win.

```mermaid
flowchart LR
    subgraph Bad["Without Reducer (Parallel Collision)"]
        direction LR
        S1((START)) --> A1["Node A returns {logs: ['A']}"]
        S1 --> B1["Node B returns {logs: ['B']}"]
        A1 --> X((InvalidUpdateError!))
        B1 --> X
    end

    subgraph Good["With Reducer: operator.add"]
        direction LR
        S2((START)) --> A2["Node A returns {logs: ['A']}"]
        S2 --> B2["Node B returns {logs: ['B']}"]
        A2 --> R(("Reducer: operator.add"))
        B2 --> R
        R --> OK["State: {logs: ['A', 'B']}"]
    end
```

---

### 5.2 Attaching a Reducer (`Annotated[type, reducer_fn]`)

You attach a reducer to any state field using Python's `typing.Annotated`:

```python
from typing import Annotated
import operator
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    # 1. Built-in Python operator: concatenates lists
    logs: Annotated[list[str], operator.add]

    # 2. LangGraph built-in reducer: appends messages & updates by message ID
    messages: Annotated[list, add_messages]
```

---

### 5.3 Example 1: `operator.add` with Parallel Nodes

Here is a complete runnable example where two parallel nodes both write to `logs` in the same superstep:

```python
from typing import Annotated
import operator
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class LogState(TypedDict):
    logs: Annotated[list[str], operator.add]

def node_a(state: LogState) -> dict:
    return {"logs": ["Step A completed"]}

def node_b(state: LogState) -> dict:
    return {"logs": ["Step B completed"]}

builder = StateGraph(LogState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)

builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)

graph = builder.compile()
print(graph.invoke({"logs": ["Started"]}))
# Output: {'logs': ['Started', 'Step A completed', 'Step B completed']}
```

---

### 5.4 Example 2: `add_messages` (Smart Chat History Reducer)

For conversational agents, `operator.add` only appends. LangGraph's built-in **`add_messages`** reducer is smarter:
1. **Appends** new messages to the list.
2. **Updates in place** if a returned message has the **same `id`** as an existing message (useful for editing/regenerating a response).

```mermaid
flowchart LR
    E["Existing: [HumanMessage(id='1', 'Hi'), AIMessage(id='2', 'Helo')]"] --> R(("add_messages"))
    U["Update: [AIMessage(id='2', 'Hello!')]"] --> R
    R --> O["Result: [HumanMessage(id='1', 'Hi'), AIMessage(id='2', 'Hello!')]"]
```

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# Behind the scenes, add_messages merges like this:
existing = [HumanMessage(content="Hi", id="1"), AIMessage(content="Helo", id="2")]
update = [AIMessage(content="Hello!", id="2")]  # Same id='2' -> replaces!

merged = add_messages(existing, update)
print([m.content for m in merged])
# Output: ['Hi', 'Hello!']
```

---

### 5.5 Example 3: Custom Reducers (`keep_max` and `merge_dicts`)

Any function with signature `(current_value, new_value) -> merged_value` can be used as a reducer:

```python
def keep_max(current: int, new: int) -> int:
    return max(current, new)

def merge_dicts(current: dict, new: dict) -> dict:
    return {**current, **new}

class GameState(TypedDict):
    high_score: Annotated[int, keep_max]
    metadata: Annotated[dict, merge_dicts]
```

- If `high_score` is `85` and a node returns `{"high_score": 72}`, `keep_max(85, 72)` keeps `85`.
- If `metadata` is `{"level": 1}` and a node returns `{"metadata": {"lives": 3}}`, `merge_dicts` produces `{"level": 1, "lives": 3}`.

---

### 5.6 Quick Comparison of Reducer Behaviors

| Field Definition | Existing Value | Node Update | Resulting Value |
| :--- | :--- | :--- | :--- |
| `topic: str` *(no reducer)* | `"AI"` | `"LangGraph"` | `"LangGraph"` |
| `logs: Annotated[list[str], operator.add]` | `["step1"]` | `["step2"]` | `["step1", "step2"]` |
| `messages: Annotated[list, add_messages]` | `[HumanMessage("Hi")]` | `[AIMessage("Hello!")]` | `[HumanMessage("Hi"), AIMessage("Hello!")]` |
| `high_score: Annotated[int, keep_max]` | `85` | `72` | `85` |
| `metadata: Annotated[dict, merge_dicts]` | `{"a": 1}` | `{"b": 2}` | `{"a": 1, "b": 2}` |

---

## 6. The LangGraph Execution Model: Pregel & Supersteps (44:38)

Under the hood, when you call `graph = builder.compile()`, LangGraph compiles your `StateGraph` into a **Pregel** runtime—inspired by Google’s Pregel graph-processing system.

### How Execution Works: Supersteps
Execution happens in discrete, synchronized rounds called **Supersteps**:

```mermaid
flowchart TD
    subgraph S1["Superstep 1"]
        N1[Node: Check Grammar]
        N2[Node: Check Tone]
    end
    subgraph M1["State Merge (Reducers)"]
        R1["Apply operator.add to 'checks'"]
    end
    subgraph S2["Superstep 2"]
        N3[Node: Aggregate]
    end
    subgraph S3["Superstep 3"]
        E((END - No active nodes))
    end

    S1 --> M1 --> S2 --> S3
```

1. **Plan / Activate:** At the start of a superstep, LangGraph identifies all **active nodes** (nodes that received incoming edges or `Send` messages).
2. **Execute in Parallel:** All active nodes in the current superstep execute **concurrently**, reading the same consistent snapshot of the state from the previous superstep.
3. **Apply Reducers (Atomic Commit):** Once all nodes in the superstep finish, LangGraph merges their returned updates into the shared state using each field's **reducer**.
4. **Route & Repeat:** Edges (and conditional routers) determine which nodes become active for the **next superstep**.
5. **Terminate:** When no nodes are active (or all branches have reached `END`), execution stops and the final state is returned.

### Why the Pregel / Superstep Model Matters
Because every superstep has a clean, atomic state boundary:
* **Checkpointing & Persistence:** LangGraph can save the exact state after every superstep.
* **Human-in-the-Loop:** You can pause execution between supersteps, ask a human for approval or edits, and resume seamlessly.
* **Time-Travel & Debugging:** You can inspect or replay the graph from any past superstep.
* **Streaming:** You can stream node outputs or state updates step-by-step as each superstep completes.

---

## 7. Quick Reference Cheat Sheet

```python
from typing import Annotated, Literal
import operator
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. State Schema + Reducers
class MyState(TypedDict):
    input: str
    steps: Annotated[list[str], operator.add]

# 2. Nodes (take state, return partial dict)
def step_one(state: MyState):
    return {"steps": [f"Processed: {state['input']}"]}

# 3. Conditional Router
def router(state: MyState) -> Literal["__end__"]:
    return END

# 4. Build & Compile
builder = StateGraph(MyState)
builder.add_node("step_one", step_one)
builder.add_edge(START, "step_one")
builder.add_conditional_edges("step_one", router)

graph = builder.compile()

# 5. Run
print(graph.invoke({"input": "hello", "steps": []}))
```


---

---

## Chapter 2: Sequential Workflows in LangGraph (Video 5)

> **Video:** *Sequential Workflows in LangGraph | Agentic AI using LangGraph | Video 5* ([YouTube](https://www.youtube.com/watch?v=bAWujyAl1Kk))

### Video Chapters Overview

| Timestamp | Topic |
| :--- | :--- |
| **00:00** | Introduction |
| **02:43** | Installation & Environment Setup |
| **07:17** | First Workflow (Non-LLM: BMI Calculator) |
| **26:11** | LLM Workflow (Simple LLM Q&A) |
| **36:55** | Prompt Chaining (Sequential Blog Generation) |
| **49:03** | Outro |

---

### 2.1 What is a Sequential Workflow?

A **Sequential Workflow** is the simplest graph topology in LangGraph: tasks execute **one after another in a fixed, linear order** (`START` $\rightarrow$ `Node 1` $\rightarrow$ `Node 2` $\rightarrow$ ... $\rightarrow$ `END`).

```mermaid
flowchart LR
    S((START)) --> N1["Node 1 (Read & Update State)"]
    N1 --> N2["Node 2 (Read & Update State)"]
    N2 --> N3["Node 3 (Read & Update State)"]
    N3 --> E((END))
```

Even though there is no branching or looping yet, building sequential workflows in LangGraph teaches the exact **4-step lifecycle** used in every LangGraph application:
1. **Define the State** (`TypedDict` or Pydantic `BaseModel`)
2. **Define the Nodes** (Python functions that take `state` and return a partial `dict` update)
3. **Build the Graph** (`StateGraph(State)`, `add_node`, `add_edge`, `START`, `END`)
4. **Compile & Invoke** (`graph = builder.compile()`, `graph.invoke(initial_state)`)

---

### 2.2 Installation & Setup (02:43)

To build and run LangGraph workflows (both non-LLM and LLM-powered), install the core packages:

```bash
# Core LangGraph + LangChain packages
pip install langgraph langchain langchain-core

# Install a model provider (e.g., OpenAI or Google Gemini) + dotenv for API keys
pip install langchain-openai python-dotenv
```

Store your API keys in a `.env` file (never hardcode keys in scripts):

```env
OPENAI_API_KEY="sk-..."
```

#### Visualizing Any Compiled Graph in Python / Jupyter
LangGraph provides built-in graph visualization using Mermaid:

```python
from IPython.display import Image, display

# Render as PNG (great in Jupyter notebooks)
display(Image(graph.get_graph().draw_mermaid_png()))

# Or print raw Mermaid syntax in terminal / scripts
print(graph.get_graph().draw_mermaid())
```

---

### 2.3 First Workflow (Non-LLM): BMI Calculator (07:17)

To understand `StateGraph` without LLM complexity first, we can build a **2-step BMI Calculator**:
1. **`calculate_bmi`**: Reads `weight_kg` and `height_m` from state, computes `bmi`, and updates state.
2. **`label_bmi`**: Reads `bmi` from state, assigns a health `category` (`Underweight`, `Normal`, `Overweight`, `Obese`), and updates state.

#### Graph Visualization

```mermaid
flowchart LR
    S((START)) --> B1[calculate_bmi]
    B1 --> B2[label_bmi]
    B2 --> E((END))
```

#### State Evolution Trace

| Step | Node Executed | State Before | Node Return (Delta) | State After |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | `START` | `{"weight_kg": 80, "height_m": 1.73}` | — | `{"weight_kg": 80, "height_m": 1.73}` |
| **1** | `calculate_bmi` | `{"weight_kg": 80, "height_m": 1.73}` | `{"bmi": 26.73}` | `{"weight_kg": 80, "height_m": 1.73, "bmi": 26.73}` |
| **2** | `label_bmi` | `{"weight_kg": 80, "height_m": 1.73, "bmi": 26.73}` | `{"category": "Overweight"}` | `{"weight_kg": 80, "height_m": 1.73, "bmi": 26.73, "category": "Overweight"}` |

#### Complete Python Example

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define the State schema
class BMIState(TypedDict):
    weight_kg: float
    height_m: float
    bmi: float
    category: str

# 2. Define Nodes
def calculate_bmi(state: BMIState) -> dict:
    weight = state["weight_kg"]
    height = state["height_m"]
    bmi = round(weight / (height ** 2), 2)
    return {"bmi": bmi}

def label_bmi(state: BMIState) -> dict:
    bmi = state["bmi"]
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"
    return {"category": category}

# 3. Build the Graph
builder = StateGraph(BMIState)

builder.add_node("calculate_bmi", calculate_bmi)
builder.add_node("label_bmi", label_bmi)

builder.add_edge(START, "calculate_bmi")
builder.add_edge("calculate_bmi", "label_bmi")
builder.add_edge("label_bmi", END)

# 4. Compile & Invoke
graph = builder.compile()

initial_state = {"weight_kg": 80, "height_m": 1.73}
final_state = graph.invoke(initial_state)

print(final_state)
# Output: {'weight_kg': 80, 'height_m': 1.73, 'bmi': 26.73, 'category': 'Overweight'}
```

> **Key Takeaway:** Notice how `calculate_bmi` only returns `{"bmi": bmi}` and `label_bmi` only returns `{"category": category}`—LangGraph automatically preserves `weight_kg` and `height_m` in the shared state.

---

### 2.4 Simple LLM Workflow: Q&A Node (26:11)

Next, we replace pure Python math with an **LLM call inside a node**. The pattern is identical: the node reads the user's `question` from `State`, invokes a chat model, and returns `{"answer": ...}`.

#### Graph Visualization

```mermaid
flowchart LR
    S((START)) --> Q["llm_qa (Calls Chat Model)"]
    Q --> E((END))
```

#### Complete Python Example

```python
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()  # Loads OPENAI_API_KEY from .env

model = ChatOpenAI(model="gpt-4o-mini")

# 1. Define State
class LLMState(TypedDict):
    question: str
    answer: str

# 2. Define Node
def llm_qa(state: LLMState) -> dict:
    question = state["question"]
    prompt = f"Answer the following question concisely and clearly:\n{question}"
    response = model.invoke(prompt)
    return {"answer": response.content}

# 3. Build Graph
builder = StateGraph(LLMState)
builder.add_node("llm_qa", llm_qa)

builder.add_edge(START, "llm_qa")
builder.add_edge("llm_qa", END)

# 4. Compile & Invoke
graph = builder.compile()

result = graph.invoke({"question": "How far is the moon from the Earth?"})
print(result["answer"])
```

---

### 2.5 Prompt Chaining: Multi-Step Blog Generation (36:55)

**Prompt Chaining** connects **multiple LLM nodes sequentially** where each node enriches the shared state for the next LLM call.

In this example, generating a high-quality blog post is split into two focused stages:
1. **`create_outline`**: Takes `title` $\rightarrow$ asks the LLM to generate a structured `outline`.
2. **`create_blog`**: Takes both `title` and `outline` $\rightarrow$ asks the LLM to write the full `content`.

#### Graph & Data Flow Visualization

```mermaid
flowchart LR
    S((START)) --> O["Node 1: create_outline"]
    O -->|"writes state['outline']"| B["Node 2: create_blog"]
    B -->|"writes state['content']"| E((END))
```

#### State Evolution Trace

| Step | Node Executed | Reads from State | Writes to State |
| :--- | :--- | :--- | :--- |
| **1** | `create_outline` | `title` | `outline` |
| **2** | `create_blog` | `title`, `outline` | `content` |

#### Complete Python Example

```python
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

# 1. Define State
class BlogState(TypedDict):
    title: str
    outline: str
    content: str

# 2. Define Nodes
def create_outline(state: BlogState) -> dict:
    title = state["title"]
    prompt = f"Generate a detailed, structured outline for a blog post titled: '{title}'"
    outline = model.invoke(prompt).content
    return {"outline": outline}

def create_blog(state: BlogState) -> dict:
    title = state["title"]
    outline = state["outline"]
    prompt = (
        f"Write a comprehensive, engaging blog post on the title '{title}' "
        f"using the following outline:\n\n{outline}"
    )
    content = model.invoke(prompt).content
    return {"content": content}

# 3. Build Graph
builder = StateGraph(BlogState)

builder.add_node("create_outline", create_outline)
builder.add_node("create_blog", create_blog)

builder.add_edge(START, "create_outline")
builder.add_edge("create_outline", "create_blog")
builder.add_edge("create_blog", END)

# 4. Compile & Invoke
graph = builder.compile()

final_state = graph.invoke({"title": "Rise of AI Agents in India"})
print("=== OUTLINE ===\n", final_state["outline"])
print("\n=== BLOG POST ===\n", final_state["content"])
```

---

### 2.6 Key Takeaways from Chapter 2

1. **Everything revolves around `State`:** Nodes don't pass raw return values directly to each other like function arguments (`f(g(x))`). Instead, every node **reads from** and **writes partial updates to** the shared `State`.
2. **Nodes can be anything:** A node can be pure Python logic (`calculate_bmi`), a single LLM call (`llm_qa`), an API/tool call, or a multi-step prompt chain.
3. **Why use LangGraph for sequential tasks?** While a 2-step chain could be written in plain Python or LCEL, modeling it in LangGraph gives you **inspectable intermediate state**, **graph visualization**, **streaming**, and the ability to later add **branching, parallelism, or human-in-the-loop** without rewriting your architecture.

---

## Chapter 3: Parallel Workflows in LangGraph (Video 6)

> **Video:** *Parallel Workflows in LangGraph | Agentic AI using LangGraph | Video 6* ([YouTube](https://www.youtube.com/watch?v=O6ryuSpqdOw&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL&index=7))

### 3.1 What is a Parallel Workflow?

A **Parallel Workflow** executes multiple independent nodes **concurrently** in the same superstep, then synchronizes their outputs into a downstream aggregation node before continuing.

This follows the **Fan-Out / Fan-In** pattern:
1. **Fan-Out (Branching):** Connecting a single node (such as `START`) to multiple target nodes with normal edges causes LangGraph to run all of those target nodes in parallel.
2. **Fan-In (Synchronization):** Connecting all parallel branches to a common downstream node causes LangGraph to **wait until every parallel branch finishes** before executing that downstream node.

```mermaid
flowchart LR
    S((START)) --> B1["Branch 1 (Concurrent)"]
    S --> B2["Branch 2 (Concurrent)"]
    S --> B3["Branch 3 (Concurrent)"]
    B1 --> Agg["Fan-In / Aggregator"]
    B2 --> Agg
    B3 --> Agg
    Agg --> E((END))
```

#### Why Use Parallel Workflows?
- **Lower Latency:** Independent LLM calls or API/tool calls run simultaneously instead of waiting one-by-one.
- **Separation of Concerns:** Each branch focuses on a single, specialized metric or evaluation criterion.
- **Clean Synchronization:** LangGraph's Pregel superstep model automatically handles waiting for all branches and merging their state updates atomically.

---

### 3.2 First Workflow (Non-LLM): Batsman Score Analysis

To see parallel execution without LLM calls first, we can build a **Cricket Batsman Analysis** workflow. Given `runs`, `balls`, `fours`, and `sixes`, three independent nodes compute metrics in parallel, and a `summary` node combines them:

1. **`calculate_sr`**: Strike Rate $= \frac{\text{runs}}{\text{balls}} \times 100$
2. **`calculate_bpb`**: Balls Per Boundary $= \frac{\text{balls}}{\text{fours} + \text{sixes}}$
3. **`calculate_boundary_percent`**: Boundary Run Percentage $= \frac{(\text{fours} \times 4) + (\text{sixes} \times 6)}{\text{runs}} \times 100$
4. **`summary`**: Formats all three computed metrics into a readable report.

#### Graph Visualization

```mermaid
flowchart LR
    S((START)) --> SR[calculate_sr]
    S --> BPB[calculate_bpb]
    S --> BP[calculate_boundary_percent]
    SR --> SUM[summary]
    BPB --> SUM
    BP --> SUM
    SUM --> E((END))
```

#### Why No Reducer Is Needed Here
Notice that each parallel node writes to a **different key** in `BatsmanState` (`sr`, `bpb`, `boundary_percent`). Because there is no key collision—and because each node returns **only a partial `dict`** containing its own key—LangGraph can merge all three updates cleanly after Superstep 1.

> **Important:** If a parallel node returned the entire `state` dict instead of a partial dict (e.g., `return state`), all three nodes would attempt to overwrite `runs`, `balls`, etc., in the same superstep, triggering an `InvalidUpdateError` in LangGraph.

#### Complete Python Example

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define State
class BatsmanState(TypedDict):
    runs: int
    balls: int
    fours: int
    sixes: int

    sr: float
    bpb: float
    boundary_percent: float
    summary: str

# 2. Define Parallel Nodes (each returns ONLY its own key)
def calculate_sr(state: BatsmanState) -> dict:
    sr = round((state["runs"] / state["balls"]) * 100, 2)
    return {"sr": sr}

def calculate_bpb(state: BatsmanState) -> dict:
    bpb = round(state["balls"] / (state["fours"] + state["sixes"]), 2)
    return {"bpb": bpb}

def calculate_boundary_percent(state: BatsmanState) -> dict:
    boundary_runs = (state["fours"] * 4) + (state["sixes"] * 6)
    boundary_percent = round((boundary_runs / state["runs"]) * 100, 2)
    return {"boundary_percent": boundary_percent}

# 3. Define Fan-In Aggregator Node
def summary(state: BatsmanState) -> dict:
    report = (
        f"Strike Rate: {state['sr']}\n"
        f"Balls per Boundary: {state['bpb']}\n"
        f"Boundary Percentage: {state['boundary_percent']}%"
    )
    return {"summary": report}

# 4. Build Graph
builder = StateGraph(BatsmanState)

builder.add_node("calculate_sr", calculate_sr)
builder.add_node("calculate_bpb", calculate_bpb)
builder.add_node("calculate_boundary_percent", calculate_boundary_percent)
builder.add_node("summary", summary)

# Fan-Out from START
builder.add_edge(START, "calculate_sr")
builder.add_edge(START, "calculate_bpb")
builder.add_edge(START, "calculate_boundary_percent")

# Fan-In to summary
builder.add_edge("calculate_sr", "summary")
builder.add_edge("calculate_bpb", "summary")
builder.add_edge("calculate_boundary_percent", "summary")
builder.add_edge("summary", END)

# 5. Compile & Invoke
graph = builder.compile()

initial_state = {"runs": 100, "balls": 50, "fours": 6, "sixes": 4}
final_state = graph.invoke(initial_state)
print(final_state["summary"])
```

---

### 3.3 Handling Shared State Keys in Parallel Workflows (Reducers)

What happens if **multiple parallel nodes need to write to the same state key** (for example, appending their scores into a shared `individual_scores` list)?

- **Without a reducer:** LangGraph raises an `InvalidUpdateError` because two nodes in the same superstep are trying to overwrite the same key simultaneously.
- **With a reducer (`Annotated[list[int], operator.add]`):** LangGraph knows how to combine updates from all parallel nodes into a single list.

| Scenario | State Definition | Parallel Behavior |
| :--- | :--- | :--- |
| Distinct keys per node | `sr: float`, `bpb: float` | No reducer needed; each node updates its own key |
| Shared list across nodes | `individual_scores: Annotated[list[int], operator.add]` | Safe; LangGraph concatenates all returned lists |

---

### 3.4 LLM Parallel Workflow: UPSC Essay Evaluator

This is the **flagship real-world parallel workflow** from the class. Instead of asking one LLM to evaluate everything in a single giant prompt—or running three evaluations one after another—we run **three specialized LLM evaluators concurrently** in the same superstep, cutting total latency by ~3x.

#### How the Architecture Works (3 Key Pieces)

1. **Structured Outputs (`EvaluationSchema` + `with_structured_output`):**
   Each evaluator node needs to return **two things**: detailed text feedback and a numeric score (0–10). Using a Pydantic `BaseModel` with `model.with_structured_output(EvaluationSchema)` guarantees the LLM returns a clean `output.feedback` (`str`) and `output.score` (`int`) without manual regex or JSON parsing.
2. **Mixed State Design (`UPSCState`):**
   - `language_feedback`, `analysis_feedback`, `clarity_feedback`: Normal `str` fields—each is written by **only one** node, so no reducer is needed.
   - `individual_scores: Annotated[list[int], operator.add]`: Shared by **all three** parallel nodes. Each node returns `{"individual_scores": [output.score]}` (a 1-element list), and `operator.add` concatenates them into `[score1, score2, score3]`.
3. **Fan-In Aggregation (`final_evaluation`):**
   LangGraph waits for all three LLM calls to finish, then `final_evaluation` reads all three feedbacks to generate `overall_feedback` and computes `avg_score = sum(individual_scores) / len(individual_scores)`.

#### Deep Dive: How Structured Outputs (`with_structured_output`) Work

Normally, `model.invoke(prompt).content` returns an unstructured `str`. If you need **both** a numeric `score` (for math/averaging) and `feedback` (for text), parsing a raw string with regex or `.split()` is fragile.

`model.with_structured_output(Schema)` solves this in two steps:
1. **Define a Pydantic `BaseModel`:** Declare the exact fields, types, and constraints (`Field(description=..., ge=0, le=10)`). The descriptions tell the LLM what each field means.
2. **Wrap the model:** `structured_model = model.with_structured_output(EvaluationSchema)` forces the LLM (via tool calling / JSON schema) to return a validated `EvaluationSchema` instance instead of a raw string.

| Method | Return Type | Example Access | Best For |
| :--- | :--- | :--- | :--- |
| `model.invoke(prompt)` | `AIMessage` (`.content` is `str`) | `res.content` | Free-form text, summaries, chat |
| `structured_model.invoke(prompt)` | `EvaluationSchema` (Pydantic object) | `res.score`, `res.feedback` | Scores, routing labels, extracted fields |

#### Graph & State Flow Visualization

```mermaid
flowchart LR
    S((START)) --> L["evaluate_language"]
    S --> A["evaluate_analysis"]
    S --> T["evaluate_thought"]
    L -->|"writes language_feedback + appends [score]"| F["final_evaluation"]
    A -->|"writes analysis_feedback + appends [score]"| F
    T -->|"writes clarity_feedback + appends [score]"| F
    F -->|"writes overall_feedback + avg_score"| E((END))
```

#### Superstep-by-Superstep State Trace

| Superstep | Active Node(s) | Updates Returned | State After Reducer Merge |
| :--- | :--- | :--- | :--- |
| **Input** | `START` | — | `{"essay": "..."}` |
| **1 (Parallel)** | `evaluate_language`<br>`evaluate_analysis`<br>`evaluate_thought` | `{"language_feedback": "...", "individual_scores": [8]}`<br>`{"analysis_feedback": "...", "individual_scores": [7]}`<br>`{"clarity_feedback": "...", "individual_scores": [9]}` | All 3 feedbacks set;<br>`individual_scores: [8, 7, 9]` |
| **2 (Fan-In)** | `final_evaluation` | `{"overall_feedback": "...", "avg_score": 8.0}` | Complete final state |

#### Complete Python Example

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

# 1. Structured Output Schema for each LLM evaluator
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback for the essay on this criterion")
    score: int = Field(description="Score out of 10", ge=0, le=10)

structured_model = model.with_structured_output(EvaluationSchema)

# 2. Define Graph State (with reducer on individual_scores)
class UPSCState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float

# 3. Define Parallel LLM Nodes
def evaluate_language(state: UPSCState) -> dict:
    prompt = (
        "Evaluate the language quality (grammar, vocabulary, fluency) of the following essay "
        f"and assign a score out of 10:\n\n{state['essay']}"
    )
    output = structured_model.invoke(prompt)
    return {
        "language_feedback": output.feedback,
        "individual_scores": [output.score],
    }

def evaluate_analysis(state: UPSCState) -> dict:
    prompt = (
        "Evaluate the depth of analysis and critical reasoning of the following essay "
        f"and assign a score out of 10:\n\n{state['essay']}"
    )
    output = structured_model.invoke(prompt)
    return {
        "analysis_feedback": output.feedback,
        "individual_scores": [output.score],
    }

def evaluate_thought(state: UPSCState) -> dict:
    prompt = (
        "Evaluate the clarity of thought and logical flow of the following essay "
        f"and assign a score out of 10:\n\n{state['essay']}"
    )
    output = structured_model.invoke(prompt)
    return {
        "clarity_feedback": output.feedback,
        "individual_scores": [output.score],
    }

# 4. Define Fan-In Aggregation Node
def final_evaluation(state: UPSCState) -> dict:
    summary_prompt = (
        "Based on the following three evaluations, write a concise overall feedback:\n\n"
        f"- Language: {state['language_feedback']}\n"
        f"- Analysis: {state['analysis_feedback']}\n"
        f"- Clarity: {state['clarity_feedback']}"
    )
    overall_feedback = model.invoke(summary_prompt).content
    avg_score = sum(state["individual_scores"]) / len(state["individual_scores"])
    return {
        "overall_feedback": overall_feedback,
        "avg_score": round(avg_score, 2),
    }

# 5. Build Graph
builder = StateGraph(UPSCState)

builder.add_node("evaluate_language", evaluate_language)
builder.add_node("evaluate_analysis", evaluate_analysis)
builder.add_node("evaluate_thought", evaluate_thought)
builder.add_node("final_evaluation", final_evaluation)

# Fan-Out
builder.add_edge(START, "evaluate_language")
builder.add_edge(START, "evaluate_analysis")
builder.add_edge(START, "evaluate_thought")

# Fan-In
builder.add_edge("evaluate_language", "final_evaluation")
builder.add_edge("evaluate_analysis", "final_evaluation")
builder.add_edge("evaluate_thought", "final_evaluation")
builder.add_edge("final_evaluation", END)

# 6. Compile & Invoke
graph = builder.compile()

sample_essay = """
India's rapid digital public infrastructure growth—led by UPI and Aadhaar—has transformed
financial inclusion. However, bridging the urban-rural digital divide and strengthening
data privacy frameworks remain essential for sustainable, equitable progress.
"""

result = graph.invoke({"essay": sample_essay})
print("Individual Scores:", result["individual_scores"])
print("Average Score:", result["avg_score"])
print("Overall Feedback:\n", result["overall_feedback"])
```

---

### 3.5 Key Takeaways from Chapter 3

1. **Fan-Out is automatic:** Adding multiple `add_edge(source, target)` calls from the same source node runs all target nodes concurrently in the same superstep.
2. **Fan-In synchronizes automatically:** A downstream node with multiple incoming edges waits until **all** parallel branches finish before executing.
3. **Partial `dict` returns are mandatory in parallel branches:** Never return the full `state` object from a parallel node; return only the key(s) that node computed.
4. **Use Reducers for shared keys:** Whenever multiple parallel nodes update the same state key (like `individual_scores`), attach a reducer such as `Annotated[list[int], operator.add]` to prevent `InvalidUpdateError`.
5. **Structured Outputs pair naturally with parallel evaluation:** Using `model.with_structured_output(PydanticModel)` ensures every parallel LLM branch returns predictable, typed fields that can be cleanly aggregated downstream.


---

## Chapter 4: Conditional Workflows in LangGraph (Video 7)

### 4.1 What is a Conditional Workflow?

In **Sequential** (Chapter 2) and **Parallel** (Chapter 3) workflows, the execution path is fixed—every node runs in a predetermined order. A **Conditional Workflow** introduces **dynamic branching** (similar to `if / elif / else` statements in Python), where the next node to execute depends on runtime state, deterministic rules, or LLM outputs.

```text
                ┌───(condition A)──▶ node_A ───┐
START ──▶ eval ─┼───(condition B)──▶ node_B ───┼──▶ END
                └───(condition C)──▶ node_C ───┘
```

---

### 4.2 Core Mechanism: `add_conditional_edges`

LangGraph implements branching via `builder.add_conditional_edges(...)`:

```python
builder.add_conditional_edges(
    source_node,       # The node after which branching occurs
    routing_function,  # Inspects state and returns the next node name (or key)
    path_map           # Optional dict mapping return values -> target node names
)
```

- **Routing Function:** Takes `state` as input and returns a `str` (ideally typed with `Literal["node_a", "node_b"]` so LangGraph can validate and visualize the branches).
- **Direct vs. Mapped Routing:**
  - If the routing function returns the exact target node name (or `END`), `path_map` is optional.
  - If the routing function returns semantic labels (e.g., `"positive"`, `"negative"`), pass `{"positive": "handle_positive", "negative": "handle_negative"}` as `path_map`.

---

### 4.3 Example 1: Deterministic Conditional Workflow (Quadratic Equation Solver)

A rule-based workflow that computes the discriminant $D = b^2 - 4ac$ for $ax^2 + bx + c = 0$ and routes to the appropriate root-calculation node:

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

class QuadState(TypedDict):
    a: int
    b: int
    c: int
    equation: str
    discriminant: float
    result: str

def show_equation(state: QuadState) -> dict:
    eq = f"{state['a']}x^2 + {state['b']}x + {state['c']} = 0"
    return {"equation": eq}

def calculate_discriminant(state: QuadState) -> dict:
    d = state["b"] ** 2 - 4 * state["a"] * state["c"]
    return {"discriminant": d}

def real_roots(state: QuadState) -> dict:
    d = state["discriminant"]
    r1 = (-state["b"] + d ** 0.5) / (2 * state["a"])
    r2 = (-state["b"] - d ** 0.5) / (2 * state["a"])
    return {"result": f"Two real roots: {r1:.2f} and {r2:.2f}"}

def repeated_roots(state: QuadState) -> dict:
    r = -state["b"] / (2 * state["a"])
    return {"result": f"One repeated root: {r:.2f}"}

def no_real_roots(state: QuadState) -> dict:
    return {"result": "No real roots (complex roots)."}

# Routing function
def check_condition(state: QuadState) -> Literal["real_roots", "repeated_roots", "no_real_roots"]:
    if state["discriminant"] > 0:
        return "real_roots"
    elif state["discriminant"] == 0:
        return "repeated_roots"
    else:
        return "no_real_roots"

builder = StateGraph(QuadState)
builder.add_node("show_equation", show_equation)
builder.add_node("calculate_discriminant", calculate_discriminant)
builder.add_node("real_roots", real_roots)
builder.add_node("repeated_roots", repeated_roots)
builder.add_node("no_real_roots", no_real_roots)

builder.add_edge(START, "show_equation")
builder.add_edge("show_equation", "calculate_discriminant")
builder.add_conditional_edges("calculate_discriminant", check_condition)

builder.add_edge("real_roots", END)
builder.add_edge("repeated_roots", END)
builder.add_edge("no_real_roots", END)

graph = builder.compile()
print(graph.invoke({"a": 1, "b": -5, "c": 6})["result"])
```

---

### 4.4 Example 2: LLM-Driven Conditional Workflow (Review & Support Handling)

An LLM-powered workflow that classifies a customer review's sentiment using structured output, then routes **positive** reviews to an appreciation reply and **negative** reviews to a diagnosis + support resolution flow:

```python
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

model = ChatOpenAI(model="gpt-4o-mini")

class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the customer review"
    )

class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"]
    tone: Literal["angry", "frustrated", "disappointed", "calm"]
    urgency: Literal["low", "medium", "high"]

structured_sentiment = model.with_structured_output(SentimentSchema)
structured_diagnosis = model.with_structured_output(DiagnosisSchema)

class ReviewState(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str

def find_sentiment(state: ReviewState) -> dict:
    prompt = f"Determine the sentiment of this review:\n{state['review']}"
    out = structured_sentiment.invoke(prompt)
    return {"sentiment": out.sentiment}

def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
    if state["sentiment"] == "positive":
        return "positive_response"
    return "run_diagnosis"

def positive_response(state: ReviewState) -> dict:
    prompt = f"Write a warm thank-you reply to this positive review:\n{state['review']}"
    return {"response": model.invoke(prompt).content}

def run_diagnosis(state: ReviewState) -> dict:
    prompt = f"Diagnose the issue type, tone, and urgency of this negative review:\n{state['review']}"
    out = structured_diagnosis.invoke(prompt)
    return {"diagnosis": out.model_dump()}

def negative_response(state: ReviewState) -> dict:
    d = state["diagnosis"]
    prompt = (
        f"The user had a {d['issue_type']} issue, sounded {d['tone']}, "
        f"with {d['urgency']} urgency. Write an empathetic resolution message."
    )
    return {"response": model.invoke(prompt).content}

builder = StateGraph(ReviewState)
builder.add_node("find_sentiment", find_sentiment)
builder.add_node("positive_response", positive_response)
builder.add_node("run_diagnosis", run_diagnosis)
builder.add_node("negative_response", negative_response)

builder.add_edge(START, "find_sentiment")
builder.add_conditional_edges("find_sentiment", check_sentiment)
builder.add_edge("positive_response", END)
builder.add_edge("run_diagnosis", "negative_response")
builder.add_edge("negative_response", END)

graph = builder.compile()
```

---

### 4.5 Key Takeaways from Chapter 4

1. **Conditional edges enable dynamic routing:** Use `add_conditional_edges(source, routing_fn)` to branch execution based on runtime state.
2. **Type-hint routing functions with `Literal[...]`:** Returning a `Literal` of valid node names enables LangGraph to validate paths and render accurate graph visualizations.
3. **Separate decision logic from work:** Keep nodes focused on updating state, and keep routing functions focused purely on inspecting state and returning the next node name.
4. **Structured outputs make LLM routing reliable:** Pairing `with_structured_output(...)` with `Literal` fields guarantees the LLM returns an exact value your routing function can branch on safely.


---

## Chapter 5: Iterative Workflows in LangGraph (Video 8)

### 5.1 Building the Intuition: Why Loops Matter

Think about how you write an important email, a blog post, or a piece of code. You rarely write it once and hit send. Instead, you follow a natural **feedback loop**:

1. **Draft:** You write a first version.
2. **Critique:** You (or a reviewer) read it and spot what's weak—maybe it's too long, unclear, or misses the point.
3. **Refine:** You rewrite it using that feedback.
4. **Repeat:** You check it again. Once it's good enough (or you're out of time), you stop.

In Chapters 2, 3, and 4, every graph we built was a **DAG (Directed Acyclic Graph)**—data always moved forward and never went back. That works great when you know the exact steps in advance, but **true agentic behavior requires self-correction**.

In LangGraph, an **Iterative Workflow** is simply a graph with a **cycle (loop)**: a conditional edge that can point *backward* to an earlier node instead of forward to `END`.

```mermaid
flowchart LR
    START([START]) --> gen[generate_tweet]
    gen --> eval[evaluate_tweet]
    eval -->|needs_improvement & iter < max| opt[optimize_tweet]
    opt --> eval
    eval -->|approved OR iter >= max| END([END])
```

---

### 5.2 How to Design an Iterative Workflow in LangGraph

Before writing any code, let's think through the **four design questions** you should ask whenever you build a loop in LangGraph:

#### 1. What does the State need to remember?
In a loop, nodes run multiple times. So your `State` needs three kinds of fields:
- **Working data:** The current draft (`tweet`), current `evaluation`, and current `feedback`.
- **Loop control:** `iteration` (which attempt we're on) and `max_iteration` (when to force-stop).
- **Audit history (with Reducers):** If `generate_tweet` and `optimize_tweet` both write to `tweet`, `tweet` only holds the *latest* version. If you want to see every draft and every piece of feedback, add `tweet_history` and `feedback_history` using `Annotated[list[str], operator.add]` so each pass **appends** instead of overwriting.

#### 2. How do we separate the roles?
A common mistake is asking one node to both write and critique. Keeping them separate gives much better results:
- **Generator (`generate_tweet`):** Focuses purely on creating Draft 1.
- **Evaluator (`evaluate_tweet`):** Acts like a strict editor. Uses `with_structured_output(...)` so it *must* return a clean `approved` / `needs_improvement` decision plus actionable `feedback`.
- **Optimizer (`optimize_tweet`):** Takes the current `tweet` + `feedback`, rewrites it, and increments `iteration`.

#### 3. How do we wire the loop?
You don't need a special "loop" API in LangGraph. You build it with two ordinary pieces:
1. A **conditional edge** from `evaluate` that routes to either `optimize` or `END`.
2. A **normal edge** from `optimize` back to `evaluate` (`builder.add_edge("optimize", "evaluate")`).

#### 4. How do we prevent infinite loops?
What if the Evaluator is too strict and *never* approves?
- **In your router:** Always check `state["iteration"] >= state["max_iteration"]` as an exit condition.
- **In LangGraph's runtime:** LangGraph also has a built-in `recursion_limit` (default `25` supersteps) that raises an error if a graph runs too long. You can adjust it via `graph.invoke(input, config={"recursion_limit": 50})`.

```mermaid
sequenceDiagram
    participant S as State
    participant G as generate_tweet
    participant E as evaluate_tweet
    participant O as optimize_tweet

    G->>S: Draft 1 + tweet_history=[Draft 1]
    E->>S: "needs_improvement" + feedback_history=[F1]
    Note over E,O: Router sees needs_improvement & iter (1) < max (5)
    O->>S: Draft 2 + iter=2 + tweet_history=[Draft 1, Draft 2]
    E->>S: "approved" + feedback_history=[F1, F2]
    Note over E: Router sees "approved" -> END
```

---

### 5.3 Step-by-Step Implementation: Tweet Generator, Evaluator & Optimizer

Instead of reading one big script, let's build this iterative workflow piece by piece and understand the logic behind each step.

#### Step 1: Set Up LLMs and the Evaluator's Structured Output

Notice we use **three** LLM roles:
- `generator_llm` & `optimizer_llm` use `temperature=0.7` so they are creative.
- `evaluator_llm` uses `temperature=0.0` so its judging is strict and consistent.
- We wrap `evaluator_llm` with `with_structured_output(TweetEvaluation)` so the judge **must** return an exact `"approved"` or `"needs_improvement"` decision—never free-form text that our router would fail to parse.

```python
import operator
from typing import TypedDict, Literal, Annotated
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

generator_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
evaluator_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
optimizer_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

class TweetEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(
        description="Whether the tweet meets quality standards."
    )
    feedback: str = Field(
        description="Constructive feedback explaining what works and what to improve."
    )

structured_evaluator = evaluator_llm.with_structured_output(TweetEvaluation)
```

#### Step 2: Define the Graph State

Every node reads from and writes to `TweetState`. Notice the two `Annotated[list[str], operator.add]` fields:
- `tweet` and `feedback` are overwritten on each pass so they always hold the **current** draft and critique.
- `tweet_history` and `feedback_history` use `operator.add` so every draft and critique is **appended** across iterations.

```python
class TweetState(TypedDict):
    topic: str
    tweet: str
    evaluation: Literal["approved", "needs_improvement"]
    feedback: str
    iteration: int
    max_iteration: int

    # Accumulated across iterations via operator.add
    tweet_history: Annotated[list[str], operator.add]
    feedback_history: Annotated[list[str], operator.add]
```

#### Step 3: Build the Three Nodes

Each node has one focused job and returns a **partial dict** containing only the keys it updates:

1. **`generate_tweet`** — Creates the first draft from `state["topic"]` and records it in `tweet_history` (as a 1-element list `[response]` so `operator.add` can concatenate it).
```python
def generate_tweet(state: TweetState) -> dict:
    messages = [
        SystemMessage(content="You are a witty, concise tech Twitter/X creator."),
        HumanMessage(content=(
            f"Write a short, engaging tweet about: {state['topic']}. "
            "Keep it under 280 characters, punchy, and avoid generic hashtags."
        )),
    ]
    response = generator_llm.invoke(messages).content
    return {
        "tweet": response,
        "tweet_history": [response],
    }
```

2. **`evaluate_tweet`** — Judges `state["tweet"]` using `structured_evaluator` and saves the decision + feedback.
```python
def evaluate_tweet(state: TweetState) -> dict:
    messages = [
        SystemMessage(content=(
            "You are a strict social media editor. Reject tweets that are generic, "
            "too long (>280 chars), or lack a strong hook."
        )),
        HumanMessage(content=(
            f"Evaluate this tweet on '{state['topic']}':\n\n{state['tweet']}"
        )),
    ]
    result = structured_evaluator.invoke(messages)
    return {
        "evaluation": result.evaluation,
        "feedback": result.feedback,
        "feedback_history": [result.feedback],
    }
```

3. **`optimize_tweet`** — Rewrites `state["tweet"]` using `state["feedback"]`, **increments `iteration`**, and appends the new draft to `tweet_history`.
```python
def optimize_tweet(state: TweetState) -> dict:
    messages = [
        SystemMessage(content="You are a senior copywriter refining a tweet based on editor feedback."),
        HumanMessage(content=(
            f"Original tweet:\n{state['tweet']}\n\n"
            f"Editor feedback:\n{state['feedback']}\n\n"
            "Rewrite the tweet to address all feedback while staying under 280 characters."
        )),
    ]
    improved = optimizer_llm.invoke(messages).content
    return {
        "tweet": improved,
        "iteration": state["iteration"] + 1,
        "tweet_history": [improved],
    }
```

#### Step 4: Write the Routing Function

This is the **brain of the loop**. It runs right after `evaluate_tweet` and decides:
- If the tweet is `"approved"` **OR** we've hit `max_iteration`, return `"approved"` (which maps to `END`).
- Otherwise, return `"needs_improvement"` (which maps to `"optimize"`).

```python
def route_evaluation(state: TweetState) -> Literal["approved", "needs_improvement"]:
    if state["evaluation"] == "approved" or state["iteration"] >= state["max_iteration"]:
        return "approved"
    return "needs_improvement"
```

#### Step 5: Wire the Graph, Compile, and Run

Notice the two lines that create the cycle:
1. `builder.add_conditional_edges("evaluate", route_evaluation, {"approved": END, "needs_improvement": "optimize"})`
2. `builder.add_edge("optimize", "evaluate")` — sends the refined tweet right back to the evaluator.

```python
builder = StateGraph(TweetState)

builder.add_node("generate", generate_tweet)
builder.add_node("evaluate", evaluate_tweet)
builder.add_node("optimize", optimize_tweet)

builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
builder.add_conditional_edges(
    "evaluate",
    route_evaluation,
    {
        "approved": END,
        "needs_improvement": "optimize",
    },
)
builder.add_edge("optimize", "evaluate")

graph = builder.compile()

initial_state = {
    "topic": "Why LangGraph beats simple LLM chains for agents",
    "iteration": 1,
    "max_iteration": 5,
    "tweet_history": [],
    "feedback_history": [],
}

final_state = graph.invoke(initial_state)

print("Final Tweet:\n", final_state["tweet"])
print("\nTotal Iterations:", final_state["iteration"])
print("Drafts Generated:", len(final_state["tweet_history"]))
```

---

### 5.4 Step-by-Step Execution Trace

Suppose `max_iteration = 5` and the first draft is rejected once before being approved:

1. **Superstep 1 (`generate`):** Creates Draft 1, appends to `tweet_history` (`len = 1`).
2. **Superstep 2 (`evaluate`):** Critic returns `evaluation = "needs_improvement"` + feedback, appends to `feedback_history`.
3. **Router (`route_evaluation`):** `evaluation != "approved"` and `iteration (1) < 5` $\rightarrow$ routes to `optimize`.
4. **Superstep 3 (`optimize`):** Rewrites tweet into Draft 2, increments `iteration` to `2`, appends Draft 2 to `tweet_history` (`len = 2`).
5. **Superstep 4 (`evaluate`):** Critic evaluates Draft 2 and returns `evaluation = "approved"`.
6. **Router (`route_evaluation`):** `evaluation == "approved"` $\rightarrow$ routes to `END`.

---

### 5.5 Key Takeaways from Chapter 5

1. **Cycles = Conditional Edge + Back-Edge:** An iterative loop in LangGraph is simply a `add_conditional_edges` call that can route back to an earlier node (e.g., `optimize -> evaluate`).
2. **Always bound your loops:** Combine `iteration` / `max_iteration` in state with a clear exit condition in your routing function so the graph never loops forever.
3. **Use `operator.add` for auditability:** Accumulating `tweet_history` and `feedback_history` lets you debug how the agent improved across iterations.
4. **Separate Generator, Evaluator, and Optimizer roles:** Using distinct system prompts (or even different models/temperatures) for generation vs. evaluation produces much stronger self-correction.

---

## Chapter 6: Building a Chatbot using LangGraph (Video 9)

### 6.1 The Core Problem: LLMs Are Stateless by Default

Every raw LLM API call (e.g., `llm.invoke("Hi, I'm Nitish")`) is **completely stateless**. The model server does not remember your previous request. If you send a second request `"What is my name?"`, the LLM has no idea who you are unless **your application** sends the entire prior conversation back in the prompt.

To turn a stateless LLM into a stateful chatbot, your architecture must solve four engineering problems:
1. **Structured Message Representation:** Distinguishing who said what (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`).
2. **State Accumulation (Reducers):** Appending new messages to the existing conversation history without accidentally overwriting or duplicating earlier turns.
3. **Persistence Across Invocations:** Saving the state somewhere outside Python's temporary call stack so that when `graph.invoke()` finishes, the conversation isn't lost.
4. **Session Isolation (`thread_id`):** Keeping User A's conversation completely separate from User B's conversation when both hit the same compiled graph.

```mermaid
flowchart LR
    S((START)) --> C[chat_node]
    C --> E((END))
```

At first glance, a 1-node graph (`START -> chat_node -> END`) looks trivial. The real engineering power comes from **what wraps that node**: the `add_messages` reducer, the **Checkpointer** (Pregel persistence layer), and **thread-scoped state snapshots**.

---

### 6.2 Message Types & Why `BaseMessage` Matters

In LangChain/LangGraph, conversations are not stored as raw strings. They are stored as a list of **`BaseMessage`** subclasses:

| Message Class | Role in Conversation | Typical Use |
| :--- | :--- | :--- |
| **`SystemMessage`** | `system` | Sets behavior, persona, or constraints at the start of the conversation. |
| **`HumanMessage`** | `user` | Represents input from the end user. |
| **`AIMessage`** | `assistant` | Represents the model's reply (including `tool_calls`, token usage metadata, and a unique `id`). |
| **`ToolMessage`** | `tool` | Carries the output of a tool call back to the LLM (linked via `tool_call_id`). |

Why use message objects instead of plain strings?
- **Role separation:** The LLM needs to know which text came from the user vs. its own previous outputs so it doesn't hallucinate or continue the wrong speaker's turn.
- **Metadata & IDs:** Every `BaseMessage` can carry an `id` (auto-generated UUID if not provided), `response_metadata` (token counts, model name, finish reason), and `additional_kwargs`. The `id` field is critical for how `add_messages` works.

---

### 6.3 Deep Dive: `ChatState` and How `add_messages` Works Internally

If you define a `TypedDict` state **without** a reducer:

```python
class BrokenChatState(TypedDict):
    messages: list[BaseMessage]  # ❌ No reducer!
```

Every time a node returns `{"messages": [response]}`, LangGraph **overwrites** `state["messages"]` with `[response]`. The entire conversation history is wiped out on every turn.

To fix this, you attach the **`add_messages`** reducer using `Annotated`:

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

> **Shortcut:** LangGraph also ships `MessagesState` (`from langgraph.graph import MessagesState`), which is a pre-built `TypedDict` containing `messages: Annotated[list[AnyMessage], add_messages]`. You can subclass it if you want extra fields (e.g., `class MyState(MessagesState): user_name: str`).

#### How `add_messages` Differs from `operator.add`

You might wonder: *why not just use `Annotated[list[BaseMessage], operator.add]`?*

Both append lists, but `add_messages` does **three extra things** that `operator.add` cannot do:
1. **Automatic Deserialization / Coercion:** If you pass a dict like `{"role": "user", "content": "hi"}` or a tuple `("user", "hi")`, `add_messages` converts it into a proper `HumanMessage` object before storing it. `operator.add` would just store the raw dict and crash downstream code expecting `.content`.
2. **ID-Based Upserts (Update in Place):** Every message has an `id`. If a node returns a message whose `id` **already exists** in `state["messages"]`, `add_messages` **replaces** the old message at that index instead of appending a duplicate. This is essential for:
   - Streaming/editing a message in place.
   - Human-in-the-loop workflows where a human modifies an `AIMessage` before resuming.
3. **Message Deletion (`RemoveMessage`):** If you pass `RemoveMessage(id="...")`, `add_messages` removes that message from the list—useful for trimming old context to stay within token limits.

---

### 6.4 Building & Compiling the Basic Chatbot Graph

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

llm = ChatOpenAI(model="gpt-4o-mini")

def chat_node(state: ChatState) -> dict:
    """
    Reads the full conversation history from state["messages"],
    sends it to the LLM, and returns the new AIMessage wrapped in a list.
    """
    messages = state["messages"]
    response = llm.invoke(messages)
    # Return ONLY the new message. The add_messages reducer handles appending it
    # to the existing state["messages"] list.
    return {"messages": [response]}

# 1. Initialize the graph builder with the state schema
builder = StateGraph(ChatState)

# 2. Register the node
builder.add_node("chat_node", chat_node)

# 3. Wire the edges: START -> chat_node -> END
builder.add_edge(START, "chat_node")
builder.add_edge("chat_node", END)

# 4. Compile into a runnable Pregel graph
chatbot = builder.compile()
```

#### What Happens When You Call `chatbot.invoke(...)`?
1. **Input Application:** LangGraph takes `{"messages": [HumanMessage(content="Hi, I'm Nitish!")]}` and runs `add_messages([], [HumanMessage(...)])`.
2. **Superstep 1 (`chat_node`):** `chat_node` receives `state` containing `[HumanMessage("Hi, I'm Nitish!")]`. It calls `llm.invoke(messages)` and returns `{"messages": [AIMessage("Hello Nitish! How can I help?")]}`.
3. **Reducer Execution:** LangGraph runs `add_messages` again, combining `[HumanMessage(...)]` with `[AIMessage(...)]`.
4. **Termination:** The edge `chat_node -> END` is followed, and `invoke()` returns the final `ChatState` containing both messages.

**The Limitation:** Because `chatbot` was compiled *without* a checkpointer, its state lives only for the duration of that single `invoke()` call. Calling `chatbot.invoke()` a second time starts from an empty `[]` again.

---

### 6.5 Persistence & Memory: How Checkpointers Work

To give the chatbot memory across multiple `invoke()` calls, you compile the graph with a **Checkpointer**.

```mermaid
flowchart LR
    U[User Input + thread_id] --> CP[(Checkpointer / DB)]
    CP -->|1. Load latest checkpoint| G[LangGraph: add_messages + chat_node]
    G -->|2. Save new checkpoint| CP
    G --> R[Return AI Response]
```

#### What Is a Checkpoint?
At the end of **every superstep**, if a checkpointer is attached, LangGraph serializes a **StateSnapshot** (called a `Checkpoint`) and saves it under:
- **`thread_id`**: Identifies the conversation/session (e.g., `"user-42-session-1"`).
- **`checkpoint_id`**: A monotonically increasing UUID for that specific step in the conversation.

When you call `graph.invoke(new_input, config={"configurable": {"thread_id": "user-42-session-1"}})`:
1. LangGraph queries the checkpointer for the **latest checkpoint** matching `thread_id`.
2. It loads the saved `messages` list into state.
3. It applies your `new_input` using `add_messages` (appending the new `HumanMessage` to the loaded history).
4. It runs `chat_node` with the **full** history.
5. It saves a new checkpoint with the updated `messages` list.

#### Option A: `MemorySaver` (In-Memory, for Development & Testing)

`MemorySaver` stores checkpoints in a Python dictionary in RAM. It is fast and requires zero setup, **but all data is lost when the Python process restarts**.

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
chatbot_with_memory = builder.compile(checkpointer=checkpointer)

# Thread 1: Nitish's conversation
config_1 = {"configurable": {"thread_id": "thread-1"}}

chatbot_with_memory.invoke(
    {"messages": [HumanMessage(content="Hi, my name is Nitish.")]},
    config=config_1,
)

# Second call on the SAME thread_id -> remembers Turn 1
res_1 = chatbot_with_memory.invoke(
    {"messages": [HumanMessage(content="What is my name?")]},
    config=config_1,
)
print(res_1["messages"][-1].content)  # -> "Your name is Nitish."

# Thread 2: A completely different user -> isolated state
config_2 = {"configurable": {"thread_id": "thread-2"}}
res_2 = chatbot_with_memory.invoke(
    {"messages": [HumanMessage(content="What is my name?")]},
    config=config_2,
)
print(res_2["messages"][-1].content)  # -> "I don't know your name yet."
```

#### Option B: `SqliteSaver` (Disk-Persisted, for Local Apps & Prototypes)

`SqliteSaver` writes checkpoints to a local `.db` file so conversations survive server restarts.

```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# check_same_thread=False is required because web frameworks (Streamlit, FastAPI)
# may handle requests on different worker threads than the one that opened the connection.
conn = sqlite3.connect("chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

chatbot_persistent = builder.compile(checkpointer=checkpointer)
```

> **Production Note:** For multi-server production deployments, swap `SqliteSaver` for `PostgresSaver` (`langgraph-checkpoint-postgres`)—the graph code and `config` stay identical.

---

### 6.6 Interactive Chat Loop & Streaming

In a real chatbot, waiting for the entire LLM response before showing anything feels slow. LangGraph's `.stream()` method lets you stream updates as they happen:

- **`stream_mode="values"`**: Yields the **entire `ChatState`** after each superstep.
- **`stream_mode="updates"`**: Yields **only the node's return dict** (e.g., `{"chat_node": {"messages": [AIMessage(...)]}}`).
- **`stream_mode="messages"`**: Yields **individual LLM tokens** `(message_chunk, metadata)` as the model generates them—ideal for ChatGPT-style typing effects in a UI.

```python
config = {"configurable": {"thread_id": "cli-session-1"}}

while True:
    user_input = input("You: ")
    if user_input.strip().lower() in {"exit", "quit"}:
        break

    print("AI: ", end="", flush=True)
    for chunk, metadata in chatbot_with_memory.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
        stream_mode="messages",
    ):
        if chunk.content:
            print(chunk.content, end="", flush=True)
    print()  # Newline after full response
```

---

### 6.7 Summary & Key Takeaways (Chapter 6)

1. **LLMs are stateless; LangGraph makes them stateful:** By storing `messages` in `ChatState` and passing the full history to `llm.invoke(state["messages"])`, the model sees prior turns.
2. **`add_messages` is more than list concatenation:** It coerces dict/tuple inputs into `BaseMessage` objects, deduplicates/updates messages by `id`, and supports `RemoveMessage`.
3. **Checkpointers (`MemorySaver`, `SqliteSaver`) decouple memory from execution:** They snapshot state at every superstep, keyed by `thread_id`, so conversations persist across `invoke()` calls and server restarts.
4. **Streaming (`stream_mode="messages"`)** enables real-time token-by-token output without changing your graph definition.
