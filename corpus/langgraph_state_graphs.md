# LangGraph StateGraph Fundamentals

## What LangGraph adds over a plain LLM call chain

A simple LLM application can be a linear sequence: format a prompt, call the
model, parse the output. That breaks down once an application needs to loop
(retry a step until some condition holds), branch (take different paths
depending on intermediate results), or maintain state across several LLM
calls that each see and modify a shared context. LangGraph models these
applications as a graph: a set of nodes (units of work) connected by edges
(control flow), operating over a shared state object.

## Defining state

State is typically a `TypedDict` (or a Pydantic model) describing every
field that flows through the graph:

```python
from typing import TypedDict

class State(TypedDict):
    question: str
    answer: str
    attempts: int
```

Every node receives the current state and returns a dict of the fields it
wants to update. LangGraph merges the returned dict into the state before
passing it to the next node — a node doesn't need to return the entire
state, only what it changed.

## Nodes

A node is just a function (or callable) with the signature
`(state: State) -> dict`:

```python
def analyze(state: State) -> dict:
    return {"attempts": state["attempts"] + 1}
```

Nodes are registered on the graph with a name:

```python
from langgraph.graph import StateGraph

graph = StateGraph(State)
graph.add_node("analyze", analyze)
```

## Edges

A normal edge connects two nodes unconditionally — after node A finishes,
always run node B:

```python
graph.add_edge("analyze", "generate")
```

A conditional edge routes based on a function that inspects the current
state and returns the name of the next node (or a key mapped to a node
name):

```python
def should_retry(state: State) -> str:
    if state["attempts"] < 3 and not state.get("answer"):
        return "retry"
    return "done"

graph.add_conditional_edges(
    "generate",
    should_retry,
    {"retry": "analyze", "done": "finalize"},
)
```

This is the mechanism behind self-corrective and agentic loops: a node
produces a result, a routing function decides whether that result is good
enough, and if not, control loops back to an earlier node with updated
state (e.g. an incremented attempt counter) rather than proceeding.

## Entry point and compilation

Every graph needs an entry point (`set_entry_point`) and must be compiled
before it can run:

```python
graph.set_entry_point("analyze")
app = graph.compile()
result = app.invoke({"question": "...", "answer": "", "attempts": 0})
```

`invoke` runs the graph to completion (until a node routes to `END`) and
returns the final state. LangGraph also supports `.stream()` for observing
intermediate states as each node completes, which is useful for showing
progress in a UI or for debugging which path a run took through the graph.

## Avoiding infinite loops

Because conditional edges can route back to earlier nodes, a graph can loop
indefinitely if the routing condition never resolves to a terminal path.
The standard guard is a counter in state (like `attempts` above) checked
against a fixed maximum inside the routing function, so a retry-style loop
always has a bounded number of iterations before falling through to a
fallback path.
