"""LangGraph agent: question -> guarded SQL -> cross-checked answer.

    discover -> scope -> plan <-> look_up
                  |      |  ^
                  |      v  | rejected, failed or empty: the reason goes back to the model
                  |   validate -> execute
                  |                  |
                  |               collect -> plan (another independent attempt)
                  v                  |
                 END              decide -> explain -> END

The model picks tools through function calling, but it has no path to the database that skips
`validate`, and the MCP server validates again on its own. The returned SQL and rows come from
the execution result, never from model text.

Each question is attempted up to MAX_ATTEMPTS times from a clean slate. Two attempts that return
the same rows settle it. If no two agree, the answer is shown but marked as not confident.
"""

import json
import os
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from operator import add
from typing import Annotated, Any, Literal, TypedDict, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.graph.state import CompiledStateGraph
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from ollama import ResponseError
from pydantic import BaseModel, ValidationError

from queryguard.compare import same_result
from queryguard.config import (
    DB_PATH,
    MAX_ATTEMPTS,
    MAX_MODEL_CALLS,
    MODEL,
    PROJECT_ROOT,
    VOTE_TEMPERATURE,
)
from queryguard.database import SCHEMA
from queryguard.guard import QueryResult, Validation

PLAN_PROMPT = """You are a careful data analyst answering questions about one SQLite database.

{schema}

How to work:
1. Use sample_values if the spelling of a filter value is unclear.
2. Call run_query with ONE complete SQLite SELECT that fully answers the question.
3. If a query is rejected or fails, read the reason, fix the SQL and call run_query again.

Call cannot_answer instead when the data needed is not in these tables, when the question asks
for personal contact data, or when it asks to change, add or delete data.

SQL rules:
- Return exactly the columns the question asks for, in that order, and no extra columns.
- Months are strftime('%Y-%m', date_column). Multiply by 100.0 for percentages.
- Joining to a table with several rows per customer repeats rows: use COUNT(DISTINCT ...) or
  aggregate before joining.
- Write the simplest query that works. Most questions need one SELECT with JOIN and GROUP BY,
  including rates: ROUND(100.0 * SUM(condition) / COUNT(*), 2). Do not filter out the rows that
  belong in the denominator.
- Only for running totals, moving averages, changes between periods, or the top item within each
  group: aggregate in a CTE first, then use the window function on the CTE.
- Any question about revenue needs invoices.status = 'paid'.
- Apply only the filters the question states or the definitions require.
"""

SCOPE_PROMPT = """Decide whether a question can be answered from this database.

{schema}

Question: {question}

1. wants_change: true only if the question asks to add, edit, cancel or delete data.
2. facts: for each thing the question asks about, list the columns (table.column) it can be read or
   calculated from. Counts, rates, revenue, MRR, churn and time periods can be calculated: list the
   columns that go into them. A count uses the id column of what is counted, for example
   subscriptions.subscription_id. Quarters, months and years use the date column.
3. If something is not stored and cannot be calculated from these columns, give it an empty column
   list. Do not substitute a column that measures something else."""

EXPLAIN_PROMPT = """Answer the question in one to three plain sentences using only this result.
Quote numbers exactly as they appear. Do not guess at causes. If the result was cut off, say so.

Question: {question}
SQL: {sql}
Result ({count} rows{truncated}): {rows}"""

NUDGE = "Reply with a tool call: run_query with your SELECT, or cannot_answer with a reason."

CANNOT_ANSWER: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "cannot_answer",
        "description": "Decline when the question cannot or must not be answered from this data.",
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
}
LOOKUP_TOOLS = ("sample_values",)

Status = Literal["answered", "declined", "failed"]


class TraceStep(BaseModel):
    node: str
    detail: str
    ok: bool = True


class Fact(BaseModel):
    fact: str
    columns: list[str]


class Scope(BaseModel):
    wants_change: bool
    facts: list[Fact]


class Candidate(BaseModel):
    """What one attempt ended with."""

    status: Status
    sql: str | None = None
    result: QueryResult | None = None
    reason: str = ""

    def agrees_with(self, other: "Candidate") -> bool:
        if self.status != other.status or self.status == "failed":
            return False
        if self.result is None or other.result is None:
            return self.status == "declined"
        a, b = self.result.rows, other.result.rows
        return same_result(a, b, False, True) or same_result(b, a, False, True)


class Answer(BaseModel):
    question: str
    status: Status
    confident: bool = True
    attempts: int = 1
    agreement: int = 1
    explanation: str
    sql: str | None = None
    result: QueryResult | None = None
    trace: list[TraceStep] = []
    model_calls: int = 0
    seconds: float = 0.0


class State(TypedDict, total=False):
    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    trace: Annotated[list[TraceStep], add]
    model_calls: Annotated[int, add]
    attempt_calls: int
    candidates: Annotated[list[Candidate], add]
    agreement: int
    schema: str
    sql: str | None
    validated: bool
    empty_retry_used: bool
    result: QueryResult | None
    status: Status | None
    explanation: str


def _call(state: State) -> dict[str, Any]:
    """The tool call being handled. Only the first call of a turn is acted on."""
    message = state["messages"][-1]
    assert isinstance(message, AIMessage)
    return dict(message.tool_calls[0])


def _is_column(name: str) -> bool:
    table, _, column = name.lower().partition(".")
    return column in SCHEMA.get(table, {})


def _scope_problem(scope: Scope) -> str | None:
    if scope.wants_change:
        return "I can only read data, not change it."
    for fact in scope.facts:
        if not any(_is_column(c) for c in fact.columns):
            return f"This database does not record: {fact.fact}."
    return None


def _votes(candidate: Candidate, candidates: list[Candidate]) -> int:
    """How many attempts support this one, itself included."""
    return 1 + sum(candidate.agrees_with(c) for c in candidates if c is not candidate)


class QueryAgent:
    """Runs questions against an open MCP session."""

    def __init__(
        self,
        session: ClientSession,
        tools: list[dict[str, Any]],
        models: Sequence[BaseChatModel],
    ):
        """One model per attempt. The first also checks scope and writes the summary."""
        self.session = session
        self.planners = [m.bind_tools([*tools, CANNOT_ANSWER]) for m in models]
        self.models = models
        self.llm = models[0]
        self.graph = self._build()

    async def _tool(self, name: str, args: dict[str, Any]) -> str:
        reply = await self.session.call_tool(name, args)
        return "\n".join(c.text for c in reply.content if c.type == "text")

    async def discover(self, state: State) -> State:
        overview = await self._tool("list_tables", {})
        details = await self._tool("describe_tables", {"tables": list(SCHEMA)})
        schema = f"{overview}\n\nColumns:\n{details}"
        return {
            "schema": schema,
            "messages": self._fresh_messages(schema, state["question"]),
            "attempt_calls": 0,
            "trace": [TraceStep(node="discover", detail="Read tables, columns and definitions")],
        }

    @staticmethod
    def _fresh_messages(schema: str, question: str) -> list[AnyMessage]:
        return [SystemMessage(PLAN_PROMPT.replace("{schema}", schema)), HumanMessage(question)]

    async def scope(self, state: State) -> State:
        """Ask which columns hold each needed fact, then check that those columns exist."""
        prompt = SCOPE_PROMPT.format(schema=state["schema"], question=state["question"])
        schema = Scope.model_json_schema()
        calls = 0
        problem: str | None = None
        for model in self.models[:2]:  # refusing takes two opinions, continuing takes one
            calls += 1
            try:
                reply = await model.ainvoke([HumanMessage(prompt)], format=schema)
                problem = _scope_problem(Scope.model_validate_json(str(reply.content)))
            except (ResponseError, ValidationError):
                problem = None  # an unreadable check must not block the question
            if problem is None:
                step = TraceStep(node="scope", detail="No missing data found")
                return {"model_calls": calls, "trace": [step]}
        return {
            "status": "declined",
            "explanation": problem or "",
            "model_calls": calls,
            "trace": [TraceStep(node="scope", detail=problem or "", ok=False)],
        }

    async def plan(self, state: State) -> State:
        used = state["attempt_calls"]
        if used >= MAX_MODEL_CALLS:
            reason = "I could not produce a valid query within the attempt limit."
            return {
                "candidates": [Candidate(status="failed", reason=reason)],
                "trace": [TraceStep(node="plan", detail="Attempt limit reached", ok=False)],
            }
        try:
            reply = await self.planners[len(state.get("candidates", []))].ainvoke(
                state["messages"]
            )
        except ResponseError as exc:  # the model server gave up on this generation
            return {
                "messages": [HumanMessage(NUDGE)],
                "model_calls": 1,
                "attempt_calls": used + 1,
                "trace": [TraceStep(node="plan", detail=f"Model error: {exc.error}", ok=False)],
            }
        if not reply.tool_calls:
            return {
                "messages": [reply, HumanMessage(NUDGE)],
                "model_calls": 1,
                "attempt_calls": used + 1,
                "trace": [TraceStep(node="plan", detail="No tool call, asked again", ok=False)],
            }
        reply.tool_calls = reply.tool_calls[:1]
        call = reply.tool_calls[0]
        update: State = {
            "messages": [reply],
            "model_calls": 1,
            "attempt_calls": used + 1,
            "trace": [TraceStep(node="plan", detail=f"{call['name']}({json.dumps(call['args'])})")],
        }
        if call["name"] == "cannot_answer":
            reason = str(call["args"].get("reason") or "Not answerable from this data.")
            update["candidates"] = [Candidate(status="declined", reason=reason)]
        return update

    async def look_up(self, state: State) -> State:
        call = _call(state)
        if call["name"] in LOOKUP_TOOLS:
            text = await self._tool(call["name"], call["args"])
        else:
            text = f"There is no tool named {call['name']}."
        return {
            "messages": [ToolMessage(text, tool_call_id=call["id"])],
            "trace": [TraceStep(node="look_up", detail=call["name"])],
        }

    async def validate(self, state: State) -> State:
        call = _call(state)
        sql = str(call["args"].get("sql", ""))
        check = Validation.model_validate_json(await self._tool("validate_sql", {"sql": sql}))
        update: State = {
            "sql": sql,
            "validated": check.ok,
            "trace": [TraceStep(node="validate", detail=check.error or "Passed", ok=check.ok)],
        }
        if not check.ok:
            update["messages"] = [
                ToolMessage(f"Query rejected: {check.error}", tool_call_id=call["id"])
            ]
        return update

    async def execute(self, state: State) -> State:
        call = _call(state)
        raw = await self._tool("run_query", {"sql": state["sql"]})
        result = QueryResult.model_validate_json(raw)
        if not result.ok:
            return {
                "result": None,
                "messages": [ToolMessage(f"Query failed: {result.error}", tool_call_id=call["id"])],
                "trace": [TraceStep(node="execute", detail=result.error or "Failed", ok=False)],
            }
        step = TraceStep(node="execute", detail=f"{len(result.rows)} rows")
        if not result.rows and not state.get("empty_retry_used"):
            hint = (
                "The query ran but returned no rows. Check filter values with sample_values. "
                "If an empty result is right, run the same query again."
            )
            return {
                "result": None,
                "empty_retry_used": True,
                "messages": [ToolMessage(hint, tool_call_id=call["id"])],
                "trace": [step],
            }
        candidate = Candidate(status="answered", sql=state["sql"], result=result)
        return {"result": result, "candidates": [candidate], "trace": [step]}

    async def collect(self, state: State) -> State:
        """An attempt has ended. Settle if two agree, otherwise start again from a clean slate."""
        candidates = state["candidates"]
        winner = max(candidates, key=lambda c: _votes(c, candidates))  # ties go to the first
        votes = _votes(winner, candidates)
        if votes >= 2 or len(candidates) == len(self.planners):
            answered = [c for c in candidates if c.status == "answered"]
            if votes < 2 and winner.status != "answered" and answered:
                winner = answered[0]  # something to show beats nothing, and it will be flagged
            detail = f"{votes} of {len(candidates)} attempts agree"
            return {
                "status": winner.status,
                "explanation": winner.reason,
                "sql": winner.sql,
                "result": winner.result,
                "agreement": votes,
                "trace": [
                    TraceStep(node="collect", detail=detail, ok=votes >= 2 or len(candidates) == 1)
                ],
            }
        fresh = self._fresh_messages(state["schema"], state["question"])
        return {
            "messages": [cast(AnyMessage, RemoveMessage(id=REMOVE_ALL_MESSAGES)), *fresh],
            "attempt_calls": 0,
            "empty_retry_used": False,
            "result": None,
            "trace": [TraceStep(node="collect", detail="Starting another independent attempt")],
        }

    async def explain(self, state: State) -> State:
        result = state["result"]
        assert result is not None
        prompt = EXPLAIN_PROMPT.format(
            question=state["question"],
            sql=state["sql"],
            count=len(result.rows),
            truncated=", cut off" if result.truncated else "",
            rows=json.dumps([dict(zip(result.columns, r, strict=True)) for r in result.rows[:30]]),
        )
        step = TraceStep(node="explain", detail="Summarized the result")
        try:
            text = str((await self.llm.ainvoke([HumanMessage(prompt)])).content).strip()
        except ResponseError as exc:  # the result itself is still good
            text = "The query succeeded, but no written summary is available."
            step = TraceStep(node="explain", detail=f"Model error: {exc.error}", ok=False)
        return {
            "explanation": text,
            "model_calls": 1,
            "trace": [step],
        }

    def _build(self) -> CompiledStateGraph[State, None, State, State]:
        def after_plan(state: State) -> str:
            if state["trace"][-1].detail == "Attempt limit reached":
                return "collect"
            if not isinstance(state["messages"][-1], AIMessage):
                return "plan"  # nudged
            name = _call(state)["name"]
            return {"run_query": "validate", "cannot_answer": "collect"}.get(name, "look_up")

        def after_collect(state: State) -> str:
            if not state.get("status"):
                return "plan"
            return "explain" if state["status"] == "answered" else END

        graph = StateGraph(State)
        graph.add_node("discover", self.discover)
        graph.add_node("scope", self.scope)
        graph.add_node("plan", self.plan)
        graph.add_node("look_up", self.look_up)
        graph.add_node("validate", self.validate)
        graph.add_node("execute", self.execute)
        graph.add_node("collect", self.collect)
        graph.add_node("explain", self.explain)
        graph.add_edge(START, "discover")
        graph.add_edge("discover", "scope")
        graph.add_conditional_edges(
            "scope", lambda s: END if s.get("status") else "plan", ["plan", END]
        )
        graph.add_conditional_edges("plan", after_plan, ["plan", "look_up", "validate", "collect"])
        graph.add_edge("look_up", "plan")
        graph.add_conditional_edges(
            "validate", lambda s: "execute" if s["validated"] else "plan", ["execute", "plan"]
        )
        graph.add_conditional_edges(
            "execute", lambda s: "collect" if s.get("result") else "plan", ["collect", "plan"]
        )
        graph.add_conditional_edges("collect", after_collect, ["plan", "explain", END])
        graph.add_edge("explain", END)
        return graph.compile()

    async def ask(self, question: str) -> Answer:
        started = time.perf_counter()
        state = await self.graph.ainvoke({"question": question}, {"recursion_limit": 150})
        answered = state["status"] == "answered"
        attempts = len(state.get("candidates", []))
        agreement = state.get("agreement", 1)
        return Answer(
            question=question,
            status=state["status"],
            confident=attempts <= 1 or agreement >= 2,
            attempts=attempts,
            agreement=agreement,
            explanation=state["explanation"],
            sql=state.get("sql") if answered else None,
            result=state.get("result") if answered else None,
            trace=state["trace"],
            model_calls=state["model_calls"],
            seconds=round(time.perf_counter() - started, 2),
        )


def make_llm(model: str = MODEL, temperature: float = 0.0, seed: int = 0) -> ChatOllama:
    # Without num_predict, a model stuck in a loop generates forever.
    return ChatOllama(
        model=model, temperature=temperature, seed=seed, num_ctx=8192, num_predict=2000
    )


def default_models() -> Sequence[BaseChatModel]:
    """The first attempt is deterministic; the others sample, so agreement means something."""
    return [make_llm()] + [
        make_llm(temperature=VOTE_TEMPERATURE, seed=n) for n in range(1, MAX_ATTEMPTS)
    ]


@asynccontextmanager
async def open_agent(models: Sequence[BaseChatModel] | None = None) -> AsyncIterator[QueryAgent]:
    """Start the MCP server as a subprocess, discover its tools and yield a ready agent."""
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "queryguard.mcp_server"],
        env={
            **{k: v for k, v in os.environ.items() if k in ("PATH", "HOME")},
            "PYTHONPATH": str(PROJECT_ROOT / "src"),
            "QUERYGUARD_DB": str(DB_PATH),
        },
    )
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        # list_tables is always run by `discover` and validate_sql by `validate`.
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                },
            }
            for tool in (await session.list_tools()).tools
            if tool.name in (*LOOKUP_TOOLS, "run_query")
        ]
        yield QueryAgent(session, tools, models or default_models())
