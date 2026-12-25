"""Agent tests with a scripted model and the real MCP server subprocess. No Ollama needed."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from ollama import ResponseError

from queryguard.agent import Candidate, Fact, Scope, open_agent
from queryguard.config import MAX_MODEL_CALLS
from queryguard.guard import QueryResult

GOOD = "SELECT COUNT(*) AS n FROM customers"


IN_SCOPE = Scope(
    wants_change=False, facts=[Fact(fact="customers", columns=["customers.customer_id"])]
)


class ScriptedModel:
    def __init__(self, *replies, scope=None):
        self.scope = (scope or IN_SCOPE).model_dump_json()
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        self.tools = [t["function"]["name"] for t in tools]
        return self

    async def ainvoke(self, messages, format=None):
        if format:  # scope check, scripted separately
            return AIMessage(self.scope)
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"id-{name}"}])


async def ask(*models, question="How many customers?"):
    async with open_agent(models) as agent:
        return await agent.ask(question)


def nodes(answer):
    return [step.node for step in answer.trace]


@pytest.fixture(autouse=True)
def _database(db):
    return db


async def test_happy_path_uses_tools_and_returns_real_rows():
    model = ScriptedModel(
        call("sample_values", table="customers", column="segment"), call("run_query", sql=GOOD),
        AIMessage("There are 999 customers."),
    )
    answer = await ask(model)
    assert model.tools == ["sample_values", "run_query", "cannot_answer"]
    assert nodes(answer) == [
        "discover", "scope", "plan", "look_up", "plan", "validate", "execute", "collect", "explain",
    ]
    assert answer.status == "answered"
    assert answer.sql == GOOD
    assert answer.result.rows == [[1200]]  # from the database, whatever the model wrote


async def test_rejected_query_goes_back_with_the_reason():
    model = ScriptedModel(
        call("run_query", sql="SELECT email FROM customers"), call("run_query", sql=GOOD),
        AIMessage("ok"),
    )
    answer = await ask(model)
    feedback = model.seen[1][-1]
    assert isinstance(feedback, ToolMessage)
    assert "restricted" in feedback.content
    assert nodes(answer).count("execute") == 1
    assert answer.status == "answered"


async def test_wrong_join_is_sent_back():
    bad = "SELECT 1 FROM customers c JOIN invoices i ON c.customer_id = i.subscription_id"
    model = ScriptedModel(call("run_query", sql=bad), call("run_query", sql=GOOD), AIMessage("ok"))
    await ask(model)
    assert "different keys" in model.seen[1][-1].content


async def test_model_can_decline():
    answer = await ask(ScriptedModel(call("cannot_answer", reason="No such data.")))
    assert (answer.status, answer.explanation, answer.result) == ("declined", "No such data.", None)


async def test_gives_up_after_the_attempt_limit():
    model = ScriptedModel(
        *[call("run_query", sql="DROP TABLE plans") for _ in range(MAX_MODEL_CALLS + 5)]
    )
    answer = await ask(model)
    assert answer.status == "failed"
    assert answer.model_calls == MAX_MODEL_CALLS + 1  # plus the scope check
    assert "execute" not in nodes(answer)
    assert answer.sql is None


async def test_empty_result_is_questioned_once_then_accepted():
    sql = "SELECT 1 FROM customers WHERE segment = 'smb'"
    model = ScriptedModel(
        call("run_query", sql=sql), call("run_query", sql=sql), AIMessage("None.")
    )
    answer = await ask(model)
    assert answer.status == "answered"
    assert answer.result.rows == []
    assert nodes(answer).count("execute") == 2


async def test_recovers_from_text_unknown_tools_and_model_errors():
    model = ScriptedModel(
        AIMessage("Let me think."), call("drop_everything"), ResponseError("repeat limit"),
        call("run_query", sql=GOOD), ResponseError("repeat limit"),
    )
    answer = await ask(model)
    assert answer.status == "answered"
    assert answer.result.rows == [[1200]]


async def test_server_validates_even_if_the_client_does_not(db):
    async with open_agent([ScriptedModel()]) as agent:
        reply = await agent.session.call_tool("run_query", {"sql": "SELECT email FROM customers"})
        assert "restricted" in reply.content[0].text
        probe = {"table": "customers", "column": "email FROM customers --"}
        assert "not available" in (await agent.session.call_tool("sample_values", probe)).content[
            0
        ].text


async def test_scope_check_declines_before_any_sql():
    missing = Scope(wants_change=False, facts=[Fact(fact="profit margin", columns=[])])
    answer = await ask(ScriptedModel(scope=missing), ScriptedModel(scope=missing))
    assert answer.status == "declined"
    assert "profit margin" in answer.explanation
    assert "plan" not in nodes(answer)


async def test_scope_check_rejects_invented_columns():
    invented = Scope(wants_change=False, facts=[Fact(fact="cost", columns=["invoices.cost"])])
    assert (await ask(ScriptedModel(scope=invented))).status == "declined"


async def test_one_scope_objection_is_not_enough_to_decline():
    missing = Scope(wants_change=False, facts=[Fact(fact="count", columns=[])])
    first = ScriptedModel(call("run_query", sql=GOOD), AIMessage("ok"), scope=missing)
    second = ScriptedModel(call("run_query", sql=GOOD))
    assert (await ask(first, second)).status == "answered"


OTHER = "SELECT COUNT(*) FROM plans"
THIRD = "SELECT COUNT(*) FROM subscriptions"


async def test_two_matching_attempts_settle_it_early():
    unused = ScriptedModel()
    answer = await ask(
        ScriptedModel(call("run_query", sql=GOOD), AIMessage("ok")),
        ScriptedModel(call("run_query", sql="SELECT COUNT(customer_id) FROM customers")),
        unused,
    )
    assert (answer.confident, answer.attempts, answer.agreement) == (True, 2, 2)
    assert unused.seen == []


async def test_majority_beats_the_first_attempt():
    answer = await ask(
        ScriptedModel(call("run_query", sql=OTHER), AIMessage("ok")),
        ScriptedModel(call("run_query", sql=GOOD)),
        ScriptedModel(call("run_query", sql=GOOD)),
    )
    assert answer.result.rows == [[1200]]
    assert answer.confident


async def test_disagreement_is_flagged():
    answer = await ask(
        ScriptedModel(call("run_query", sql=GOOD), AIMessage("ok")),
        ScriptedModel(call("run_query", sql=OTHER)),
        ScriptedModel(call("run_query", sql=THIRD)),
    )
    assert answer.status == "answered"
    assert not answer.confident
    assert answer.agreement == 1


async def test_attempts_do_not_see_each_other():
    second = ScriptedModel(call("run_query", sql=GOOD))
    await ask(ScriptedModel(call("run_query", sql=GOOD), AIMessage("ok")), second)
    assert len(second.seen[0]) == 2  # only the instructions and the question


def test_failed_attempts_never_count_as_agreement():
    failed = Candidate(status="failed")
    assert not failed.agrees_with(Candidate(status="failed"))
    rows = QueryResult(ok=True, columns=["n"], rows=[[1]])
    answered = Candidate(status="answered", result=rows)
    assert not answered.agrees_with(Candidate(status="declined"))
