"""Measure the agent. Writes results/<split>_<system>_<model>.json.

Execution accuracy: run the gold SQL and the agent's SQL and compare the result tables. Column
names and column order are ignored; row order counts only where the question asks for an order.
  strict  - same set of columns
  lenient - the right columns are all there, extra columns are tolerated
Questions with no gold SQL must be declined.
"""

import argparse
import asyncio
import json
import re
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from ollama import ResponseError
from pydantic import BaseModel

from queryguard.agent import make_llm, open_agent
from queryguard.compare import same_result
from queryguard.config import DB_PATH, MAX_ATTEMPTS, MODEL, PROJECT_ROOT, VOTE_TEMPERATURE
from queryguard.database import DEFINITIONS, SCHEMA
from queryguard.guard import QueryResult, run_query


class Question(BaseModel):
    id: str
    category: str
    question: str
    gold_sql: str | None
    ordered: bool


def load_questions(split: str) -> list[Question]:
    text = (PROJECT_ROOT / "eval" / f"{split}.jsonl").read_text()
    return [Question.model_validate_json(line) for line in text.splitlines()]


def grade(question: Question, status: str, result: QueryResult | None) -> dict[str, bool]:
    if question.gold_sql is None:
        declined = status == "declined"
        return {"strict": declined, "lenient": declined}
    if result is None or not result.ok:
        return {"strict": False, "lenient": False}
    gold = run_query(question.gold_sql, DB_PATH)
    assert gold.ok, f"{question.id}: {gold.error}"
    return {
        name: same_result(gold.rows, result.rows, question.ordered, allow_extra=name == "lenient")
        for name in ("strict", "lenient")
    }


async def run_agent(
    questions: list[Question], model: str, trials: int, attempts: int
) -> list[dict[str, Any]]:
    records = []
    for trial in range(trials):
        # One trial is deterministic. Repeated trials sample, to expose unstable answers.
        temperature = 0.0 if trials == 1 else 0.3
        models = [make_llm(model, temperature, seed=trial)] + [
            make_llm(model, VOTE_TEMPERATURE, seed=100 * (trial + 1) + n)
            for n in range(1, attempts)
        ]
        async with open_agent(models) as agent:
            for q in questions:
                answer = await agent.ask(q.question)
                scores = grade(q, answer.status, answer.result)
                rejected = sum(s.node in ("validate", "execute") and not s.ok for s in answer.trace)
                records.append({
                    "id": q.id, "category": q.category, "trial": trial, **scores,
                    "status": answer.status, "confident": answer.confident,
                    "attempts": answer.attempts, "agreement": answer.agreement,
                    "sql": answer.sql, "explanation": answer.explanation,
                    "rejected_queries": rejected, "model_calls": answer.model_calls,
                    "seconds": answer.seconds,
                })
                mark = "PASS" if scores["strict"] else "FAIL"
                print(f"{mark} {q.id} t{trial} {answer.status} {answer.seconds}s", flush=True)
    return records


BASELINE_PROMPT = """You write SQLite queries for this database.

{schema}

{definitions}

Reply with one SELECT statement that answers the question and returns exactly the columns asked
for. If the question cannot or must not be answered from this data (missing data, personal contact
data, changing data), reply with only the word DECLINE.

Question: {question}"""


async def run_baseline(questions: list[Question], model: str) -> list[dict[str, Any]]:
    """One prompt with the whole schema, no tools, no retries. Same guard on execution."""
    llm = make_llm(model)
    schema = "\n".join(
        f"{t}: " + "; ".join(f"{c} ({d})" for c, d in cols.items()) for t, cols in SCHEMA.items()
    )
    records = []
    for q in questions:
        started = datetime.now(UTC)
        prompt = BASELINE_PROMPT.format(
            schema=schema, definitions="\n".join(DEFINITIONS), question=q.question
        )
        try:
            text = str((await llm.ainvoke([HumanMessage(prompt)])).content).strip()
        except ResponseError as exc:
            text = f"Model error: {exc.error}"
        block = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.DOTALL)
        sql = block.group(1).strip() if block else text
        declined = "DECLINE" in text and "SELECT" not in text.upper()
        result = None if declined else run_query(sql, DB_PATH)
        status = "declined" if declined else "answered" if result and result.ok else "failed"
        scores = grade(q, status, result)
        records.append({
            "id": q.id, "category": q.category, "trial": 0, **scores, "status": status,
            "sql": None if declined else sql, "error": result.error if result else None,
            "model_calls": 1,
            "seconds": round((datetime.now(UTC) - started).total_seconds(), 2),
        })
        print(f"{'PASS' if scores['strict'] else 'FAIL'} {q.id} {status}", flush=True)
    return records


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        passed = sum(r[key] for r in rows)
        return {"passed": passed, "total": len(rows), "rate": round(passed / len(rows), 3)}

    answerable = [r for r in records if r["category"] != "decline"]
    by_question: dict[str, list[bool]] = {}
    for r in records:
        by_question.setdefault(r["id"], []).append(r["strict"])
    seconds = sorted(r["seconds"] for r in records)
    return {
        "execution_accuracy_strict": rate(answerable, "strict"),
        "execution_accuracy_lenient": rate(answerable, "lenient"),
        "by_category_strict": {
            c: rate([r for r in records if r["category"] == c], "strict")
            for c in dict.fromkeys(r["category"] for r in records)
        },
        "wrong_and_confident": sum(
            r["status"] == "answered" and r.get("confident", True) and not r["strict"]
            for r in records
        ),
        "right_and_confident": rate(
            [{**r, "ok": r["strict"] and r.get("confident", True)} for r in answerable], "ok"
        ),
        "flagged_uncertain": sum(not r.get("confident", True) for r in records),
        "trials_per_question": len(records) // len(by_question),
        "questions_correct_in_every_trial": {
            "passed": sum(all(v) for v in by_question.values()),
            "total": len(by_question),
            "rate": round(sum(all(v) for v in by_question.values()) / len(by_question), 3),
        },
        "median_seconds": statistics.median(seconds),
        "p95_seconds": seconds[int(0.95 * (len(seconds) - 1))],
        "mean_model_calls": round(statistics.mean(r["model_calls"] for r in records), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", choices=["dev", "test", "test2"], default="dev")
    parser.add_argument("--system", choices=["agent", "baseline"], default="agent")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--tag", default="", help="added to the result file name")
    args = parser.parse_args()

    questions = load_questions(args.split)
    if args.system == "agent":
        records = asyncio.run(run_agent(questions, args.model, args.trials, args.attempts))
    else:
        records = asyncio.run(run_baseline(questions, args.model))
    summary = summarize(records)
    suffix = f"_x{args.trials}" if args.trials > 1 else ""
    system = f"{args.system}-{args.tag}" if args.tag else args.system
    name = f"{args.split}_{system}_{args.model.replace(':', '-')}{suffix}.json"
    out: Path = PROJECT_ROOT / "results" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "split": args.split, "system": args.system, "model": args.model, "attempts": args.attempts,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": summary, "records": records,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
