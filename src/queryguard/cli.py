"""Command line: build-db, ask."""

import argparse
import asyncio

from queryguard.agent import open_agent
from queryguard.config import DB_PATH
from queryguard.database import build_database


async def _ask(question: str) -> None:
    async with open_agent() as agent:
        answer = await agent.ask(question)
    if not answer.confident:
        print("NOT CONFIDENT: the attempts gave different results. Check the SQL.")
    print(f"[{answer.status}] {answer.explanation}\n")
    if answer.sql and answer.result:
        print(answer.sql, "\n")
        print(" | ".join(answer.result.columns))
        for row in answer.result.rows[:20]:
            print(" | ".join(str(v) for v in row))
    print(f"\nTrace ({answer.model_calls} model calls, {answer.seconds}s):")
    for step in answer.trace:
        print(f"  {'ok ' if step.ok else 'NO '} {step.node}: {step.detail}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="queryguard")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build-db", help="create the synthetic database")
    commands.add_parser("ask", help="ask one question").add_argument("question")
    args = parser.parse_args()
    if args.command == "build-db":
        print(build_database(DB_PATH))
    else:
        asyncio.run(_ask(args.question))


if __name__ == "__main__":
    main()
