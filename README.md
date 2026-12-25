# QueryGuard

**Ask a database questions in plain English, through an agent that cannot modify it or read restricted columns.**

QueryGuard turns a business question into SQL, checks the query, runs it read-only and returns the
answer with its SQL, its rows and a trace of every step. It runs entirely on a laptop with a local model.

- **Safety does not depend on the model.** The tests throw 42 hostile or malformed queries at it (writes,
  stacked statements, system tables, restricted columns through aliases and subqueries, file access).
  All are blocked.
- **Accuracy is measured, including where it falls short.** On 45 unseen questions the agent gets 26
  right. Version 2 cut confident wrong answers from 28 to 17, but a single prompt gives fewer (11).
  [Details below](#results).

## How it works

```
question
  → discover   read tables, columns and business definitions
  → scope      is every needed fact in the data? ── no, confirmed twice → declined
  → plan       model picks one tool ←──────────────────────┐
      ├─ look_up    sample values ─────────────────────────┤
      └─ validate   safety + correctness checks ── reason ─┤
            └→ execute   read-only, row and time limits ───┘ error or empty
                  └→ collect   repeat until two attempts agree (at most three)
                        └→ explain → answer + SQL + rows + trace, flagged if none agreed
```

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) state graph. The database sits behind
an [MCP](https://modelcontextprotocol.io) server with five tools: `list_tables`, `describe_tables`,
`sample_values`, `validate_sql` and `run_query`.

| Layer | Stops |
|---|---|
| Parser (`sqlglot`) | Anything but one SELECT on known tables, with errors the model can act on |
| SQLite authorizer, on a read-only file | Any restricted column, system table, unlisted function or write, however it is disguised |
| Limits | More than 200 rows, 5 seconds or 1 MB in one value |
| Correctness checks | Rows double-counted by a join, joins between unrelated keys, lost decimals, invalid date codes, the system clock, window functions over ungrouped columns, churn rates that drop active customers |

Tests also switch the parser off and confirm that the other layers still block 38 of those queries. The
remaining four are empty input or read nothing real.

## Results

60 unseen questions written for this project before version 2 was built: 45 answerable (10 easy, 20 medium,
15 hard) and 15 that should be declined. An answer counts only if its rows match the reference query's rows.
Every system uses `qwen2.5:7b-instruct` through Ollama on an Apple M4 with 16 GB.

| System | Correct | Confident but wrong | Flagged as unsure | Declined correctly | Median time |
|---|---|---|---|---|---|
| Single prompt | 23/45 | **11** | – | **15/15** | 1.4 s |
| Agent v1 | 25/45 | 28 | – | 6/15 | 7.3 s |
| Agent v2, one attempt | 27/45 | 18 | – | 11/15 | 7.7 s |
| **Agent v2, voting (default)** | 26/45 | 17 | 5 | 10/15 | 12.7 s |

"Confident but wrong" covers all 60 questions, including answers to questions that should have been declined.

**What this shows**

- **Version 2 makes far fewer silent mistakes than version 1.** It does not answer more questions correctly:
  26 against 25 is noise.
- **The checks did the work, not the voting.** One attempt performs about the same in roughly half the time.
  All 5 flagged answers were wrong, so a flag is worth heeding, but the model usually repeats its mistakes.
- **The single prompt is still safer.** It fails with a visible SQL error or refuses more often, where the
  agent finds a query that runs. It wrongly refused 6 answerable questions; the agent refused 2.
- **Hard questions remain unsolved:** 3 of 15 for every system.
- **Tuning flatters.** On the 40 questions used to develop version 2, the agent scores 24/30 with 5 confident
  errors. Only the unseen numbers above should be quoted.

Typical remaining errors: leaving out the paid or active filter, dating cancellations by start date, and
answering "monthly active users" with something else.

So: the safety layer is dependable; the answers need a person to read the SQL.

<details><summary>Version 1 on its original 40 questions</summary>

Single prompt 19/30, agent 20/30, agent with the 14B model 21/30. Over three sampled runs, 19 of 30 questions
were right every time. These questions were later used to develop version 2.
</details>

## Run it

Needs Python 3.11+ and [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:7b-instruct
make setup && make db
make ask Q="What is the churn rate by segment, highest first?"
make app      # http://localhost:8501
make test     # no model needed
make eval     # reruns the single prompt and version 2
```

## Limitations

- The data is synthetic and the schema has only five tables. Real schemas are larger and messier.
- The questions and reference SQL were written alongside the project, not taken from a public benchmark.
- 45 questions is a small sample: differences of a few questions mean little.
- Restricted columns are fixed in code. There are no per-user permissions or audit log.

[Design decisions](DECISIONS.md) · [Raw results](results/)
