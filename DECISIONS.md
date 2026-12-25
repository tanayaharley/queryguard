# Decisions

| # | Choice | Why | Rejected |
|---|---|---|---|
| 1 | The database engine enforces safety (read-only file, SQLite authorizer); the parser only gives early, readable errors | A parser and the engine can disagree about what a query means. The engine sees every table, column and function actually used | Keyword blocklists, parser-only checks, asking the model to behave |
| 2 | The model has no route to the database that skips `validate`, and the MCP server validates again | Any MCP client can call the server, so it cannot trust its caller | Checking only inside the agent |
| 3 | Returned SQL and rows come from the execution result; the model writes only the summary | Model text can misquote numbers. The table is the evidence | Letting the model produce the final answer object |
| 4 | Separate correctness check (`lint.py`) for mismatched join keys and windows over ungrouped columns | On the dev set the 7B model made both mistakes. SQLite runs them and returns wrong numbers | Trusting any query that executes |
| 5 | Separate dev and test questions; prompts tuned on dev only | Tuning on the questions you report inflates the score | One question set |
| 6 | Compare against a one-prompt baseline with the whole schema | Shows whether the agent earns its complexity | Reporting the agent alone |
| 7 | `qwen2.5:7b-instruct` as default | On dev: 13/13 at about a third of the time of the 14B model, which got 11/13 | 14B default |
| 8 | Official `mcp` client directly | Converting tool schemas takes ten lines | `langchain-mcp-adapters` |
| 9 | `PYTHONPATH=src` instead of an editable install | macOS marked files in `.venv` as hidden and Python 3.13 skips hidden `.pth` files, which broke imports mid-session | `pip install -e .` |
| 10 | Fixed "today" (2026-06-30) and seed | Reference answers stay valid | Real current date |
| 11 | Write the version 2 test questions before changing the agent | The first test set had been read, so it could only serve for development | Reusing it and reporting 24/30 |
| 12 | Checks in code over advice in the prompt | One round of extra prompt hints broke churn rates everywhere (100%) and was removed. Code checks caught mistakes and blocked no correct saved answer | A longer prompt |
| 13 | Refusing for missing data takes two scope checks, continuing takes one | A single check refused 4 of 39 answerable development questions | One strict check |
| 14 | Up to three independent attempts, stop when two agree | Disagreement is a cheap warning. **Measured gain is small** (17 confident errors against 18) for roughly double the median time; set `MAX_ATTEMPTS = 1` in `config.py` for speed | Showing every answer as equally certain |
| 15 | Cap each generation at 2,000 tokens | One question sent the model into an endless loop of over 52,000 tokens. Added to all systems, then all were rerun | No cap |
| 16 | Put the full data dictionary in the prompt | Five tables fit easily and it saves a model call. A large schema would need lookup again | `describe_tables` as a model tool |
