PY := .venv/bin/python
export PYTHONPATH := src
MODEL ?= qwen2.5:7b-instruct

setup:      ## create .venv and install pinned dependencies
	python3 -m venv .venv && $(PY) -m pip install -q -r requirements.lock

db:         ## build the synthetic database
	$(PY) -m queryguard.cli build-db

ask:        ## make ask Q="Which segments churn the most?"
	@$(PY) -m queryguard.cli ask "$(Q)"

app:        ## open the Streamlit interface
	$(PY) -m streamlit run src/queryguard/app.py --server.address localhost --server.headless true --browser.gatherUsageStats false

test:       ## no model needed
	$(PY) -m pytest

lint:
	.venv/bin/ruff check src tests && .venv/bin/mypy

eval:       ## single prompt, then agent, on test2 (needs Ollama)
	$(PY) -m queryguard.evaluate --split test2 --system baseline --model $(MODEL)
	$(PY) -m queryguard.evaluate --split test2 --system agent --tag v2 --model $(MODEL)

reliability: ## three sampled trials per question
	$(PY) -m queryguard.evaluate --split test2 --system agent --tag v2 --model $(MODEL) --trials 3

.PHONY: setup db ask app test lint eval reliability
