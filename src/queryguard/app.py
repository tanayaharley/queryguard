"""Minimal Streamlit interface: question in, answer + SQL + table + trace out."""

import asyncio

import streamlit as st

from queryguard.agent import Answer, open_agent
from queryguard.config import DB_PATH, MODEL
from queryguard.database import build_database

EXAMPLES = [
    "Which customer segments have the highest churn rate? Return segment and churn rate.",
    "What was the revenue in each quarter of 2025?",
    "Which 5 customers have paid us the most revenue in total?",
    "Delete all canceled subscriptions.",
]


async def ask(question: str) -> Answer:
    async with open_agent() as agent:
        return await agent.ask(question)


def show(answer: Answer) -> None:
    if answer.status == "answered" and not answer.confident:
        st.warning(
            f"Not confident: {answer.attempts} attempts gave different results. "
            f"Check the SQL before using this. {answer.explanation}"
        )
    elif answer.status == "answered":
        st.success(answer.explanation)
    elif answer.status == "declined":
        st.warning(f"Declined: {answer.explanation}")
    else:
        st.error(answer.explanation)

    if answer.sql and answer.result:
        columns = answer.result.columns
        # Column names can repeat in SQL but not in a table widget.
        names = [c if columns.count(c) == 1 else f"{c} ({i + 1})" for i, c in enumerate(columns)]
        st.dataframe(
            [dict(zip(names, row, strict=True)) for row in answer.result.rows], hide_index=True
        )
        if answer.result.truncated:
            st.caption(f"Showing the first {len(answer.result.rows)} rows only.")
        st.caption("The written summary is model text. The table and SQL are the evidence.")
        st.subheader("SQL")
        st.code(answer.sql, language="sql", wrap_lines=True)

    with st.expander(f"Execution trace: {answer.model_calls} model calls, {answer.seconds}s"):
        for step in answer.trace:
            st.markdown(f"{'✅' if step.ok else '⛔'} **{step.node}**")
            st.code(step.detail, language=None, wrap_lines=True)


st.set_page_config(page_title="QueryGuard", page_icon="🛡️")
st.title("QueryGuard")
st.caption(f"Ask a business question about a synthetic SaaS customer database. Model: {MODEL}")

if not DB_PATH.exists():
    build_database(DB_PATH)

example = st.selectbox("Example questions", EXAMPLES, index=None, placeholder="Pick an example")
with st.form("ask"):
    question = st.text_input("Question", value=example or "", max_chars=500)
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    try:
        with st.spinner("Working on it..."):
            st.session_state["answer"] = asyncio.run(ask(question.strip()))
    except Exception as exc:  # shown to the user instead of a stack trace
        st.session_state.pop("answer", None)
        st.error("Could not get an answer. Is Ollama running, with the model installed?")
        st.caption(f"{type(exc).__name__}: {exc}")

if "answer" in st.session_state:
    show(st.session_state["answer"])
