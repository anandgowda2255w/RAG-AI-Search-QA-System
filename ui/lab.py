"""Bilingual evidence and operations views. Never show private data in the demo."""

import json
from pathlib import Path
import streamlit as st
from rag import service
from rag.demo import Demo
from rag.retrieval.extract import use_models
from rag.retrieval.strategies import edges
from rag.models.providers import providers
from rag.models.client import local

reports = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    p = reports / (name + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def agreement(pairs):
    n = len(pairs)
    if not n:
        return {}
    match = sum(a == b for a, b in pairs) / n
    p = sum(a for a, b in pairs) / n
    q = sum(b for a, b in pairs) / n
    expected = p * q + (1 - p) * (1 - q)
    return {
        "graded": n,
        "agreement": round(match, 3),
        "kappa": round((match - expected) / (1 - expected), 3)
        if expected < 1
        else None,
        "false positives": sum(not a and b for a, b in pairs),
        "false negatives": sum(a and not b for a, b in pairs),
    }


def quality():
    st.title("Retrieval quality")
    st.caption("検索評価  /  Synthetic policies · locked test · extractive mode")
    data = read("quality-test")
    if not data:
        return st.info("Run python -m evals.quality test on the frozen release.")
    a, b, c = st.columns(3)
    a.metric(
        "Recall@5",
        f"{data['graph']['recall5']:.1%}",
        f"{100 * (data['graph']['recall5'] - data['original']['recall5']):.1f} pp",
    )
    b.metric("MRR@5", data["graph"]["mrr5"])
    c.metric("Refusals", f"{data['refused']} / {data['negative']}")
    st.subheader("Japanese and English")
    st.dataframe(
        [
            {
                "Method": m,
                "Japanese recall": data[m]["ja"]["recall5"],
                "English recall": data[m]["en"]["recall5"],
                "MRR@5": data[m]["mrr5"],
            }
            for m in ("original", "graph")
        ],
        hide_index=True,
    )
    st.write(
        f"{data['supported']} of {data['claims']} returned quotes matched the annotated evidence. This measures exact evidence agreement, not semantic entailment."
    )
    st.subheader("Ordinary policies without workflow numbers")
    rows = []
    for label, name in (("Before", "baseline"), ("Word rules", "rules"), ("Word rules + local models", "models")):
        if r := read(f"challenge-{name}-test"):
            rows.append(
                {
                    "Version": label,
                    "Correct answers": f"{r['answer_accuracy']:.0%}",
                    "Wrong answers": f"{r['wrong_answer_rate']:.0%}",
                    "Correct refusals": f"{r['refusal_accuracy']:.0%}",
                    "Needless refusals": f"{r['false_refusal_rate']:.0%}",
                    "Median ms": r["p50_ms"],
                }
            )
    st.dataframe(rows, hide_index=True)
    st.caption("50 held-out fictional questions, 39 of them answerable. Written before the search was changed.")
    st.subheader("Validation experiments")
    rows = []
    for name in "bm25 fixed section sentence semantic sudachi fusion rewrite dense hybrid crossencoder graph".split():
        if r := read(name):
            rows.append(
                {
                    "Method": name,
                    "Recall@5": r["recall5"],
                    "MRR@5": r["mrr5"],
                    "Japanese": r["ja"]["recall5"],
                    "English": r["en"]["recall5"],
                }
            )
    st.dataframe(rows, hide_index=True)
    st.caption(
        "Each synthetic pair shares an explicit workflow ID. The graph advantage may not transfer to unrelated documents."
    )


def grade():
    st.title("Review answers")
    st.caption(
        "人手評価  /  Grade against the fictional reference before viewing the model verdict."
    )
    rows = read("judge")
    if not rows:
        return st.info("No local judge report yet.")
    grades = st.session_state.setdefault("grades", {})
    case = st.selectbox("Case", rows, format_func=lambda x: x["id"])
    st.subheader(case["question"])
    st.info(case["answer"])
    st.write("Expected evidence")
    for e in case["evidence"] or ["No evidence. The system should refuse."]:
        st.text(e)
    for col, label in zip(st.columns(2), ["Pass", "Fail"]):
        if col.button(label, use_container_width=True):
            grades[case["id"]] = label == "Pass"
    if case["id"] in grades:
        st.write("Your grade", grades[case["id"]], " · Judge", case["judge"])
    pairs = [
        (grades[x["id"]], x["judge"])
        for x in rows
        if x["id"] in grades and x["judge"] is not None
    ]
    if pairs:
        st.json(agreement(pairs))
    st.download_button(
        "Download my grades", json.dumps(grades, indent=2), "grades.json"
    )
    st.caption("Grades stay in this browser session. Download before leaving.")


def inspect(store):
    st.title("Evidence explorer")
    st.caption("根拠の確認  /  Related sources share explicit workflow references.")
    links = edges(store.chunks())
    if links:
        code = st.selectbox("Workflow", list(links))
        st.graphviz_chart(
            "graph {"
            + "".join(f"{json.dumps(code)} -- {json.dumps(n)};" for n in links[code])
            + "}"
        )
    turns = st.session_state.get("turns", [])
    if turns:
        st.subheader("Latest retrieval")
        for i, c in enumerate(turns[-1][1].get("sources", []), 1):
            with st.expander(f"{i} · {c.document} · p. {c.page}"):
                st.text(c.text)
    else:
        st.info("Ask a question to inspect its ranked passages.")


def operations(store):
    st.title("Performance")
    st.caption(
        "実行履歴  /  Recent requests in this process and workspace. No raw prompts are logged."
    )
    with service.lock:
        rows = [t for s, t in service.traces if s is store]
    if rows:
        a, b = st.columns(2)
        a.metric("Requests", len(rows))
        b.metric("Cache hit rate", f"{sum(r['cache'] for r in rows) / len(rows):.0%}")
        st.dataframe(
            [
                {k: v for k, v in row.items() if k not in ("calls", "stages")}
                for row in reversed(rows)
            ],
            hide_index=True,
        )
        st.json(rows[-1])
    else:
        st.info("No requests recorded.")
    st.caption(
        "Local calls have zero API charge. Remote cost is unknown without rate and usage data."
    )


def navigation(store):
    st.sidebar.title("Grounded RAG")
    mode = st.sidebar.radio(
        "Workspace", ["Ask", "Evidence", "Evaluation", "Grade", "Performance", "Models"]
    )
    if mode == "Ask":
        return True
    if mode == "Evidence":
        inspect(store)
    if mode == "Evaluation":
        quality()
    if mode == "Grade":
        grade()
    if mode == "Performance":
        operations(store)
    if mode == "Models":
        st.title("Model routing")
        st.caption(
            "モデル設定  /  Configure LLM_API_KEY and LLM_MODEL in .env and restart."
        )
        st.dataframe(
            [
                {
                    "Provider": p.name,
                    "Model": p.model,
                    "Scope": "Local"
                    if local(p.url)
                    else "Approved sample questions only",
                }
                for p in providers()
            ],
            hide_index=True,
        )
        st.write(
            "Local meaning search: "
            + ("on" if use_models() else "off. Install requirements-local.txt and run python -m rag.models.local")
        )
        st.info(
            "Private uploads stay local. Extractive answers use original sentences without a generation call."
        )
    return False
