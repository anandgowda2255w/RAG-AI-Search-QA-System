"""Measure the agent on the sample documents: python -m evals.run

"expect": null marks questions the documents can't answer, where the agent should say so.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

from rag import agent
from rag.ingestion.loader import add_file
from rag.storage.sqlite_store import SQLiteStore

ROOT = Path(__file__).parent


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        store = SQLiteStore(f"{folder}/eval.db")
        for path in sorted((ROOT.parent / "samples").glob("*.md")):
            for warning in add_file(store, path.name, path.read_bytes())[1]:
                print("!", warning)

        passed = 0
        for item in questions:
            started, state = time.time(), {}
            for _, state in agent.run(store, item["question"]):
                pass
            answered = bool(state.get("claims"))
            ok = any(e in state["answer"] for e in item["expect"]) if item["expect"] else not answered
            passed += ok
            print(f"{'PASS' if ok else 'FAIL'}  {time.time() - started:5.1f}s  {item['question']}\n      {state['answer']}")
    print(f"\n{passed} of {len(questions)} passed")


if __name__ == "__main__":
    main()
