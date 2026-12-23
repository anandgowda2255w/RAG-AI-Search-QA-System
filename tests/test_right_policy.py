"""Answers come from the policy that was asked about, and uploads never replace each other by accident."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from api import main
from api.limits import Rate
from rag import service
from rag.agent.prompts import NOT_FOUND
from rag.ingestion.chunk import Chunk
from rag.ingestion.loader import add_file
from rag.storage.exists import DocumentExists

TRAVEL = "Travel expense claims must be submitted within 30 days."
PARENTAL = "Parental leave requests must be submitted within 10 days."
TRAVEL_JA = "出張旅費の精算は30日以内に提出してください。"
CARE_JA = "介護休業の申請書は10日以内に提出してください。"


def library(**documents):
    return [Chunk(text, id=i, document=name + ".md") for i, (name, text) in enumerate(documents.items(), 1)]


def answer(chunks, question):
    return service.excerpt(chunks, question)


@pytest.mark.parametrize("question", [
    "What is the deadline for parental leave?", "What is the deadline for pet adoption?",
    "How many days do I have to submit a parental leave request?", "Which team handles parental leave?",
    "How long is parental leave?"])
def test_another_policys_deadline_is_not_an_answer(question):
    found = answer(library(travel=TRAVEL, annual="Annual leave is 14 days."), question)
    assert found["answer"] == NOT_FOUND["en"] and not found["claims"]


@pytest.mark.parametrize("question", ["介護休業の提出期限は？", "ペット飼育の締切は何日ですか？"])
def test_another_policys_deadline_is_not_an_answer_in_japanese(question):
    assert answer(library(travel=TRAVEL_JA), question)["answer"] == NOT_FOUND["ja"]


def test_the_right_policy_answers_once_it_is_there():
    both = library(travel=TRAVEL, parental=PARENTAL)
    assert answer(both, "What is the deadline for parental leave?")["answer"] == PARENTAL
    assert answer(both, "What is the deadline for travel expense claims?")["answer"] == TRAVEL
    ja = library(travel=TRAVEL_JA, care=CARE_JA)
    assert answer(ja, "介護休業の提出期限は？")["answer"] == CARE_JA
    assert answer(ja, "出張旅費の提出期限は？")["answer"] == TRAVEL_JA


def test_two_subjects_in_one_document_stay_apart():
    mixed = library(rules=f"Parental leave lasts 20 weeks. {TRAVEL}")
    assert not answer(mixed, "What is the deadline for parental leave?")["claims"]


@pytest.mark.parametrize("text", [
    "# Parental leave\n\nSubmit the form within 10 days.",
    "# Handbook\n\n## Travel\nSubmit within 30 days.\n\n## Parental leave\nSubmit within 10 days.",
    "Parental leave lasts 20 weeks. Requests are due within 10 days."])
def test_headings_and_the_sentence_before_name_the_subject(text):
    found = answer(library(rules=text), "What is the deadline for parental leave?")
    assert "10 days" in found["answer"] and "30" not in found["answer"]


def test_a_shared_workflow_number_still_links_two_languages():
    linked = library(
        policy="# Remote Work\nThe team handles remote work under WF-900.\nSubmit within 2 days.",
        approval="# 在宅勤務\n在宅勤務の申請窓口は人事部です。\nWF-900 を記入してください。",
        other="# Parking\nSubmit within 9 days.")
    assert "within 2 days" in answer(linked, "在宅勤務の提出期限は何日ですか？")["answer"]


@pytest.fixture
def client(monkeypatch, tmp_path):
    key = "k" * 40
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("RAG_DB", str(tmp_path / "t.db"))
    monkeypatch.setenv("RAG_WORKSPACES", json.dumps({"team": key}))
    monkeypatch.setattr(main, "rate", Rate())
    main.workspace_store.cache_clear()
    yield TestClient(main.app, headers={"Authorization": "Bearer " + key})
    main.workspace_store.cache_clear()


def upload(client, name, text, **params):
    return client.post("/documents", files={"file": (name, text.encode())}, params=params)


def names(client):
    return [d["name"] for d in client.get("/documents").json()]


def test_the_api_explains_an_answer(client):
    for name, day, limit in (("old.md", "1 April 2023", 30), ("new.md", "1 April 2025", 14)):
        text = f"# Expenses\nEffective {day}.\nThe expense deadline: submit within {limit} days."
        assert upload(client, name, text).status_code == 201
    question = "What is the expense deadline and who is the company astronaut?"
    reply = client.post("/ask", json={"question": question}).json()
    assert [(c["document"], c["effective"]) for c in reply["claims"]] == [("new.md", "2025-04-01")]
    assert reply["superseded"] == [{"document": "old.md", "effective": "2023-04-01"}]
    assert reply["unsupported"] == ["who is the company astronaut?"]


def test_long_names_are_refused_instead_of_shortened(client):
    for first in "AB":
        assert upload(client, first + "x" * 196 + ".txt", first).status_code == 400
    longest = ["A" + "x" * 195 + ".txt", "B" + "x" * 195 + ".txt"]
    for name in longest:
        assert upload(client, name, "Annual leave is 14 days.").status_code == 201
    assert names(client) == longest
    assert client.delete("/documents/" + longest[0]).status_code == 204
    assert names(client) == longest[1:]


def test_replacing_a_document_takes_an_explicit_request(client):
    ask = lambda: client.post("/ask", json={"question": "How many days is annual leave?"}).json()["answer"]
    assert upload(client, "leave.txt", "Annual leave is 14 days.").status_code == 201
    refused = upload(client, "leave.txt", "Annual leave is 99 days.")
    assert refused.status_code == 409 and "already" in refused.json()["detail"]
    assert "14" in ask()
    assert upload(client, "leave.pdf", "broken").status_code == 400
    assert upload(client, "leave.txt", "   ", replace=True).json()["passages"] == 0  # nothing readable
    assert "14" in ask()
    assert upload(client, "leave.txt", "Annual leave is 20 days.", replace=True).status_code == 201
    assert "20" in ask() and names(client) == ["leave.txt"]


def test_two_uploads_of_one_name_at_once_keep_the_first(store):
    def add(text):
        try:
            return add_file(store, "same.txt", text.encode())[0]
        except DocumentExists:
            return 0

    with ThreadPoolExecutor(6) as pool:
        saved = list(pool.map(add, [f"Rule number {n} applies." for n in range(6)]))
    assert sorted(saved) == [0, 0, 0, 0, 0, 1] and len(store.chunks()) == 1


@pytest.mark.parametrize("question, expected", [
    ("大阪市での宿泊費の上限はいくらですか？", "15,000円"),
    ("海外出張の日当はいくらですか？", None),
    ("What is the yearly training budget?", "80,000 yen"),
    ("How long is paternity leave?", None)])
def test_the_sample_documents(question, expected):
    from rag.demo import Demo

    found = answer(Demo().chunks(), question)
    assert expected in found["answer"] if expected else not found["claims"]
