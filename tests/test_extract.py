"""Questions in parts, document versions, and the fallback between word rules and local models."""
import os
from datetime import date

import numpy as np
import pytest

from rag import service
from rag.ingestion.chunk import Chunk
from rag.models import local
from rag.retrieval import evidence, extract
from rag.retrieval.subject import other_kind
from rag.retrieval.versions import effective_date, versions


def library(**documents):
    return [Chunk(text, id=i, document=name + ".md") for i, (name, text) in enumerate(documents.items(), 1)]


OLD = "# Expenses\nEffective 1 April 2023.\nThe expense deadline: submit within 30 days."
NEW = "# Expenses\nEffective 1 April 2025.\nThe expense deadline: submit within 14 days."


@pytest.mark.parametrize("text, expected", [
    ("Effective 1 April 2025. Version 2.", date(2025, 4, 1)), ("effective from April 1, 2025", date(2025, 4, 1)),
    ("施行日 2025年10月1日", date(2025, 10, 1)), ("施行日：令和7年4月1日", date(2025, 4, 1)),
    ("改定日 令和元年5月1日", date(2019, 5, 1)), ("Effective date: 2025-04-01", date(2025, 4, 1)),
    ("Effective 31 February 2025", None), ("Founded on 1 April 1990", None)])
def test_dates_of_effect(text, expected):
    assert effective_date(text) == expected


def test_the_version_in_force_answers_and_the_old_one_is_named():
    found = extract.extract("What is the expense deadline?", library(a=OLD, b=NEW), today=date(2026, 1, 1))
    assert ["14 days" in c["quote"] for c in found.claims] == [True]
    assert found.claims[0]["effective"] == "2025-04-01"
    assert found.superseded == [dict(document="a.md", effective="2023-04-01")]


def test_a_version_that_is_not_in_force_yet_is_not_used():
    found = extract.extract("What is the expense deadline?", library(a=OLD, b=NEW), today=date(2024, 6, 1))
    assert "30 days" in found.claims[0]["quote"]


def test_naming_a_year_asks_for_that_version():
    found = extract.extract("What was the expense deadline in 2023?", library(a=OLD, b=NEW), today=date(2026, 1, 1))
    assert "30 days" in found.claims[0]["quote"]


def test_documents_with_different_titles_are_not_versions():
    other = NEW.replace("# Expenses", "# Travel")
    assert versions(library(a=OLD, b=other)) == {}
    assert set(versions(library(a=OLD, b=NEW.replace("# Expenses", "# Expenses (new) v2")))) == {"a.md", "b.md"}


@pytest.mark.parametrize("question, expected", [
    ("What is the deadline for travel claims?", 1), ("How long is the course and who approves it?", 2),
    ("Can I bring food and drinks?", 1), ("予約の期限はいつですか、また飲食はできますか？", 2),
    ("出張の精算期限と海外の日当を教えてください", 2), ("安全と健康の規程はどこですか？", 1)])
def test_double_questions_are_split(question, expected):
    assert len(extract.parts(question)) == expected


def test_the_missing_half_is_named():
    state = service.excerpt(
        library(p="Parental leave requests must be submitted within 10 days."),
        "What is the deadline for parental leave and what is the phone number of the nursery?")
    assert "10 days" in state["answer"] and "couldn't find" in state["answer"]
    assert state["unsupported"] == ["what is the phone number of the nursery?"]


@pytest.mark.parametrize("question, sentence, around, other", [
    ("How long is parental leave?", "Annual leave is 14 days.", "", ("parental leave", "annual leave")),
    ("How long is parental leave?", "Annual leave is 14 days.", "Parental leave", None),
    ("How long is parental leave?", "Give notice before the leave begins.", "", None),
    ("How long is annual leave?", "Annual leave is 14 days.", "", None),
    ("介護休業は何日ですか？", "育児休業は子が1歳になるまで取得できる。", "", ("介護休業", "育児休業")),
    ("育児休業は何日ですか？", "育児休業は子が1歳になるまで取得できる。", "", None)])
def test_another_kind_of_the_same_thing(question, sentence, around, other):
    assert other_kind(question, sentence, around) == other


@pytest.fixture
def fake_models(monkeypatch):
    """Meaning by hand: the first text below is what the question means."""
    scores = {}

    def encode(texts, query=False, rank=False):
        if rank:
            return np.array([scores.get(passage.split(": ")[-1], -6.0) for _, passage in texts], dtype=np.float32)
        rows = []
        for t in texts:
            score = 1.0 if query else (0.95 if scores.get(t.split(": ")[-1], -6) > 0 else 0.7)
            rows.append([score, (1 - score * score) ** 0.5])
        return np.array(rows, dtype=np.float32)

    monkeypatch.setenv("EVIDENCE_MODE", "auto")
    monkeypatch.setattr(local, "encode", encode)
    monkeypatch.setattr(evidence, "available", lambda: True)
    monkeypatch.setattr(evidence, "vectors", evidence.Vectors())
    return scores


HOLIDAY = "Staff receive twenty days away from work annually."


def test_models_answer_what_the_rules_leave_open(fake_models):
    docs = library(a=HOLIDAY, b="Lunch is served at noon.")
    question = "What is my vacation entitlement?"
    assert not service.excerpt(docs, question)["claims"]
    fake_models[HOLIDAY] = 6.0
    state = service.excerpt(docs, question)
    assert state["answer"] == HOLIDAY and state["claims"][0]["relevance"] > 0.8
    assert "local models" in state["provider"]


def test_contact_details_have_to_be_in_the_sentence(fake_models):
    fake_models["The IT desk handles laptops."] = 6.0
    docs = library(a="The IT desk handles laptops.", b="Lunch is served at noon.")
    assert not service.excerpt(docs, "What is the telephone number for broken computers?")["claims"]


def test_broken_models_fall_back_to_the_rules(fake_models, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("corrupt file")

    monkeypatch.setattr(local, "encode", broken)
    docs = library(p="Parental leave requests must be submitted within 10 days.")
    assert "10 days" in service.excerpt(docs, "What is the deadline for parental leave?")["answer"]
    assert not service.excerpt(docs, "Who feeds the office cat?")["claims"]


def test_large_libraries_use_the_vectors_saved_at_upload(fake_models, monkeypatch):
    monkeypatch.setattr(evidence, "SMALL_LIBRARY", 2)
    fake_models[HOLIDAY] = 6.0
    docs = library(a="Lunch is served at noon.", b="Doors open at eight.", c="Badges are blue.", d=HOLIDAY)
    question = "What is my vacation entitlement?"
    assert not service.excerpt(docs, question)["claims"]
    asked = []
    found = service.excerpt(docs, question, nearest=lambda query, k: asked.append(k) or [4])
    assert found["answer"] == HOLIDAY and asked


def test_a_vague_reference_is_refused_even_with_models(fake_models):
    fake_models["Remote work is handled by HR."] = 6.0
    docs = library(a="Remote work is handled by HR.")
    for question in ("What about that for remote work?", "在宅勤務のそれは？"):
        assert not service.excerpt(docs, question)["claims"]


def test_repeated_boilerplate_does_not_crowd_out_the_answer(fake_models):
    boilerplate = "Records are kept for years in the archive room."
    docs = library(**{f"d{i}": f"# Notes\n{boilerplate}" for i in range(20)}, answer=HOLIDAY)
    fake_models[HOLIDAY] = 6.0
    fake_models[boilerplate] = 0.5
    assert service.excerpt(docs, "What is my vacation entitlement?")["answer"] == HOLIDAY


@pytest.mark.skipif(os.getenv("RAG_TEST_MODELS") != "1", reason="needs the downloaded models")
def test_real_models_know_synonyms_from_other_kinds():
    docs = library(a="# Equipment\nReport a lost laptop to the IT desk within 24 hours.", b="Annual leave is 14 days.",
                   c="Travel expense claims must be submitted within 30 days.")
    assert "24 hours" in service.excerpt(docs, "How soon do I report a missing laptop?")["answer"]
    assert not service.excerpt(docs, "How long is parental leave?")["claims"]
