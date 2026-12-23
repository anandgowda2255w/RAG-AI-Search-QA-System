import io

import pytest
from PIL import Image

from rag.ingestion.loader import add_file
from rag.ingestion.splitter import CHUNK_SIZE, split
from rag.models import chat
from rag.retrieval.hybrid import hybrid


def test_split_keeps_all_text_and_respects_size():
    sentences = [f"Sentence number {i} is here." for i in range(200)]
    chunks = split(" ".join(sentences))
    assert all(s in " ".join(chunks) for s in sentences)
    assert max(map(len, chunks)) <= CHUNK_SIZE * 1.2
    assert split("") == []


def test_search_finds_english_and_japanese(store):
    add_file(store, "leave.md", b"Staff get 14 days of annual leave.")
    add_file(store, "hotel.md", "宿泊費の上限は12,000円です。".encode())
    assert hybrid(store, ["annual leave days"])[0].document == "leave.md"
    assert hybrid(store, ["宿泊費はいくらですか"])[0].document == "hotel.md"


def test_adding_again_replaces_and_delete_removes(store):
    add_file(store, "a.txt", b"old text")
    with pytest.raises(ValueError):
        add_file(store, "a.txt", b"new text")
    assert [c.text for c in store.chunks()] == ["old text"]
    add_file(store, "a.txt", b"new text", replace=True)
    assert [c.text for c in store.chunks()] == ["new text"]
    store.delete("a.txt")
    assert store.documents() == []


def test_images_become_searchable(store, monkeypatch):
    monkeypatch.setattr(chat, "ask_json", lambda *a: ({"description": "Bar chart: Osaka plant made 420 robots"}, "x"))
    buffer = io.BytesIO()
    Image.new("RGB", (300, 300), "white").save(buffer, "PNG")
    add_file(store, "chart.png", buffer.getvalue())
    hit = hybrid(store, ["How many robots did Osaka make?"])[0]
    assert hit.document == "chart.png" and store.image(hit.id)
