import httpx

from rag.models import chat


def test_falls_back_to_the_next_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "a")
    monkeypatch.setenv("GROQ_API_KEY", "b")
    tried = []

    def post(url, key, body, timeout):
        tried.append(url)
        if "googleapis" in url:
            raise httpx.ConnectError("down")
        return {"choices": [{"message": {"content": 'Sure: {"ok": true}'}}]}

    monkeypatch.setattr(chat, "post", post)
    assert chat.ask_json("s", "u") == ({"ok": True}, "Groq")
    assert len(tried) == 2
