"""Smoke test the read-only demo with no provider keys."""

from playwright.sync_api import sync_playwright
import os

with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path=os.getenv("CHROME_PATH"), args=["--no-sandbox"]
    )
    t = b.new_page(viewport={"width": 1366, "height": 900})
    t.set_default_timeout(70000)
    t.goto(os.getenv("DEMO_URL", "http://localhost:8501"))
    t.get_by_role("button", name="Ask sample").click()
    t.get_by_text("14 days", exact=False).first.wait_for()
    t.wait_for_timeout(500)
    t.screenshot(path="docs/ask.png")
    for name, title in [
        ("Evaluation", "Retrieval quality"),
        ("Evidence", "Evidence explorer"),
        ("Grade", "Review answers"),
        ("Performance", "Performance"),
    ]:
        t.get_by_text(name, exact=True).first.click()
        t.get_by_role("heading", name=title).first.wait_for()
        t.wait_for_timeout(700)
        assert not t.locator('[data-testid="stException"]').count()
        t.screenshot(path=f"docs/{name.lower()}.png")
    b.close()
