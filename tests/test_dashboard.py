"""Browser tests. Needs: pip install -r requirements-dev.txt && playwright install chromium"""
import functools
import http.server
import json
import threading
from pathlib import Path

import pandas as pd
import pytest

sync_api = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def page():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1280, "height": 720})
        pg.errors = []
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{server.server_port}/index.html")
        pg.click("#t2")
        pg.fill("#u", "tester")
        pg.fill("#p", "Test@1234")
        pg.fill("#p2", "Test@1234")
        pg.click("#bt")
        pg.wait_for_selector("#au", state="hidden")
        yield pg
        browser.close()
    server.shutdown()


def test_every_page_renders(page):
    for key in ["ov", "ch", "sg", "cl", "pu", "md", "wi", "cu", "dt"]:
        page.click(f"#nav button[data-p={key}]")
        page.wait_for_timeout(300)
        assert page.locator("#pg .card").count() > 0, key
    assert page.errors == []


def test_dashboard_matches_pipeline_output(page):
    out = pd.read_csv(ROOT / "outputs" / "customer_predictions.csv")
    assert page.evaluate("D.length") == len(out)
    assert page.evaluate("D.filter(r=>r.rk=='High').length") == int((out.churn_risk == "High").sum())
    assert page.evaluate("M") == json.loads((ROOT / "outputs" / "metrics.json").read_text())


def test_upload_and_bad_input(page, tmp_path):
    page.click("#nav button[data-p=dt]")
    box = "input[type=file]"
    page.set_input_files(box, str(ROOT / "outputs" / "customer_predictions.csv"))
    page.wait_for_function("document.querySelector('#ts').textContent.includes('loaded')")

    evil = tmp_path / "evil.csv"
    evil.write_text('customer_id,segment,churn_probability\n1,<img src=x onerror="window.pwned=1">,85%\n')
    page.set_input_files(box, str(evil))
    page.wait_for_function("D.length === 1")
    page.wait_for_timeout(500)
    assert page.evaluate("window.pwned") is None
    assert page.evaluate("D[0].cp") == 0.85
    assert page.errors == []
