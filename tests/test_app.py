"""The server around the page: opening a shop, asking, and who may talk to it. The model is a stand-in."""
import pytest
from fastapi.testclient import TestClient

import app as server


class Fake:
    def ask(self, prompts, tries=1, **k):
        return [["SELECT SUM(qty) FROM till"] * tries]


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", tmp_path)
    monkeypatch.setattr(server, "loaded", [Fake()])
    monkeypatch.setattr(server, "model", {"state": "ready", "card": True})
    server.now.clear()
    yield TestClient(server.app, base_url="http://127.0.0.1:8021")
    server.now.clear()


def test_own_file_from_start_to_answer(web):
    s = web.post("/api/files", files=[("files", ("till.csv", b"day,item,qty\n2024-01-01,tea,3\n2024-01-02,cake,4\n"))]).json()
    assert s["shop"]["tables"][0]["rows"] == 2 and s["shop"]["today"] == "2024-01-02"
    a = web.post("/api/ask", json={"question": "How many in all?"}).json()
    assert a["rows"] == [[7]] and a["behind"]["count"] == 2
    assert web.get("/api/state").json()["shop"]["answers"][0]["question"] == "How many in all?"
    assert web.delete("/api/shop").json()["shop"] is None


def test_example_opens(web):
    assert web.post("/api/example").json()["shop"]["tables"][0]["rows"] == 149116


@pytest.mark.parametrize("name, data", [("photo.png", b"x"), ("empty.csv", b""), ("one.csv", b"a,b\n")])
def test_bad_files_get_a_plain_message(web, name, data):
    r = web.post("/api/files", files=[("files", (name, data))])
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_other_websites_are_kept_out(web):
    assert web.get("/api/state", headers={"origin": "https://evil.example"}).status_code == 403
    assert web.get("/api/state", headers={"host": "evil.example"}).status_code == 400


def test_questions_need_a_shop(web):
    assert web.post("/api/ask", json={"question": "hi"}).status_code == 422
