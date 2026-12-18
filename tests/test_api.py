import json

import pytest
from fastapi.testclient import TestClient

from app import auth, config
from app.main import app
from app.rag import graph


@pytest.fixture
def client(kb, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "test-model")
    monkeypatch.setattr(graph, "complete", lambda *a, **k: "Thirty days [1].")
    monkeypatch.setattr(graph, "stream_complete", lambda *a, **k: iter(["Thirty ", "days [1]."]))
    with TestClient(app) as c:
        yield c


def upload(c, name, text, **kw):
    return c.post("/api/upload", files={"file": (name, text.encode(), "text/plain")}, **kw)


# ------------------------------------------------------------ single-user mode
def test_single_user_flow(client):
    assert client.get("/api/me").json() == {"auth_required": False, "authenticated": True, "user": "default"}
    r = upload(client, "policy.txt", "Refunds are accepted within 30 days of purchase.")
    assert r.status_code == 200 and r.json()["chunks"] == 1
    assert client.get("/api/documents").json()[0]["name"] == "policy.txt"
    chat = client.post("/api/chat", json={"message": "refund window purchase", "provider": "ollama"})
    assert chat.status_code == 200 and chat.json()["sources"][0]["source"] == "policy.txt"
    assert client.delete("/api/documents/policy.txt").status_code == 200
    assert client.get("/api/documents").json() == []


def test_sse_stream(client):
    upload(client, "policy.txt", "Refunds are accepted within 30 days of purchase.")
    with client.stream("POST", "/api/chat/stream", json={"message": "refund window purchase"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1]["type"] == "done" and events[-1]["answer"] == "Thirty days [1]."
    assert [e["text"] for e in events if e["type"] == "token"] == ["Thirty ", "days [1]."]


def test_chat_validation_errors_are_clear(client, monkeypatch):
    assert client.post("/api/chat", json={"message": "  "}).status_code == 400
    assert client.post("/api/chat", json={"message": "x" * 5000}).status_code == 400
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = client.post("/api/chat", json={"message": "hi", "provider": "gemini"})
    assert r.status_code == 400 and "GEMINI_API_KEY" in r.json()["detail"]
    r = client.post("/api/chat", json={"message": "hi", "provider": "nope"})
    assert r.status_code == 400 and "Unknown provider" in r.json()["detail"]


def test_upload_rejections(client, monkeypatch):
    assert upload(client, "evil.exe", "x").status_code == 400
    r = upload(client, "empty.txt", "   ")
    assert r.status_code == 422 and "No text" in r.json()["detail"]
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    assert upload(client, "big.txt", "some text").status_code == 413
    assert client.get("/api/documents").json() == []                     # nothing half-indexed
    assert not list((config.DOCS_DIR / "default").glob(".incoming-*"))   # temp files cleaned up


def test_unsafe_filenames_are_neutralised(client):
    r = upload(client, "../../etc/passwd.txt", "Plain content here for the file.")
    assert r.status_code == 200 and r.json()["name"] == "passwd.txt"
    assert (config.DOCS_DIR / "default" / "passwd.txt").exists()


# ------------------------------------------------------------ multi-user mode
@pytest.fixture
def secured(client, monkeypatch):
    monkeypatch.setattr(config, "USERS_RAW", f"alice:{auth.hash_password('alicepw', 1000)},"
                                             f"bob:{auth.hash_password('bobpw', 1000)}")
    return client


def login(c, user, pw):
    return c.post("/api/login", json={"username": user, "password": pw})


def test_login_required_everywhere(secured):
    assert secured.get("/api/me").json() == {"auth_required": True, "authenticated": False, "user": None}
    for method, path in [("get", "/api/documents"), ("get", "/api/providers"), ("post", "/api/chat/stream"),
                         ("get", "/api/graph"), ("delete", "/api/documents/x.txt")]:
        assert getattr(secured, method)(path, **({"json": {"message": "hi"}} if method == "post" else {})).status_code == 401
    assert secured.post("/api/upload", files={"file": ("a.txt", b"hello world")}).status_code == 401
    assert secured.get("/api/health").status_code == 200  # health stays public for Docker


def test_users_cannot_see_each_others_documents(secured):
    assert login(secured, "alice", "alicepw").status_code == 200
    assert upload(secured, "plan.txt", "Project Bluebird launches in March with a budget of ten million.").status_code == 200
    assert secured.get("/api/documents").json()[0]["name"] == "plan.txt"
    secured.post("/api/logout")

    assert login(secured, "bob", "bobpw").status_code == 200   # pbkdf2-hashed password
    assert secured.get("/api/documents").json() == []
    out = secured.post("/api/chat", json={"message": "Bluebird launch budget"}).json()
    assert out["answer"] == graph.NO_DOCS and out["sources"] == []
    assert secured.delete("/api/documents/plan.txt").status_code == 200   # no-op for bob...
    secured.post("/api/logout")
    login(secured, "alice", "alicepw")
    assert secured.get("/api/documents").json()[0]["name"] == "plan.txt"  # ...alice's file is intact


def test_bad_login_and_throttle(secured):
    assert login(secured, "alice", "wrong").status_code == 401
    assert login(secured, "ghost", "x").status_code == 401
    for _ in range(5):
        login(secured, "alice", "wrong")
    assert login(secured, "alice", "alicepw").status_code == 429
    auth._fails.clear()


def test_bearer_token_works_for_api_clients(secured):
    token = login(secured, "alice", "alicepw").json()["token"]
    secured.cookies.clear()
    assert secured.get("/api/documents").status_code == 401
    assert secured.get("/api/documents", headers={"Authorization": f"Bearer {token}"}).status_code == 200


# ------------------------------------------------------------ auth unit tests
def test_token_tamper_expiry_and_removed_user(kb, monkeypatch):
    monkeypatch.setattr(config, "USERS_RAW", f"alice:{auth.hash_password('pw', 1000)}")
    t = auth.make_token("alice")
    assert auth.verify_token(t) == "alice"
    assert auth.verify_token(t[:-3] + "AAA") is None
    assert auth.verify_token(t, now=1e12) is None
    monkeypatch.setattr(config, "USERS_RAW", f"carol:{auth.hash_password('pw', 1000)}")
    assert auth.verify_token(t) is None


def test_password_hashing_and_user_parsing(monkeypatch):
    h = auth.hash_password("s3cret", 1000)
    assert auth.verify_password(h, "s3cret") and not auth.verify_password(h, "S3cret")
    assert auth.verify_password("plain", "plain") and not auth.verify_password("plain", "other")
    monkeypatch.setattr(config, "USERS_RAW", "bad name:pbkdf2:1:aa:bb")
    with pytest.raises(ValueError):
        auth.users()


def test_plaintext_passwords_are_refused_with_helpful_message(monkeypatch):
    monkeypatch.setattr(config, "USERS_RAW", "alice:hunter2hunter2")
    with pytest.raises(ValueError, match=r"python -m app.auth hash alice"):
        auth.users()
    monkeypatch.setattr(config, "ALLOW_PLAINTEXT_PASSWORDS", True)   # explicit opt-in for throwaway local tests
    assert auth.users() == {"alice": "hunter2hunter2"}


def test_malformed_hash_is_rejected(monkeypatch):
    for bad in ("alice:pbkdf2:300000:nothex:abcd", "alice:pbkdf2:300000:aabb", "alice:pbkdf2:x:aa:bb"):
        monkeypatch.setattr(config, "USERS_RAW", bad)
        with pytest.raises(ValueError, match="malformed"):
            auth.users()


def test_app_refuses_to_start_with_plaintext_users(kb, monkeypatch):
    monkeypatch.setattr(config, "USERS_RAW", "alice:plainpassword")
    with pytest.raises(ValueError, match="plain-text"):
        with TestClient(app):
            pass


def test_hash_cli_produces_a_working_users_entry(monkeypatch, capsys):
    answers = iter(["correct horse battery", "correct horse battery"])
    monkeypatch.setattr(auth.getpass, "getpass", lambda *_: next(answers))
    assert auth._cli(["hash", "alice"]) == 0
    entry = capsys.readouterr().out.strip()
    assert entry.startswith("alice:pbkdf2:")
    monkeypatch.setattr(config, "USERS_RAW", entry)
    assert auth.authenticate("alice", "correct horse battery") and not auth.authenticate("alice", "wrong")
    short = iter(["short", "short"])
    monkeypatch.setattr(auth.getpass, "getpass", lambda *_: next(short))
    assert auth._cli(["hash"]) == 1
