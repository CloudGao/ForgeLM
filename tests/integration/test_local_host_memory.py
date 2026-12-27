import platform
import socket

from fastapi.testclient import TestClient
from llm_platform.legacy import app


def test_host_memory_only_on_loopback(client):
    result = client.get("/api/local/host-memory")
    assert result.status_code == 200
    assert result.json()["system"] == platform.system()
    assert result.json()["hostname"] == socket.gethostname()
    assert result.json()["available_bytes"] >= 0
    assert (
        TestClient(app, client=("192.0.2.1", 1234)).get("/api/local/host-memory").status_code == 403
    )
