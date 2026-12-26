import json
from types import SimpleNamespace

import pytest
from llm_platform_worker import resource_capacity as cap


@pytest.fixture
def wsl(monkeypatch):
    monkeypatch.setattr(cap.platform, "release", lambda: "linux-microsoft-WSL2")
    monkeypatch.setattr(cap, "effective_capacity", lambda: {"memory_available_bytes": 100})
    monkeypatch.setenv("LLM_PLATFORM_LOCAL_CAPACITY_URL", "http://127.0.0.1:8000")
    data = {"system": "Windows", "hostname": cap.socket.gethostname(), "available_bytes": 77}

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("127.0.0.1", 8000, 3)

        def request(self, method, path):
            assert (method, path) == ("GET", "/api/local/host-memory")

        def getresponse(self):
            return SimpleNamespace(status=200, read=lambda n: json.dumps(data).encode())

        def close(self):
            pass

    monkeypatch.setattr(cap.http.client, "HTTPConnection", Connection)
    return data


@pytest.mark.parametrize("host", [0, 60, 200])
def test_local_probe_without_interop(wsl, monkeypatch, host):
    wsl["available_bytes"] = host
    monkeypatch.setattr(cap, "_powershell_available", lambda: pytest.fail("unexpected interop"))
    result = cap.training_snapshot_capacity()
    assert result["available_bytes"] == min(host, 100)
    assert result["source"] == "local_control_plane"


@pytest.mark.parametrize(
    "key,value",
    [
        ("system", "Linux"),
        ("hostname", "foreign"),
        ("available_bytes", -1),
        ("available_bytes", True),
    ],
)
def test_wrong_host_or_invalid_response_falls_back(wsl, monkeypatch, key, value):
    wsl[key] = value
    monkeypatch.setattr(cap, "_powershell_available", lambda: 72)
    assert cap.training_snapshot_memory_available() == 72


def test_remote_url_and_missing_interop_fail_closed(wsl, monkeypatch):
    monkeypatch.setenv("LLM_PLATFORM_LOCAL_CAPACITY_URL", "http://remote.invalid")

    def unavailable():
        raise OSError(8, "Exec format error")

    monkeypatch.setattr(cap, "_powershell_available", unavailable)
    result = cap.training_snapshot_capacity()
    assert result["available_bytes"] is None
    assert result["failures"]["powershell"]["errno"] == 8
    assert cap.training_snapshot_memory_available() == 0


def test_native_uses_effective_capacity(wsl, monkeypatch):
    monkeypatch.setattr(cap.platform, "release", lambda: "Linux")
    assert cap.training_snapshot_memory_available() == 100
