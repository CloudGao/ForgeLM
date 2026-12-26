"""Effective CPU/memory capacity, including container quotas when exposed."""
from __future__ import annotations

import http.client
import json
import math
import os
import platform
import socket
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import psutil


def _windows_host_available() -> int:
    url = urlsplit(os.getenv("LLM_PLATFORM_LOCAL_CAPACITY_URL") or os.getenv("LLM_PLATFORM_API_URL", ""))
    if (url.scheme not in {"http", "https"} or url.hostname not in {"127.0.0.1", "::1", "localhost"}
            or url.username is not None or url.password is not None or url.query or url.fragment):
        raise ValueError("not a local control plane")
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    # Direct connection only. Never follow redirects, forward tokens or inherit proxies.
    client = connection(url.hostname, url.port, timeout=3)
    try:
        client.request("GET", url.path.rstrip("/") + "/api/local/host-memory")
        response = client.getresponse()
        if response.status != 200:
            raise ValueError("host memory unavailable")
        data = json.loads(response.read(4096))
        if (not isinstance(data, dict) or data.get("system") != "Windows"
                or str(data.get("hostname", "")).casefold() != socket.gethostname().casefold()
                or type(data.get("available_bytes")) is not int or data["available_bytes"] < 0):
            raise ValueError("invalid host memory response")
        return data["available_bytes"]
    finally:
        client.close()


def _powershell_available() -> int:
    powershell = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command",
         "[Console]::Write((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory)"],
        capture_output=True, text=True, timeout=10, check=True)
    value = int(result.stdout.strip()) * 1024
    if value < 0:
        raise ValueError("negative physical memory")
    return value


def training_snapshot_capacity() -> dict:
    """Unknown host capacity is distinct from a measured zero. Fail closed on both."""
    guest = effective_capacity()["memory_available_bytes"]
    if "microsoft" not in platform.release().lower():
        return {"source": "native", "available_bytes": guest}
    failures = {}
    for source, probe in (("local_control_plane", _windows_host_available),
                          ("powershell", _powershell_available)):
        try:
            host = probe()
        except (OSError, ValueError, http.client.HTTPException, subprocess.SubprocessError) as exc:
            failures[source] = {"type": type(exc).__name__, "errno": getattr(exc, "errno", None)}
            continue
        return {"source": source, "guest_bytes": guest, "host_bytes": host,
                "available_bytes": min(host, guest), "failures": failures}
    return {"source": "unknown", "guest_bytes": guest, "available_bytes": None, "failures": failures}


def training_snapshot_memory_available() -> int:
    return training_snapshot_capacity()["available_bytes"] or 0


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def effective_capacity(root: Path = Path("/sys/fs/cgroup")) -> dict[str, int]:
    host_cpus = os.cpu_count() or 1
    try:
        affinity = len(psutil.Process().cpu_affinity())
    except (AttributeError, psutil.Error):
        affinity = host_cpus
    cpus = min(host_cpus, affinity or host_cpus)
    # Inspect ancestors too: a parent quota can be tighter than the leaf quota.
    cpu_roots = {root, root / "cpu", root / "cpu,cpuacct"}
    memory_roots = {root, root / "memory"}
    for line in _read(Path("/proc/self/cgroup")).splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3 or ".." in Path(parts[2]).parts:
            continue
        controllers, relative = parts[1].split(","), parts[2].lstrip("/")
        for base in ([root] if not parts[1] else [root / parts[1], *(root / c for c in controllers)]):
            leaf = base / relative
            for candidate in (leaf, *leaf.parents):
                if candidate == base or base in candidate.parents:
                    if not parts[1] or "cpu" in controllers:
                        cpu_roots.add(candidate)
                    if not parts[1] or "memory" in controllers:
                        memory_roots.add(candidate)
    for base in cpu_roots:
        values = _read(base / "cpu.max").split()
        if len(values) != 2:
            values = [_read(base / "cpu.cfs_quota_us"), _read(base / "cpu.cfs_period_us")]
        try:
            quota, period = map(int, values)
            if quota > 0 and period > 0:
                cpus = min(cpus, max(1, math.floor(quota / period)))
        except ValueError:
            pass
    memory = psutil.virtual_memory()
    total, available = int(memory.total), int(memory.available)
    for base in memory_roots:
        for limit_name, usage_name in (("memory.max", "memory.current"), ("memory.limit_in_bytes", "memory.usage_in_bytes")):
            try:
                limit = int(_read(base / limit_name))
                usage = int(_read(base / usage_name))
                stats = {}
                for line in _read(base / "memory.stat").splitlines():
                    parts = line.split()
                    if len(parts) == 2:
                        stats[parts[0]] = int(parts[1])
                inactive_file = stats.get("total_inactive_file", stats.get("inactive_file", 0))
                # Reclaimable file cache is not pinned working memory.
                working_set = max(0, usage - max(0, inactive_file))
                if 0 < limit <= total:
                    total = limit
                    available = min(available, max(0, limit - working_set))
            except ValueError:
                pass
    return {"cpu_count": cpus, "host_cpu_count": host_cpus,
            "memory_total_bytes": total, "memory_available_bytes": available}


def processing_parallelism(requested, allocation: dict, capacity: dict) -> int:
    limit = min(256, int(capacity["cpu_count"]))
    if allocation.get("cpus"):
        limit = min(limit, max(1, int(allocation["cpus"])))
    # Leave memory for the parent, Arrow buffers and dataset export.
    memory_limit = max(1, int(capacity["memory_available_bytes"]) // (2 * 1024**3))
    limit = max(1, min(limit, memory_limit))
    if requested in (None, "auto"):
        return limit
    if isinstance(requested, bool) or not 1 <= int(requested) <= 256:
        raise ValueError("Data-Juicer np must be auto or an integer between 1 and 256")
    return min(int(requested), limit)


def dataset_loading_parallelism(processes: int, capacity: dict) -> int:
    # Cold Parquet decoding expands compressed row groups in each loader. Its
    # working set is much larger than the streaming map/hash operators' buffers.
    memory_limit = max(1, int(capacity["memory_available_bytes"]) // (8 * 1024**3))
    return max(1, min(processes, 8, memory_limit))
