"""Invoke explicitly trusted, version-pinned local Python entrypoints."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .v2 import fingerprint

OUTPUTS = {
    "initialize": ("M", "model", "weight"),
    "merge": ("M", "merged", "weight"),
    "train": ("M", "model", "weight"),
    "tokenizer": ("M", "tokenizer", "tokenizer"),
    "encode": ("D", "corpus", "tokens"),
    "quantize": ("M", "quantized", "weight"),
    "generate": ("D", "supervised", "source"),
    "release": ("M", "release", "package"),
    "checkpoint": ("M", "checkpoint", "weight"),
    "recovery": ("M", "recovery", "weight"),
}


def checked(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Invalid execution file")
    return path


def parts(root, items, default):
    result = []
    seen = set()
    for part in items:
        path = checked(root, part["path"])
        role = part.get("role", default)
        name = path.relative_to(root.resolve()).as_posix()
        if (role, name) in seen:
            raise ValueError("Duplicate output")
        seen.add((role, name))
        result.append(dict(name=name, role=role, source=str(path)))
    return result


def collect(kind, payload, work, result):
    if kind in {"train", "checkpoint", "recovery"}:
        from llm_platform_core.training_performance import (
            SEARCH_PROTOCOL,
            performance_candidate_passes,
            select_performance_candidate,
        )

        summary = result.setdefault("summary", {})
        if payload["parameters"].get("performance_mode", "auto") == "auto":
            data = summary.get("performance_result") or {}
            rows = data.get("rows", [])
            if (
                data.get("mode") != "auto"
                or data.get("protocol") != SEARCH_PROTOCOL
                or len(rows) < 2
                or not any(r.get("status") == "passed" for r in rows)
                or any(
                    not performance_candidate_passes(r, data.get("limit_mb", 0))
                    for r in rows if r.get("status") == "passed"
                )
                or data.get("chosen") != select_performance_candidate(rows)
            ):
                raise ValueError("Missing or invalid automatic training probe")
        else:
            summary["performance_result"] = {"mode": "off"}
    reports = parts(work, result.get("reports", []), "report")
    output = {
        "outputs": [],
        "summary": result.get("summary", {}),
        "reports": reports,
        "report_digest": fingerprint(reports),
        "metrics": result.get("metrics", []),
        "answers": result.get("answers", []),
    }
    if kind == "evaluate" or (kind == "release" and not result.get("files")):
        return output
    family, version_kind, role = OUTPUTS[kind]
    files = parts(work, result["files"], role)
    if not files or not any(p["role"] == role for p in files):
        raise ValueError("Required output missing")
    meta = result.get("meta", {})
    if kind == "recovery" and not any(p["role"] == "optimizer" for p in files):
        raise ValueError("Recovery requires optimizer state")
    if family == "D":
        meta["params"] = payload["parameters"]
        if kind == "generate":
            from .v2 import inspect_data

            data = inspect_data(files)
            if not {"messages", "mask"} <= data["schema_spec"].keys():
                raise ValueError("Supervised output requires messages and mask")
            meta.update(data)
        if kind == "encode":
            tokenizers = [
                r["version_id"]
                for r in payload["inputs"]
                if r["role"] == "tokenizer" and r["family"] == "M"
            ]
            if len(tokenizers) != 1:
                raise ValueError("Expected tokenizer")
            meta["tokenizer_version_id"] = tokenizers[0]
            meta["encoding_key"] = payload["encoding_key"]
            meta["template_revision_id"] = payload["parameters"].get("template_revision_id")
    else:
        meta.setdefault("config", {})["execution"] = payload["parameters"]
    output["outputs"].append(
        dict(
            family=family,
            name=payload["name"],
            kind=version_kind,
            role=version_kind,
            digest=hashlib.sha256(
                json.dumps([fingerprint(files), meta], sort_keys=True).encode()
            ).hexdigest(),
            files=files,
            meta=meta,
        )
    )
    return output


def deployment(payload, work, inputs):
    key = payload["deployment_id"]
    if len(key) != 32 or not all(c in "0123456789abcdef" for c in key):
        raise ValueError("Invalid deployment key")
    root = work.parents[2] / "installations"
    folder = root / key
    if root.is_symlink() or folder.resolve().parent != root.resolve():
        raise ValueError("Invalid install folder")
    if payload["action"] == "remove":
        if folder.is_dir():
            shutil.rmtree(folder)
        return {"removed": True}
    generation = payload["generation"]
    target = folder / str(generation)
    if target.resolve().parent != folder.resolve():
        raise ValueError("Invalid generation")
    target.mkdir(exist_ok=True, parents=True)
    for part in inputs[0]["files"]:
        dest = (target / part["name"]).resolve()
        if not dest.is_relative_to(target.resolve()) or dest.is_symlink():
            raise ValueError("Invalid package member")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(part["source"], dest)
    entry = checked(target, payload["entrypoint"])
    compile(entry.read_bytes(), str(entry), "exec")
    if (
        fingerprint([{**p, "source": str(target / p["name"])} for p in inputs[0]["files"]])
        != inputs[0]["version"]["digest"]
    ):
        raise ValueError("Installation digest mismatch")
    return {"generation": generation, "digest": inputs[0]["version"]["digest"]}


def _failure_hint(log: Path, entry: Path) -> str:
    """Keep only built-in exception names and entrypoint line numbers."""
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 32768))
            tail = stream.read(32768).decode("utf-8", errors="replace")
    except OSError:
        return ""
    _, marker, trace = tail.rpartition("Traceback (most recent call last):")
    if not marker:
        return ""
    frames = re.findall(r'(?m)^  File "([^"\r\n]+)", line ([0-9]{1,8})\b', trace)
    lines = [n for path, n in frames if Path(path).name == entry.name]
    errors = re.findall(
        r"(?m)^(AssertionError|RuntimeError|NameError|TypeError|ValueError|KeyError|"
        r"IndexError|FileNotFoundError|ModuleNotFoundError|MemoryError|"
        r"UnboundLocalError|torch\.OutOfMemoryError)(?=:|\r?$)",
        trace,
    )
    if lines and errors:
        return f" ({errors[-1]}, entrypoint line {lines[-1]})"
    return ""


def run(kind, payload, work, inputs):
    code = next(r for r in inputs if r["family"] == "C")
    if "installed_root" in payload:
        src = Path(payload["installed_root"])
        local = [{**p, "source": str(checked(src, p["name"]))} for p in code["files"]]
        if fingerprint(local) != code["version"]["digest"]:
            raise ValueError("Installed program changed")
        code = {**code, "files": []}
    else:
        src = work / "code"
    src.mkdir(exist_ok=True)
    for part in code["files"]:
        if part["role"] == "source":
            dest = (src / part["name"]).resolve()
            if not dest.is_relative_to(src.resolve()):
                raise ValueError("Invalid code path")
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(part["source"], dest)
    entry = checked(src, payload["program"]["entrypoint"])
    request = work / "request.json"
    body = {"kind": kind, "inputs": inputs, "parameters": payload["parameters"]}
    if kind == "train":
        from llm_platform_core import training_performance

        mode = payload["parameters"].get("performance_mode", "auto")
        if mode not in ("auto", "off"):
            raise ValueError("Invalid performance_mode")
        policy = Path(training_performance.__file__).read_bytes()
        module = "forgelm_performance.py"
        (work / module).write_bytes(policy)
        body["performance"] = {
            "mode": mode,
            "module": module,
            "sha256": hashlib.sha256(policy).hexdigest(),
        }
    bootstrap = []
    if (kind == "train" and mode == "auto") or (
        kind == "evaluate" and payload["parameters"].get("runtime_probe") is True
    ):
        from . import training_runtime

        runtime = work / "forgelm_runtime.py"
        shutil.copyfile(training_runtime.__file__, runtime)
        body["runtime"] = {
            "module": runtime.name,
            "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
        }
        bootstrap = [str(runtime), "--v2"]
    request.write_text(json.dumps(body), encoding="utf-8")
    (work / "checkpoints").mkdir(exist_ok=True)
    with (work / "log.txt").open("wb") as stream:
        status = subprocess.Popen(
            [sys.executable, "-E", "-s", *bootstrap, str(entry), str(request)],
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        while status.poll() is None:
            try:
                status.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                if (work / ".cancel").exists():
                    import psutil

                    try:
                        children = psutil.Process(status.pid).children(recursive=True)
                    except psutil.NoSuchProcess:
                        children = []
                    status.kill()
                    for child in children:
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                    status.wait()
                    raise ValueError("Cancelled") from None
    if status.returncode:
        hint = _failure_hint(work / "log.txt", entry)
        raise ValueError(f"Executor exited with code {status.returncode}{hint}")
    result = json.loads((work / "result.json").read_text(encoding="utf-8"))
    if bootstrap:
        report = json.loads((work / "runtime-report.json").read_text(encoding="utf-8"))
        if report["implementation_sha256"] != body["runtime"]["sha256"]:
            raise ValueError("Training runtime changed")
        result.setdefault("summary", {})["runtime"] = report
    if kind == "train":
        summary = result.setdefault("summary", {})
        summary["performance_request"] = body["performance"]
    if kind == "inference":
        chunks = result.get("chunks")
        if (
            not isinstance(chunks, list)
            or not chunks
            or not all(isinstance(s, str) for s in chunks)
        ):
            raise ValueError("Executor must return text chunks")
        return {"summary": {"chunks": chunks}}
    return collect(kind, payload, work, result)
