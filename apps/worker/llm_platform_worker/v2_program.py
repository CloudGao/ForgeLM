"""Invoke explicitly trusted, version-pinned local Python entrypoints."""

import hashlib
import json
import shutil
import subprocess
import sys

from .v2 import fingerprint

OUTPUTS = {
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
        if kind == "encode":
            tokenizers = [
                r["version_id"]
                for r in payload["inputs"]
                if r["role"] == "tokenizer" and r["family"] == "M"
            ]
            if len(tokenizers) != 1:
                raise ValueError("Expected tokenizer")
            meta["tokenizer_version_id"] = tokenizers[0]
            meta["encoding_key"] = hashlib.sha256(
                json.dumps(
                    [payload["inputs"], payload["parameters"], payload["project_id"]],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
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


def run(kind, payload, work, inputs):
    code = next(r for r in inputs if r["family"] == "C")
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
    request.write_text(
        json.dumps({"kind": kind, "inputs": inputs, "parameters": payload["parameters"]}),
        encoding="utf-8",
    )
    (work / "checkpoints").mkdir(exist_ok=True)
    with (work / "log.txt").open("wb") as stream:
        status = subprocess.run(
            [sys.executable, "-E", "-s", str(entry), str(request)],
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if status.returncode:
        raise ValueError(f"Executor exited with code {status.returncode}")
    result = json.loads((work / "result.json").read_text(encoding="utf-8"))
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
