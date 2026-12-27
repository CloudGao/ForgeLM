"""Invoke explicitly trusted, version-pinned local Python entrypoints."""

import hashlib
import json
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
    request.write_text(
        json.dumps({"kind": kind, "inputs": inputs, "parameters": payload["parameters"]}),
        encoding="utf-8",
    )
    (work / "checkpoints").mkdir(exist_ok=True)
    with (work / "log.txt").open("wb") as stream:
        status = subprocess.Popen(
            [sys.executable, "-E", "-s", str(entry), str(request)],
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
