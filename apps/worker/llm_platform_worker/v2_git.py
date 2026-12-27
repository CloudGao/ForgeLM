"""Read the pinned tree without checkout, hooks, packing or worktree content."""

import subprocess
from pathlib import Path, PurePosixPath

from .v2 import fingerprint


def materialize(payload, work: Path):
    params = payload["parameters"]
    command = ["git", "-C", payload["repository_path"]]
    tree = subprocess.check_output([*command, "ls-tree", "-rz", params["commit_ref"]], timeout=60)
    work.mkdir(parents=True, exist_ok=True)
    files = []
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        header, raw = entry.split(b"\t", 1)
        mode, kind, oid = header.decode().split()
        name = raw.decode()
        logical = PurePosixPath(name)
        if (
            mode not in ("100644", "100755")
            or kind != "blob"
            or ".." in logical.parts
            or logical.is_absolute()
            or ":" in name
            or chr(92) in name
        ):
            raise ValueError("Unsupported Git member, link or submodule")
        if logical.name in (".env", "id_rsa", "id_ed25519") or logical.suffix in (".pem", ".key"):
            raise ValueError("Repository contains private configuration or keys")
        path = work / str(len(files))
        with path.open("wb") as stream:
            subprocess.run(
                [*command, "cat-file", "blob", oid], stdout=stream, check=True, timeout=120
            )
        role = (
            "lock"
            if logical.name.endswith(".lock")
            or logical.name in ("package-lock.json", "pnpm-lock.yaml")
            else "source"
        )
        files.append(dict(name=name, role=role, source=str(path)))
    if not files:
        raise ValueError("Empty commit")
    return {
        "outputs": [
            {
                **payload["output"],
                "meta": {**params, "manifest": {"format": "git-tree"}},
                "files": files,
                "digest": fingerprint(files),
            }
        ]
    }
