"""Platform-wide retention configuration and candidates for the existing cleanup plans."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path

from llm_platform_core.storage_cleanup import checked_path, inspect_target
from llm_platform_core.storage_layout import platform_state_root

from ..config import get_settings
from ..models import utcnow
from ..schemas import StorageMaintenancePolicy


def policy_path() -> Path:
    root = platform_state_root(get_settings().storage_root).absolute()
    return checked_path(root / "config" / "storage-policy.json", root)


def maintenance_policy() -> dict:
    path = policy_path()
    value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return StorageMaintenancePolicy.model_validate(value).model_dump()


def save_maintenance_policy(policy: StorageMaintenancePolicy) -> dict:
    path = policy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(policy.model_dump(), stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return policy.model_dump()


def backup_candidates(session, *, only_path=None):
    """Global ownership; never infer permission to delete from age alone."""
    from .data_cleanup import PLAN_KIND, Context

    policy = maintenance_policy()
    root = platform_state_root(get_settings().storage_root).absolute()
    directory = checked_path(root / "backups", root)
    if not directory.is_dir():
        return []
    ctx = Context(session)
    paths = []
    for path in directory.iterdir():
        # Only standalone database backups, never sidecars, directories or links.
        if path.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
            continue
        checked_path(path, root)
        if path.is_file():
            paths.append(path)
    paths.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    newest = set(paths[:policy["backup_keep_last"]])
    cutoff = (utcnow() - timedelta(days=policy["backup_min_age_days"])).timestamp()
    db_url = get_settings().database_url
    active_db = (Path(db_url.removeprefix("sqlite:///")).resolve()
                 if db_url.startswith("sqlite:///") else None)
    result = []
    for path in paths:
        if only_path and path != Path(only_path):
            continue
        reason = ""
        if policy["backup_cleanup"] == "retain":
            reason = "平台备份策略为长期保留"
        elif path in newest:
            reason = "保留最新备份份数"
        elif path.stat().st_mtime > cutoff:
            reason = "备份最小保留期限尚未结束"
        elif active_db == path.resolve():
            reason = "当前控制面数据库禁止清理"
        elif any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
            reason = "备份仍有数据库日志文件，禁止清理"
        reason = reason or ctx.path_reason(path)
        result.append({"path": str(path), "category": "platform_backup",
                       **inspect_target(path, root), "reclaimable": not reason,
                       "reason": reason or "超过保留期限且已保留最新备份",
                       "task_id": None, "attempt_id": None,
                       "metadata_json": {"cleanup_kind": PLAN_KIND, "root": str(root),
                                         "project_name": "平台共享", "owner_label": path.name,
                                         "impact": "删除该日期的数据库备份，不能再从此备份恢复"}})
    return result
