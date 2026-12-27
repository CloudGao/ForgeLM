"""In-place, transactional upgrade of the single-host v2 pilot catalog."""

from __future__ import annotations

import re

# Source order is a part of the migration format. Old scalar fields had no path.
_LAYOUTS = {
    "model_files": (
        "model_versions",
        "model_version_id",
        ("weights", "files"),
        ("tokenizer", "optimizer", "scheduler", "rng"),
    ),
    "code_files": ("code_versions", "code_version_id", (), ("package", "dependency_lock")),
    "experiment_files": ("experiments", "experiment_id", ("reports",), ()),
}


def _members(parent, arrays, scalars):
    branches = []
    for group, field in enumerate(arrays):
        branches.append(f"""
            SELECT id AS owner_id, {group} AS grp, f.ordinal AS pos,
                   f.role AS role, f.path AS path, f.payload AS payload
            FROM (SELECT id, unnest("{field}") AS f FROM lake.{parent})
        """)
    for group, field in enumerate(scalars, len(arrays)):
        branches.append(f"""
            SELECT id AS owner_id, {group} AS grp, 0 AS pos,
                   '{field}' AS role, '{field}' AS path, "{field}" AS payload
            FROM lake.{parent} WHERE "{field}" IS NOT NULL
        """)
    return " UNION ALL ".join(branches)


def _upgrade(table, ddl):
    parent, key, arrays, scalars = _LAYOUTS[table]
    src = _members(parent, arrays, scalars)
    ordered = f"""
        SELECT owner_id, role, path,
               row_number() OVER (PARTITION BY owner_id ORDER BY grp, pos) - 1 AS ordinal,
               payload
        FROM ({src})
    """
    drops = "\n".join(
        f'ALTER TABLE lake.{parent} DROP COLUMN "{field}";' for field in (*arrays, *scalars)
    )
    return f"""
        {ddl};
        SELECT error('Invalid legacy file member: {table}') FROM ({src})
        WHERE pos IS NULL OR pos < 0 OR role IS NULL OR trim(role)=''
           OR path IS NULL OR trim(path)='' OR payload IS NULL
           OR starts_with(path,'/') OR contains(path,chr(92))
           OR regexp_matches(path,'(^|/)[.][.]?(/|$)|^[a-zA-Z]:|//')
        LIMIT 1;
        SELECT error('Duplicate legacy file member: {table}') FROM ({src})
        GROUP BY owner_id
        HAVING count(*) <> count(DISTINCT (grp,pos))
            OR count(*) <> count(DISTINCT (role,path));
        INSERT INTO lake.{table} (id,{key},role,path,ordinal,payload)
        SELECT uuid()::VARCHAR, owner_id, role, path, ordinal, payload FROM ({ordered});
        SELECT error('File count mismatch: {table}')
        WHERE (SELECT count(*) FROM lake.{table}) <> (SELECT count(*) FROM ({src}));
        SELECT error('File reference mismatch: {table}') FROM (
            SELECT owner_id,role,path,ordinal,ducklake_file_version(payload) FROM ({ordered})
            EXCEPT ALL
            SELECT {key},role,path,ordinal,ducklake_file_version(payload) FROM lake.{table}
        ) LIMIT 1;
        {drops}
    """


def migration_sql(schema, tables, columns, dataset_upgrade):
    """Build one transaction only after recognizing a complete source layout."""
    definitions = {
        name: ddl
        for ddl, name in re.findall(r"(CREATE TABLE lake\.(\w+) \(.*?\n\));", schema, re.S)
    }
    tables = set(tables)
    required_tables = definitions.keys() - {*_LAYOUTS, "dataset_files"}
    if not required_tables.issubset(tables):
        raise ValueError("Incomplete DuckLake catalog")
    present = tables.intersection(_LAYOUTS)
    if present and present != set(_LAYOUTS):
        raise ValueError("Mixed file member layout")
    old_dataset = "dataset_files" not in tables
    for table, ddl in definitions.items():
        if table not in tables:
            continue
        required = set(re.findall(r'^    "(\w+)"', ddl, re.M))
        if table == "dataset_versions" and old_dataset:
            required.update(("relation_name", "files"))
        if not present:
            for parent, _, arrays, scalars in _LAYOUTS.values():
                if table == parent:
                    required.update((*arrays, *scalars))
        if columns.get(table) != required:
            raise ValueError(f"Unexpected columns in lake.{table}")
    changes = []
    if old_dataset:
        changes.append(dataset_upgrade(definitions["dataset_files"]))
    if not present:
        changes.extend(_upgrade(table, definitions[table]) for table in _LAYOUTS)
    if changes:
        return "BEGIN;\n" + "\n".join(changes) + "\nCOMMIT;"
    return None
