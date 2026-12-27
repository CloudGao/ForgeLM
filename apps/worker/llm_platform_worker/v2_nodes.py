"""Worker-side transforms over the immutable inputs of one workflow node."""

import hashlib
import json
import math
from pathlib import Path

from .adapters.dataset_viewer import _format_family, _source_expression, _sql_literal
from .v2 import fingerprint, inspect_data


def transform(inputs, work, params, split=False):
    import duckdb

    sources = []
    for item in inputs:
        for part in item["files"]:
            if part["role"] != "source":
                continue
            path = Path(part["name"])
            family = _format_family(path)
            if not family:
                raise ValueError("Unsupported source format")
            sources.append(
                "SELECT * FROM " + _source_expression(family, [path], [Path(part["source"])])
            )
    if not sources:
        raise ValueError("No structured data")
    formats = {"parquet": "PARQUET", "jsonl": "JSON, ARRAY false", "csv": "CSV, HEADER true"}
    extension = params.get("format", "parquet")
    if extension not in formats:
        raise ValueError("Unsupported conversion format")
    files = []
    with duckdb.connect() as db:
        db.execute("SET threads=2")
        db.execute("SET temp_directory=" + _sql_literal(work.as_posix()))
        query = " UNION ALL BY NAME ".join(sources)
        for rule in params.get("rules", []):
            op = rule["op"]
            if op == "deduplicate":
                query = f"SELECT DISTINCT * FROM ({query})"
                continue
            col = '"' + rule["column"].replace('"', '""') + '"'
            if op == "trim":
                query = f"SELECT * REPLACE(trim({col}) AS {col}) FROM ({query})"
            elif op == "not_empty":
                query = f"SELECT * FROM ({query}) WHERE length(trim({col}))>0"
            elif op == "min_length":
                query = f"SELECT * FROM ({query}) WHERE length({col})>={int(rule['value'])}"
            else:
                raise ValueError("Unknown cleaning rule")
        if split:
            ratio = float(params["validation_ratio"])
            if not 0 < ratio < 1:
                raise ValueError("Expected validation ratio between 0 and 1")
            seed = int(params["seed"])
            db.execute(
                f"CREATE TEMP TABLE ranked AS SELECT *,row_number() OVER () AS __row_id FROM ({query})"
            )
            n = db.execute("SELECT count(*) FROM ranked").fetchone()[0]
            if n < 2:
                raise ValueError("At least two records required")
            size = min(n - 1, max(1, round(n * ratio)))
            db.execute(
                f"CREATE TEMP TABLE chosen AS SELECT __row_id FROM ranked ORDER BY hash(__row_id,{seed}) LIMIT {size}"
            )
            queries = [
                (
                    "train",
                    "SELECT * EXCLUDE(__row_id) FROM ranked ANTI JOIN chosen USING(__row_id) ORDER BY __row_id",
                ),
                (
                    "validation",
                    "SELECT * EXCLUDE(__row_id) FROM ranked SEMI JOIN chosen USING(__row_id) ORDER BY __row_id",
                ),
            ]
        else:
            queries = [("part", query)]
        for label, sql in queries:
            path = work / (label + "." + extension)
            db.execute(
                f"COPY ({sql}) TO {_sql_literal(path.as_posix())} (FORMAT {formats[extension]})"
            )
            files.append(dict(name=path.name, role="source", source=str(path)))
    return files, inspect_data(files)


def run_node(kind, payload, work, resolved):
    params = payload["parameters"]
    data = [i for i in resolved if i["family"] == "D"]
    out = dict(family="D", kind=kind, name=payload["name"], role="dataset", files=[])
    if kind == "analyze":
        summaries = []
        for item in data:
            parts = [part for part in item["files"] if part["role"] == "source"]
            if not parts:
                raise ValueError("Analysis requires materialized sources")
            summaries.append({"version_id": item["version_id"], **inspect_data(parts)})
        path = work / "analysis.json"
        path.write_text(json.dumps(summaries, ensure_ascii=False), encoding="utf-8")
        reports = [dict(role="report", name=path.name, source=str(path))]
        return {
            "summary": {"datasets": summaries},
            "reports": reports,
            "report_digest": fingerprint(reports),
        }
    if kind == "annotate":
        import pyarrow as pa
        import pyarrow.parquet as pq

        source = data[0]
        v = source["version"]
        existing = {}
        for member in source["files"]:
            if member["role"] == "annotations":
                for row in pq.read_table(member["source"]).to_pylist():
                    existing[(row["record_id"], row["scheme_code"], row["label_code"])] = row
        for change in source["changes"]:
            value = json.loads(change["value"])["effective"]
            key = (change["sample_key"], params["scheme_revision_id"], change["label_key"])
            if value is None:
                existing.pop(key, None)
            else:
                existing[key] = dict(
                    record_id=key[0],
                    scheme_code=key[1],
                    label_code=key[2],
                    group_code="default",
                    value=json.dumps(value, ensure_ascii=False),
                )
        path = work / "labels.parquet"
        schema = pa.schema(
            [
                (name, pa.string())
                for name in ("record_id", "scheme_code", "label_code", "group_code", "value")
            ]
        )
        pq.write_table(pa.Table.from_pylist(list(existing.values()), schema=schema), path)
        out.update(
            kind="annotated",
            reuse=v["id"],
            files=[dict(role="annotations", name=path.name, source=str(path))],
        )
        meta = {
            k: v[k]
            for k in (
                "schema_spec",
                "row_count",
                "token_count",
                "tokenizer_version_id",
                "encoding_key",
            )
        }
    elif kind in ("clean", "convert"):
        out["files"], meta = transform(data, work, params)
    elif kind == "split":
        files, _ = transform(data, work, params, True)
        outputs = []
        for file in files:
            meta = inspect_data([file])
            role = Path(file["name"]).stem
            meta.update(params=params, seed=int(params["seed"]))
            outputs.append(
                {
                    **out,
                    "kind": "validation" if role == "validation" else "clean",
                    "name": payload["name"] + " · " + role,
                    "files": [file],
                    "role": role,
                    "meta": meta,
                    "digest": fingerprint([file]),
                }
            )
        return {"outputs": outputs}
    elif kind == "mixture":
        weights = params["weights"]
        if len(data) != len(weights) or not all(math.isfinite(w) and w > 0 for w in weights):
            raise ValueError("One positive weight required per source")
        selections = params.get("selections", [{} for _ in data])
        if len(selections) != len(data) or not all(isinstance(s, dict) for s in selections):
            raise ValueError("Invalid source selections")
        sources = [
            dict(
                dataset_version_id=d["version_id"],
                ordinal=i,
                weight=weights[i],
                selection=selections[i],
            )
            for i, d in enumerate(data)
        ]
        meta = dict(sources=sources, seed=int(params["seed"]))
        params = {"sampler": "weighted-v1", **params}
    elif kind == "view":
        if len(data) != 1 or int(params["seq_len"]) < 1:
            raise ValueError("Expected one dataset and a positive sequence length")
        v = data[0]["version"]
        out["reuse"] = v["id"]
        meta = {
            k: v[k]
            for k in (
                "schema_spec",
                "row_count",
                "token_count",
                "tokenizer_version_id",
                "encoding_key",
            )
        }
        meta["seq_len"] = int(params["seq_len"])
    else:
        raise ValueError("No compatible executor configured")
    meta["params"] = params
    out["meta"] = meta
    out["digest"] = hashlib.sha256(
        json.dumps([payload, fingerprint(out["files"])], sort_keys=True).encode()
    ).hexdigest()
    return {"outputs": [out]}
