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


def materialize(data, work, params, sources):
    import duckdb

    count = int(params["row_count"])
    if count <= 0:
        raise ValueError("Materialized mixture needs a positive row count")
    total = sum(item["weight"] for item in sources)
    if not math.isfinite(total):
        raise ValueError("Invalid weight sum")
    seed = int(params["seed"])
    branches = []
    cumulative = 0.0
    assigned = 0
    with duckdb.connect() as db:
        db.execute("SET threads=2")
        db.execute("SET temp_directory=" + _sql_literal(work.as_posix()))
        for i, (entry, spec) in enumerate(zip(data, sources, strict=True)):
            selection = spec["selection"]
            if set(selection) - {"offset", "limit"}:
                raise ValueError("Only offset and limit supported for physical mixtures")
            offset = int(selection.get("offset", 0))
            limit = int(selection.get("limit", 2**63 - 1))
            if offset < 0 or limit <= 0:
                raise ValueError("Invalid sample range")
            readers = []
            for part in entry["files"]:
                if part["role"] != "source":
                    continue
                logical = Path(part["name"])
                family = _format_family(logical)
                if not family:
                    raise ValueError("Mixture requires structured sources")
                readers.append(
                    "SELECT * FROM " + _source_expression(family, [logical], [Path(part["source"])])
                )
            if not readers:
                raise ValueError("No materialized data for source")
            relation = " UNION ALL BY NAME ".join(readers)
            db.execute(f"""CREATE TEMP VIEW source_{i} AS SELECT *,row_number() OVER ()-1 AS __pos
                FROM ({relation} LIMIT {limit} OFFSET {offset})""")
            size = db.execute(f"SELECT count(*) FROM source_{i}").fetchone()[0]
            if not size:
                raise ValueError("Empty mixture selection")
            cumulative += spec["weight"]
            next_count = round(count * cumulative / total)
            quota = next_count - assigned
            branches.append(f"""SELECT src.* EXCLUDE(__pos),r+{assigned} AS __slot FROM range({quota}) AS t(r)
                JOIN source_{i} src ON src.__pos=hash(r,{i},{seed})%{size}""")
            assigned = next_count
        path = work / "mixture.parquet"
        sql = " UNION ALL BY NAME ".join(branches)
        db.execute(
            f"COPY (SELECT * EXCLUDE(__slot) FROM ({sql}) ORDER BY hash(__slot,{seed}),__slot) TO {_sql_literal(path.as_posix())} (FORMAT PARQUET)"
        )
    files = [dict(name=path.name, role="source", source=str(path))]
    return files, inspect_data(files)


def analyze(data, work, params):
    import duckdb

    reports = []
    summaries = []
    with duckdb.connect() as db:
        db.execute("SET threads=2")
        db.execute("SET temp_directory=" + _sql_literal(work.as_posix()))
        for ordinal, item in enumerate(data):
            parts = [part for part in item["files"] if part["role"] == "source"]
            if not parts:
                raise ValueError("Analysis requires materialized sources")
            summary = {"version_id": item["version_id"], **inspect_data(parts)}
            queries = []
            for part in parts:
                logical = Path(part["name"])
                family = _format_family(logical)
                if not family:
                    raise ValueError("Analysis requires structured files")
                expression = _source_expression(family, [logical], [Path(part["source"])])
                queries.append(
                    f"SELECT {_sql_literal(part['name'])} AS logical_name, row_number() OVER () AS position, "
                    f"sha256(to_json(src)::VARCHAR) AS content_hash FROM {expression} src"
                )
            db.execute("CREATE OR REPLACE TEMP VIEW hashes AS " + " UNION ALL ".join(queries))
            summary["duplicate_rows"] = db.execute(
                "SELECT count(*)-count(DISTINCT content_hash) FROM hashes"
            ).fetchone()[0]
            if params.get("index"):
                index = work / f"hashes-{ordinal}.parquet"
                db.execute(
                    f"COPY (SELECT * FROM hashes ORDER BY content_hash) TO {_sql_literal(index.as_posix())} (FORMAT PARQUET)"
                )
                reports.append(dict(role="index", name=index.name, source=str(index)))
            summaries.append(summary)
    path = work / "analysis.json"
    path.write_text(json.dumps(summaries, ensure_ascii=False), encoding="utf-8")
    reports.append(dict(role="report", name=path.name, source=str(path)))
    return {
        "summary": {"datasets": summaries},
        "reports": reports,
        "report_digest": fingerprint(reports),
    }


def run_node(kind, payload, work, resolved):
    params = payload["parameters"]
    data = [i for i in resolved if i["family"] == "D"]
    out = dict(family="D", kind=kind, name=payload["name"], role="dataset", files=[])
    if kind == "analyze":
        return analyze(data, work, params)
    if kind == "compare":
        models = [m for m in resolved if m["family"] == "M"]
        if len(models) < 2:
            raise ValueError("Comparison requires at least two model versions")
        details = []
        for model in models:
            v = model["version"]
            detail = {
                k: v[k]
                for k in (
                    "id",
                    "kind",
                    "precision",
                    "parameter_count",
                    "architecture",
                    "step",
                    "digest",
                )
            }
            if params.get("samples"):
                from tokenizers import Tokenizer

                file = next(
                    (
                        m
                        for m in model["files"]
                        if m["role"] == "tokenizer" and m["name"].endswith("tokenizer.json")
                    ),
                    None,
                )
                if not file or v["kind"] != "tokenizer":
                    raise ValueError("Sample comparison requires tokenizer.json")
                tokenizer = Tokenizer.from_file(file["source"])
                detail["lengths"] = [len(tokenizer.encode(text).ids) for text in params["samples"]]
            details.append(detail)
        return {"summary": {"comparisons": details}}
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
        if params.get("materialize"):
            params["sampler"] = "quota-hash-v1"
            out["files"], details = materialize(data, work, params, sources)
            meta.update(details)
        if params.get("supervised"):
            out["kind"] = "supervised_mixture"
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
