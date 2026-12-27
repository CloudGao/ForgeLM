from ..services.dataset_lake import _text, lake
from ..services.lake_assets import _records
from .catalog import TABLES, exact


def resolve(inputs, project, stack=()):
    result = []
    for item in inputs:
        family, key = item["family"], item["version_id"]
        if key in stack or len(stack) >= 64:
            raise ValueError("Cyclic or excessively deep dataset graph")
        version = exact(family, key, project)
        table, column = TABLES[family][-2:]
        files = _records(f"""SELECT path AS name, role,ordinal,ducklake_file_path('lake',payload) AS location
            FROM lake.{table} WHERE {column}={_text(key)} ORDER BY ordinal""")
        for file in files:
            path = (lake.directory / file.pop("location")).resolve(strict=True)
            if not path.is_relative_to(lake.directory / "objects") or not path.is_file():
                raise ValueError("Invalid managed object")
            file["source"] = str(path)
        entry = dict(**item, version=version, files=files)
        if family == "D" and not files and version["sources"]:
            entry["parents"] = resolve(
                [
                    dict(family="D", version_id=s["dataset_version_id"], role="source")
                    for s in version["sources"]
                ],
                project,
                (*stack, key),
            )
        result.append(entry)
    return result
