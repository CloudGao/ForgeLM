# Local managed objects

Run in this directory with Python 3.11.

```sh
python -m pip install -r requirements.txt
python -c "import duckdb; duckdb.sql('INSTALL ducklake')"
python demo.py
python -m unittest -v
```

The demo uses a temporary lake. For persistent use, open Lake("samples.db") and keep the catalog, its .files directory and its .objects directory together. Use a new catalog for this experiment. Only use trusted SQL and trusted local storage.

Use lake.transaction() for both lake.put(path) and the SQL statement consuming its return value. Let errors propagate out of the block. Do not issue transaction control statements inside it. Pass a prior reference as the second argument to preserve identity across versions. Use lake.content() for ordered strings and references. Use lake.open(ref) as a context manager for streaming and seek, or file_read_range(column, offset, length) in SQL for up to 16 MiB per call. Call lake.verify(ref) for full SHA-256 verification.

FILE and CONTENT are connection-local aliases. DuckLake persists nested values. The append-only lake._managed.versions table is managed by this helper but visible to SQL. Raw SQL can bypass validation. Unknown references return NULL in the SQL macro. The Python API raises KeyError. No cross-process coordination, automatic garbage collection, crash cleanup, or remote storage support. Keep the object directory private. Do not remove unreferenced files based on the latest snapshot.

## Loopback S3 experiment

Install boto3 (tested with 1.44.23). Use a separate catalog for S3Lake and always reopen it with S3Lake. From the project root, place rclone.exe in .store, create .store/data/ducklake-test and put a random hex secret in .store/secret. Keep this directory outside Git. Start the server in PowerShell in .store using the following commands or the supplied local start.ps1. Stop with Ctrl+C.

```powershell
$env:RCLONE_AUTH_KEY = '"ducklake,' + (Get-Content secret -Raw).Trim() + '"'
./rclone.exe serve s3 data --addr 127.0.0.1:19090 --config NUL
```

From examples/managed_objects run python s3_demo.py to create a persistent test catalog and two retained versions per run. Run python s3_benchmark.py for 32 warm 64 KiB reads per mode after one warm-up, inside a transaction rolled back after measurement. The stream test reuses a handle. The SQL test includes query planning and reference lookup. This is a local HTTP experiment with trusted clients. The server does not enforce object immutability.
