# DuckLake managed objects for ForgeLM v2

Source snapshot of https://github.com/duckdb/ducklake at
2be153e5e18e90a009c279f61c0a5c4bb4e6b73b plus the local feature/managed-objects
working tree, including untracked native sources and tests. See LICENSE.
Includes src, build inputs, scripts, managed-object examples and tests.
Excludes upstream CI, unrelated test suites, Git metadata and submodule contents.

Build dependencies in the original environment:
- duckdb/ https://github.com/duckdb/duckdb at d54cbbe3df17e8e5ce68312f483b4155836112aa
- extension-ci-tools/ https://github.com/duckdb/extension-ci-tools at 795096d04b009c0d087468439ebb526a5460dfac
- CRoaring 5.6.1. The optional httpfs 77392a7207 rclone patch is in examples/managed_objects.

For Windows V2 use the MSVC Release httpfs and ducklake extensions with
the official CPython 3.11 duckdb==2.0.0 wheel. See [deployment and checks](../../docs/changes/2026-12-27-msvc-wheel.md).
The earlier windows-x64.sha256 refers only to the MinGW DLL bundle.

The local, ignored runtime/ directory contains the existing Linux x86_64 CLI,
extension and shared library. These were copied from the original native build,
not rebuilt from this snapshot. No automatic extension loading by ForgeLM.
Do not run the legacy offline collector against a write-time indexed lake.

From the checkout root in WSL, with the matching static CLI available:

    sha256sum -c vendor/ducklake/runtime.sha256
    python3 lake/smoke.py
    python3 vendor/ducklake/examples/managed_objects/file_path.py vendor/ducklake/runtime/duckdb
    python3 vendor/ducklake/tools/managed_objects/test_online.py vendor/ducklake/runtime/duckdb
    python3 vendor/ducklake/tools/managed_objects/test_pages.py vendor/ducklake/runtime/duckdb

The smoke test uses temporary synthetic data only. lake/schema.sql targets a
fresh catalog attached as lake, never an existing production catalog.
