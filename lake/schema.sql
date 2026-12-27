-- V2 bootstrap for an empty managed DuckLake attached as lake.
CREATE TABLE lake.datasets (
    "id" VARCHAR NOT NULL,
    "name" VARCHAR NOT NULL,
    "description" VARCHAR,
    "origin_project_id" VARCHAR,
    "default_version_id" VARCHAR,
    "archived" BOOLEAN NOT NULL,
    "created_at" TIMESTAMPTZ NOT NULL
);

CREATE TABLE lake.dataset_versions (
    "id" VARCHAR NOT NULL,
    "dataset_id" VARCHAR NOT NULL,
    "version" BIGINT NOT NULL,
    "label" VARCHAR,
    "kind" VARCHAR NOT NULL,
    "scope" VARCHAR NOT NULL,
    "state" VARCHAR NOT NULL,
    "schema_spec" JSON NOT NULL,
    "row_count" BIGINT,
    "token_count" BIGINT,
    "sources" STRUCT(dataset_version_id VARCHAR, ordinal BIGINT, weight DOUBLE, selection JSON)[] NOT NULL,
    "tokenizer_version_id" VARCHAR,
    "template_revision_id" VARCHAR,
    "encoding_key" VARCHAR,
    "seq_len" BIGINT,
    "seed" BIGINT,
    "params" JSON NOT NULL,
    "digest" VARCHAR,
    "producer_id" VARCHAR,
    "created_at" TIMESTAMPTZ NOT NULL
);

CREATE TABLE lake.dataset_files (
    "id" VARCHAR NOT NULL,
    "dataset_version_id" VARCHAR NOT NULL,
    "role" VARCHAR NOT NULL,
    "path" VARCHAR NOT NULL,
    "ordinal" BIGINT NOT NULL,
    "split" VARCHAR,
    "row_count" BIGINT,
    "payload" FILE NOT NULL
);

CREATE TABLE lake.models (
    "id" VARCHAR NOT NULL,
    "name" VARCHAR NOT NULL,
    "description" VARCHAR,
    "origin_project_id" VARCHAR,
    "default_version_id" VARCHAR,
    "archived" BOOLEAN NOT NULL,
    "created_at" TIMESTAMPTZ NOT NULL
);

CREATE TABLE lake.model_versions (
    "id" VARCHAR NOT NULL,
    "model_id" VARCHAR NOT NULL,
    "version" BIGINT NOT NULL,
    "label" VARCHAR,
    "kind" VARCHAR NOT NULL,
    "scope" VARCHAR NOT NULL,
    "state" VARCHAR NOT NULL,
    "parent_ids" VARCHAR[] NOT NULL,
    "tokenizer_version_id" VARCHAR,
    "weight_version_id" VARCHAR,
    "architecture" VARCHAR,
    "parameter_count" BIGINT,
    "precision" VARCHAR,
    "step" BIGINT,
    "capabilities" VARCHAR[] NOT NULL,
    "config" JSON NOT NULL,
    "digest" VARCHAR,
    "producer_id" VARCHAR,
    "is_best" BOOLEAN NOT NULL,
    "is_candidate" BOOLEAN NOT NULL,
    "is_official" BOOLEAN NOT NULL,
    "created_at" TIMESTAMPTZ NOT NULL
);

CREATE TABLE lake.code_sources (
    "id" VARCHAR NOT NULL,
    "name" VARCHAR NOT NULL,
    "description" VARCHAR,
    "origin_project_id" VARCHAR,
    "default_version_id" VARCHAR,
    "archived" BOOLEAN NOT NULL,
    "created_at" TIMESTAMPTZ NOT NULL
);

CREATE TABLE lake.code_versions (
    "id" VARCHAR NOT NULL,
    "source_id" VARCHAR NOT NULL,
    "version" BIGINT NOT NULL,
    "label" VARCHAR,
    "kind" VARCHAR NOT NULL,
    "scope" VARCHAR NOT NULL,
    "state" VARCHAR NOT NULL,
    "repository" VARCHAR,
    "commit_ref" VARCHAR,
    "entrypoint" VARCHAR,
    "protocol" VARCHAR,
    "manifest" JSON NOT NULL,
    "digest" VARCHAR,
    "producer_id" VARCHAR,
    "created_at" TIMESTAMPTZ NOT NULL
);

CREATE TABLE lake.experiments (
    "id" VARCHAR NOT NULL,
    "kind" VARCHAR NOT NULL,
    "project_id" VARCHAR,
    "run_id" VARCHAR,
    "node_run_id" VARCHAR,
    "task_id" VARCHAR,
    "attempt_id" VARCHAR,
    "parent_id" VARCHAR,
    "outcome" VARCHAR NOT NULL,
    "started_at" TIMESTAMPTZ,
    "ended_at" TIMESTAMPTZ,
    "inputs" STRUCT(family VARCHAR, version_id VARCHAR, role VARCHAR, ordinal BIGINT, original_ref JSON, missing BOOLEAN)[] NOT NULL,
    "outputs" STRUCT(family VARCHAR, version_id VARCHAR, role VARCHAR, ordinal BIGINT, original_ref JSON, missing BOOLEAN)[] NOT NULL,
    "parameters" JSON NOT NULL,
    "environment" JSON NOT NULL,
    "snapshots" STRUCT(id VARCHAR, attempt_id VARCHAR, phase VARCHAR, digest VARCHAR, body JSON)[] NOT NULL,
    "summary" JSON NOT NULL,
    "detail_relation" VARCHAR,
    "identity" VARCHAR NOT NULL,
    "digest" VARCHAR,
    "created_at" TIMESTAMPTZ NOT NULL
);

CREATE TABLE lake.model_files (
    "id" VARCHAR NOT NULL,
    "model_version_id" VARCHAR NOT NULL,
    "role" VARCHAR NOT NULL,
    "path" VARCHAR NOT NULL,
    "ordinal" BIGINT NOT NULL,
    "payload" FILE NOT NULL
);

CREATE TABLE lake.code_files (
    "id" VARCHAR NOT NULL,
    "code_version_id" VARCHAR NOT NULL,
    "role" VARCHAR NOT NULL,
    "path" VARCHAR NOT NULL,
    "ordinal" BIGINT NOT NULL,
    "payload" FILE NOT NULL
);

CREATE TABLE lake.experiment_files (
    "id" VARCHAR NOT NULL,
    "experiment_id" VARCHAR NOT NULL,
    "role" VARCHAR NOT NULL,
    "path" VARCHAR NOT NULL,
    "ordinal" BIGINT NOT NULL,
    "payload" FILE NOT NULL
);
