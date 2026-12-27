CREATE TABLE projects (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    workspace_uri TEXT NOT NULL,
    storage_policy TEXT NOT NULL CHECK (storage_policy IS NULL OR json_valid(storage_policy)),
    settings TEXT NOT NULL CHECK (settings IS NULL OR json_valid(settings)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (workspace_uri)
) STRICT;

CREATE TABLE bindings (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id),
    family TEXT NOT NULL CHECK (family IN ('D', 'M', 'C')),
    version_id TEXT NOT NULL,
    purpose TEXT NOT NULL,
    alias TEXT,
    config TEXT NOT NULL CHECK (config IS NULL OR json_valid(config)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (project_id, family, version_id, purpose)
) STRICT;

CREATE TABLE definitions (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT REFERENCES projects(id),
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    current_revision_id TEXT REFERENCES revisions(id),
    draft_revision_id TEXT REFERENCES revisions(id),
    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (id, current_revision_id) REFERENCES revisions(definition_id, id),
    FOREIGN KEY (id, draft_revision_id) REFERENCES revisions(definition_id, id)
) STRICT;

CREATE TABLE revisions (
    id TEXT PRIMARY KEY NOT NULL,
    definition_id TEXT NOT NULL REFERENCES definitions(id),
    revision INTEGER NOT NULL,
    previous_id TEXT REFERENCES revisions(id),
    state TEXT NOT NULL,
    spec TEXT NOT NULL CHECK (spec IS NULL OR json_valid(spec)),
    digest TEXT NOT NULL,
    locked INTEGER NOT NULL CHECK (locked IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (definition_id, revision),
    UNIQUE (definition_id, id),
    FOREIGN KEY (definition_id, previous_id) REFERENCES revisions(definition_id, id),
    CHECK (previous_id IS NULL OR previous_id <> id)
) STRICT;

CREATE TABLE instances (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id),
    revision_id TEXT NOT NULL REFERENCES revisions(id),
    name TEXT NOT NULL,
    graph TEXT NOT NULL CHECK (graph IS NULL OR json_valid(graph)),
    digest TEXT NOT NULL,
    state TEXT NOT NULL,
    locked INTEGER NOT NULL CHECK (locked IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE runs (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT REFERENCES projects(id),
    kind TEXT NOT NULL,
    instance_id TEXT REFERENCES instances(id),
    revision_id TEXT REFERENCES revisions(id),
    parent_run_id TEXT REFERENCES runs(id),
    run_no INTEGER NOT NULL,
    state TEXT NOT NULL,
    config TEXT NOT NULL CHECK (config IS NULL OR json_valid(config)),
    progress TEXT NOT NULL CHECK (progress IS NULL OR json_valid(progress)),
    summary TEXT NOT NULL CHECK (summary IS NULL OR json_valid(summary)),
    error TEXT CHECK (error IS NULL OR json_valid(error)),
    started_at TEXT,
    ended_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE node_runs (
    id TEXT PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id),
    node_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    decision TEXT CHECK (decision IS NULL OR json_valid(decision)),
    config TEXT NOT NULL CHECK (config IS NULL OR json_valid(config)),
    inputs TEXT NOT NULL CHECK (inputs IS NULL OR json_valid(inputs)),
    outputs TEXT NOT NULL CHECK (outputs IS NULL OR json_valid(outputs)),
    error TEXT CHECK (error IS NULL OR json_valid(error)),
    started_at TEXT,
    ended_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (run_id, node_key)
) STRICT;

CREATE TABLE tasks (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT REFERENCES projects(id),
    run_id TEXT REFERENCES runs(id),
    node_run_id TEXT REFERENCES node_runs(id),
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    adapter_id TEXT,
    launcher_id TEXT,
    desired TEXT NOT NULL,
    observed TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    active_attempt_id TEXT REFERENCES attempts(id),
    progress REAL NOT NULL,
    phase TEXT,
    payload TEXT NOT NULL CHECK (payload IS NULL OR json_valid(payload)),
    result TEXT CHECK (result IS NULL OR json_valid(result)),
    error TEXT CHECK (error IS NULL OR json_valid(error)),
    started_at TEXT,
    ended_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (id, active_attempt_id) REFERENCES attempts(task_id, id)
) STRICT;

CREATE TABLE attempts (
    id TEXT PRIMARY KEY NOT NULL,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    attempt_no INTEGER NOT NULL,
    worker_id TEXT REFERENCES workers(id),
    state TEXT NOT NULL,
    runtime_handle TEXT,
    environment TEXT NOT NULL CHECK (environment IS NULL OR json_valid(environment)),
    resources TEXT NOT NULL CHECK (resources IS NULL OR json_valid(resources)),
    heartbeat_at TEXT,
    expires_at TEXT,
    started_at TEXT,
    ended_at TEXT,
    exit_code INTEGER,
    error TEXT CHECK (error IS NULL OR json_valid(error)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (task_id, attempt_no),
    UNIQUE (task_id, id)
) STRICT;

CREATE TABLE leases (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL,
    task_id TEXT REFERENCES tasks(id),
    attempt_id TEXT REFERENCES attempts(id),
    worker_id TEXT REFERENCES workers(id),
    installation_id TEXT REFERENCES installations(id),
    resource_key TEXT NOT NULL,
    allocation TEXT NOT NULL CHECK (allocation IS NULL OR json_valid(allocation)),
    state TEXT NOT NULL,
    expires_at TEXT,
    released_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE events (
    id TEXT PRIMARY KEY NOT NULL,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    attempt_id TEXT REFERENCES attempts(id),
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL CHECK (payload IS NULL OR json_valid(payload)),
    occurred_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (task_id, seq)
) STRICT;

CREATE TABLE outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    topic TEXT NOT NULL,
    aggregate_id TEXT NOT NULL,
    payload TEXT NOT NULL CHECK (payload IS NULL OR json_valid(payload)),
    published_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE workers (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    hostname TEXT NOT NULL,
    state TEXT NOT NULL,
    labels TEXT NOT NULL CHECK (labels IS NULL OR json_valid(labels)),
    resources TEXT NOT NULL CHECK (resources IS NULL OR json_valid(resources)),
    capabilities TEXT NOT NULL CHECK (capabilities IS NULL OR json_valid(capabilities)),
    heartbeat_at TEXT,
    token_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE environments (
    id TEXT PRIMARY KEY NOT NULL,
    worker_id TEXT NOT NULL REFERENCES workers(id),
    kind TEXT NOT NULL,
    config TEXT NOT NULL CHECK (config IS NULL OR json_valid(config)),
    credential_ref TEXT,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE worker_cache (
    id TEXT PRIMARY KEY NOT NULL,
    worker_id TEXT NOT NULL REFERENCES workers(id),
    project_id TEXT REFERENCES projects(id),
    family TEXT NOT NULL CHECK (family IN ('D', 'M', 'C')),
    version_id TEXT NOT NULL,
    role TEXT NOT NULL,
    part_no INTEGER NOT NULL,
    uri TEXT NOT NULL,
    digest TEXT NOT NULL,
    state TEXT NOT NULL,
    verified_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (worker_id, uri)
) STRICT;

CREATE TABLE maintenance (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IS NULL OR json_valid(scope)),
    state TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IS NULL OR json_valid(policy)),
    source_id TEXT,
    summary TEXT NOT NULL CHECK (summary IS NULL OR json_valid(summary)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE maintenance_items (
    id TEXT PRIMARY KEY NOT NULL,
    maintenance_id TEXT NOT NULL REFERENCES maintenance(id),
    kind TEXT NOT NULL,
    subject_id TEXT,
    path TEXT,
    size_bytes INTEGER,
    state TEXT NOT NULL,
    detail TEXT NOT NULL CHECK (detail IS NULL OR json_valid(detail)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE sessions (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id),
    model_version_id TEXT NOT NULL,
    state TEXT NOT NULL,
    settings TEXT NOT NULL CHECK (settings IS NULL OR json_valid(settings)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE requests (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL,
    session_id TEXT REFERENCES sessions(id),
    task_id TEXT REFERENCES tasks(id),
    attempt_id TEXT REFERENCES attempts(id),
    state TEXT NOT NULL,
    cancel_requested INTEGER NOT NULL CHECK (cancel_requested IN (0, 1)),
    payload TEXT NOT NULL CHECK (payload IS NULL OR json_valid(payload)),
    chunks TEXT CHECK (chunks IS NULL OR json_valid(chunks)),
    error TEXT CHECK (error IS NULL OR json_valid(error)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE feedback (
    id TEXT PRIMARY KEY NOT NULL,
    request_id TEXT NOT NULL REFERENCES requests(id),
    state TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IS NULL OR json_valid(decision)),
    target_version_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE gates (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id),
    subject_kind TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    gate_kind TEXT NOT NULL,
    rule_version TEXT NOT NULL,
    state TEXT NOT NULL,
    issues TEXT NOT NULL CHECK (issues IS NULL OR json_valid(issues)),
    waiver TEXT CHECK (waiver IS NULL OR json_valid(waiver)),
    inputs TEXT NOT NULL CHECK (inputs IS NULL OR json_valid(inputs)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE audit (
    id TEXT PRIMARY KEY NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    subject_kind TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    detail TEXT NOT NULL CHECK (detail IS NULL OR json_valid(detail)),
    occurred_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE deployments (
    id TEXT PRIMARY KEY NOT NULL,
    worker_id TEXT NOT NULL REFERENCES workers(id),
    code_version_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    desired TEXT NOT NULL,
    observed TEXT NOT NULL,
    generation INTEGER NOT NULL,
    settings TEXT NOT NULL CHECK (settings IS NULL OR json_valid(settings)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE installations (
    id TEXT PRIMARY KEY NOT NULL,
    deployment_id TEXT NOT NULL REFERENCES deployments(id),
    code_version_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    state TEXT NOT NULL,
    receipt TEXT NOT NULL CHECK (receipt IS NULL OR json_valid(receipt)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (deployment_id, generation)
) STRICT;

CREATE TABLE operations (
    id TEXT PRIMARY KEY NOT NULL,
    plan_id TEXT NOT NULL REFERENCES maintenance(id),
    idempotency_key TEXT NOT NULL,
    action TEXT NOT NULL,
    state TEXT NOT NULL,
    spec TEXT NOT NULL CHECK (spec IS NULL OR json_valid(spec)),
    results TEXT NOT NULL CHECK (results IS NULL OR json_valid(results)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (idempotency_key)
) STRICT;

CREATE TABLE operation_items (
    id TEXT PRIMARY KEY NOT NULL,
    operation_id TEXT NOT NULL REFERENCES operations(id),
    deployment_id TEXT NOT NULL REFERENCES deployments(id),
    task_id TEXT REFERENCES tasks(id),
    generation INTEGER NOT NULL,
    state TEXT NOT NULL,
    result TEXT NOT NULL CHECK (result IS NULL OR json_valid(result)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE extensions (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL,
    external_key TEXT NOT NULL,
    code_version_id TEXT NOT NULL,
    protocol TEXT NOT NULL,
    entrypoint TEXT,
    components TEXT NOT NULL CHECK (components IS NULL OR json_valid(components)),
    config_schema TEXT NOT NULL CHECK (config_schema IS NULL OR json_valid(config_schema)),
    capabilities TEXT NOT NULL CHECK (capabilities IS NULL OR json_valid(capabilities)),
    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
    trusted INTEGER NOT NULL CHECK (trusted IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (kind, external_key, code_version_id)
) STRICT;

CREATE TABLE annotation_edits (
    id TEXT PRIMARY KEY NOT NULL,
    project_id TEXT REFERENCES projects(id),
    dataset_version_id TEXT NOT NULL,
    scheme_revision_id TEXT NOT NULL REFERENCES revisions(id),
    sample_key TEXT NOT NULL,
    label_key TEXT NOT NULL,
    seq INTEGER NOT NULL,
    action TEXT NOT NULL,
    value TEXT NOT NULL CHECK (value IS NULL OR json_valid(value)),
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (dataset_version_id, scheme_revision_id, sample_key, label_key, seq)
) STRICT;

CREATE INDEX idx_tasks ON tasks (observed, kind);

CREATE INDEX idx_leases ON leases (state, expires_at);

CREATE INDEX idx_outbox ON outbox (published_at);

CREATE INDEX idx_workers ON workers (state, heartbeat_at);

CREATE INDEX idx_maintenance_items ON maintenance_items (maintenance_id, state);

CREATE INDEX idx_gates ON gates (subject_kind, subject_id, rule_version);

CREATE INDEX idx_audit ON audit (subject_kind, subject_id, occurred_at);

CREATE INDEX idx_operation_items ON operation_items (operation_id, deployment_id);

CREATE INDEX idx_bindings ON bindings (family, version_id);

CREATE INDEX idx_worker_cache ON worker_cache (family, version_id);

CREATE INDEX idx_tasks_node_run_id ON tasks (node_run_id);

CREATE INDEX idx_attempts_task_id ON attempts (task_id);

CREATE INDEX idx_attempts_worker_id ON attempts (worker_id);

CREATE INDEX idx_leases_task_id ON leases (task_id);

CREATE INDEX idx_leases_worker_id ON leases (worker_id);

CREATE INDEX idx_events_task_id ON events (task_id);

CREATE INDEX idx_environments_worker_id ON environments (worker_id);

CREATE INDEX idx_worker_cache_worker_id ON worker_cache (worker_id);

CREATE INDEX idx_sessions_model_version_id ON sessions (model_version_id);

CREATE INDEX idx_requests_task_id ON requests (task_id);

CREATE INDEX idx_feedback_target_version_id ON feedback (target_version_id);

CREATE INDEX idx_deployments_worker_id ON deployments (worker_id);

CREATE INDEX idx_deployments_code_version_id ON deployments (code_version_id);

CREATE INDEX idx_installations_code_version_id ON installations (code_version_id);

CREATE INDEX idx_operation_items_task_id ON operation_items (task_id);

CREATE INDEX idx_extensions_code_version_id ON extensions (code_version_id);

CREATE INDEX idx_annotation_edits_dataset_version_id ON annotation_edits (dataset_version_id);

CREATE TRIGGER protect_revisions_update BEFORE UPDATE ON revisions WHEN OLD.locked = 1
BEGIN
    SELECT RAISE(ABORT, 'immutable revisions');
END;

CREATE TRIGGER protect_revisions_delete BEFORE DELETE ON revisions WHEN OLD.locked = 1
BEGIN
    SELECT RAISE(ABORT, 'immutable revisions');
END;

CREATE TRIGGER protect_audit_update BEFORE UPDATE ON audit
BEGIN
    SELECT RAISE(ABORT, 'immutable audit');
END;

CREATE TRIGGER protect_audit_delete BEFORE DELETE ON audit
BEGIN
    SELECT RAISE(ABORT, 'immutable audit');
END;
