-- Run in an empty scratch directory with the DuckLake-enabled CLI.
LOAD ducklake;
ATTACH 'ducklake:training.db' AS dl (METADATA_CATALOG 'meta', DATA_INLINING_ROW_LIMIT 0);
CREATE TABLE dl.samples(id INTEGER, prompt VARCHAR, video FILE, conversation CONTENT);
COPY (SELECT 'original bytes' AS payload) TO 'v1.bin' (FORMAT CSV, HEADER false);
COPY (SELECT 'replacement bytes' AS payload) TO 'v2.bin' (FORMAT CSV, HEADER false);

INSERT INTO dl.samples VALUES (1, 'describe', ducklake_file_import('dl', 'v1.bin'), NULL);
SET VARIABLE first_snapshot = (SELECT id FROM ducklake_current_snapshot('dl'));
UPDATE dl.samples SET conversation = [{'txt':prompt, 'media':NULL}, {'txt':NULL, 'media':video}],
    video = ducklake_file_replace('dl', 'v2.bin', video);

SELECT typeof(video) AS media_type, ducklake_file_version(video) AS version,
       ducklake_file_object_id('dl', video) = ducklake_file_object_id('dl', conversation[2].media) AS same_object
FROM dl.samples;
SELECT prompt, decode(ducklake_file_read_range('dl', video, 0, 11)) AS current_bytes,
       decode(ducklake_file_read_range('dl', conversation[2].media, 0, 8)) AS previous_bytes
FROM dl.samples;
DELETE FROM dl.samples;
SELECT count(*) AS rows_after_delete FROM dl.samples;
SELECT decode(ducklake_file_read_range('dl', video, 0, 8)) AS historical_bytes
FROM dl.samples AT (VERSION => getvariable('first_snapshot'));
SELECT object_id, version, size_bytes, begin_snapshot FROM meta.ducklake_object_version ORDER BY begin_snapshot;
