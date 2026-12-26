-- Run once with the old write-indexed metadata schema on the search path.
-- Stop managed writes for the upgrade. No data files or object bytes are opened.
BEGIN;
ALTER TABLE ducklake_object_retired ADD COLUMN next_page BIGINT DEFAULT 0;
CREATE TABLE ducklake_object_refs_paged (
    fid BIGINT, version UUID, n BIGINT, page_key HUGEINT NOT NULL, PRIMARY KEY(fid,version)
);
INSERT INTO ducklake_object_refs_paged
SELECT fid,version,n,(fid::HUGEINT << 64) + ((row_number() OVER (PARTITION BY fid) - 1) // 128)
FROM ducklake_object_refs;
SELECT CASE WHEN (SELECT count(*) FROM ducklake_object_refs_paged) <>
                 (SELECT count(*) FROM ducklake_object_refs)
            THEN error('Reference count mismatch') ELSE true END;
DROP TABLE ducklake_object_refs;
ALTER TABLE ducklake_object_refs_paged RENAME TO ducklake_object_refs;
CREATE INDEX ducklake_object_by_page ON ducklake_object_refs(page_key);
COMMIT;
