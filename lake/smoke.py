"""Run against the local DuckLake-enabled Linux CLI in a disposable directory."""
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
cli = root.parent / "vendor/ducklake/runtime/duckdb"
attach = "LOAD ducklake; ATTACH 'ducklake:catalog.db' AS lake (DATA_PATH 'data');"

def run(work, sql):
    return subprocess.check_output(
        [cli, "-init", "/dev/null", "-batch", "-bail", "-noheader", "-csv"],
        input=attach + "\n" + sql + "\n", cwd=work, text=True,
    ).strip()


def main():
    with tempfile.TemporaryDirectory() as work:
        Path(work, "part.bin").write_bytes(b"sample")
        run(work, "BEGIN;\n" + (root / "schema.sql").read_text() + """
        INSERT INTO lake.datasets VALUES ('d','demo',NULL,NULL,NULL,false,now());
        INSERT INTO lake.dataset_versions
            (id,dataset_id,version,kind,scope,state,schema_spec,sources,params,created_at)
        VALUES ('d1','d',1,'raw','global','ready','{}',[],'{}',now());
        INSERT INTO lake.dataset_files VALUES
            ('f1','d1','source','part.bin',0,'default',NULL,ducklake_file_import('lake','part.bin'));
        INSERT INTO lake.models VALUES ('m','demo',NULL,NULL,NULL,false,now());
        INSERT INTO lake.model_versions
            (id,model_id,version,kind,scope,state,parent_ids,capabilities,config,
             is_best,is_candidate,is_official,created_at)
        VALUES ('m1','m',1,'weights','global','ready',[],[],'{}',false,false,false,now());
        INSERT INTO lake.model_files
        SELECT 'mf','m1','weight',path,0,payload FROM lake.dataset_files;
        INSERT INTO lake.code_sources VALUES ('c','demo',NULL,NULL,NULL,false,now());
        INSERT INTO lake.code_versions
            (id,source_id,version,kind,scope,state,manifest,created_at)
        VALUES ('c1','c',1,'source','global','ready','{}',now());
        INSERT INTO lake.code_files
        SELECT 'cf','c1','package',path,0,payload FROM lake.dataset_files;
        INSERT INTO lake.experiments
            (id,kind,outcome,inputs,outputs,parameters,environment,snapshots,
             summary,identity,created_at)
        VALUES ('e','train','success',
            [{'family':'D','version_id':'d1','role':'data','ordinal':0,'original_ref':NULL,'missing':false},
             {'family':'C','version_id':'c1','role':'code','ordinal':1,'original_ref':NULL,'missing':false}],
            [{'family':'M','version_id':'m1','role':'model','ordinal':0,'original_ref':NULL,'missing':false}],
            '{}','{}',[],'{}','train:1',now());
        INSERT INTO lake.experiment_files
        SELECT 'ef','e','report',path,0,payload FROM lake.dataset_files;
        COMMIT;
        """)
        result = run(work, """
        SELECT decode(ducklake_file_read_range('lake',m.payload,0,6)),
               ducklake_file_version(c.payload)=ducklake_file_version(d.payload),
               ducklake_file_version(m.payload)=ducklake_file_version(c.payload)
        FROM lake.experiments e JOIN lake.experiment_files r ON r.experiment_id=e.id AND ducklake_file_verify('lake',r.payload)
        JOIN lake.dataset_files d ON d.dataset_version_id=e.inputs[1].version_id
        JOIN lake.code_files c ON c.code_version_id=e.inputs[2].version_id
        JOIN lake.model_files m ON m.model_version_id=e.outputs[1].version_id;
        """)
        if result != "sample,true,true":
            raise RuntimeError(result)
        print("OK: 11 tables, D + C -> E -> M, shared FILE after restart")


if __name__ == "__main__":
    main()
