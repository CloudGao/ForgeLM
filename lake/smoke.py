"""Run against the local DuckLake-enabled Linux CLI in a disposable directory."""
from pathlib import Path
import subprocess
import tempfile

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
            (id,dataset_id,version,kind,scope,state,schema_spec,sources,params,files,created_at)
        VALUES ('d1','d',1,'raw','global','ready','{}',[],'{}',
            [{'role':'source','path':'part.bin','ordinal':0,
              'payload':ducklake_file_import('lake','part.bin')}],now());
        INSERT INTO lake.models VALUES ('m','demo',NULL,NULL,NULL,false,now());
        INSERT INTO lake.model_versions
            (id,model_id,version,kind,scope,state,parent_ids,capabilities,config,
             weights,files,is_best,is_candidate,is_official,created_at)
        SELECT 'm1','m',1,'weights','global','ready',[],[],'{}',
               files,[],false,false,false,now() FROM lake.dataset_versions;
        INSERT INTO lake.code_sources VALUES ('c','demo',NULL,NULL,NULL,false,now());
        INSERT INTO lake.code_versions
            (id,source_id,version,kind,scope,state,package,manifest,created_at)
        SELECT 'c1','c',1,'source','global','ready',files[1].payload,'{}',now()
        FROM lake.dataset_versions;
        INSERT INTO lake.experiments
            (id,kind,outcome,inputs,outputs,parameters,environment,snapshots,
             summary,reports,identity,created_at)
        VALUES ('e','train','success',
            [{'family':'D','version_id':'d1','role':'data','ordinal':0,'original_ref':NULL,'missing':false},
             {'family':'C','version_id':'c1','role':'code','ordinal':1,'original_ref':NULL,'missing':false}],
            [{'family':'M','version_id':'m1','role':'model','ordinal':0,'original_ref':NULL,'missing':false}],
            '{}','{}',[],'{}',[],'train:1',now());
        COMMIT;
        """)
        result = run(work, """
        SELECT decode(ducklake_file_read_range('lake',m.weights[1].payload,0,6)),
               ducklake_file_version(c.package)=ducklake_file_version(d.files[1].payload),
               ducklake_file_version(m.weights[1].payload)=ducklake_file_version(c.package)
        FROM lake.experiments e
        JOIN lake.dataset_versions d ON d.id=e.inputs[1].version_id
        JOIN lake.code_versions c ON c.id=e.inputs[2].version_id
        JOIN lake.model_versions m ON m.id=e.outputs[1].version_id;
        """)
        if result != "sample,true,true":
            raise RuntimeError(result)
        print("OK: 7 tables, D + C -> E -> M, shared FILE after restart")


if __name__ == "__main__":
    main()
