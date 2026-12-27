import { useState, type FormEvent, type ReactNode } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Boxes,
  Braces,
  Database,
  FlaskConical,
  Layers,
  ListChecks,
  Plus,
  Server,
  Workflow,
} from "lucide-react";
import "./v2.css";

type Row = Record<string, any>;
type Catalog = { items: Row[]; versions: Row[] };
const sections = [
  ["D", "数据集", Database],
  ["M", "模型", Boxes],
  ["C", "代码", Braces],
  ["E", "实验", FlaskConical],
  ["P", "项目", Layers],
  ["W", "工作流", Workflow],
  ["T", "任务", ListChecks],
  ["S", "Worker", Server],
] as const;
const field = (v: unknown) =>
  typeof v === "object" ? JSON.stringify(v) : String(v ?? "—");
const time = (stamp: string) =>
  new Date(stamp).toLocaleString("zh-CN", { hour12: false });
export async function request(path: string, data?: unknown, method?: string) {
  const form = data instanceof FormData;
  const r = await fetch("/api/" + path, {
    method: method ?? (data === undefined ? "GET" : "POST"),
    headers:
      form || data === undefined ? {} : { "Content-Type": "application/json" },
    body: form ? data : JSON.stringify(data),
  });
  const result = await r.json();
  if (!r.ok) throw new Error(field(result.detail ?? result));
  return result;
}
function useList<T = Row[]>(path: string, refresh = false) {
  return useQuery<T>({
    queryKey: ["v2", path],
    queryFn: () => request(path),
    enabled: !!path,
    refetchInterval: refresh ? 3000 : false,
  });
}
async function wait(submission: Row) {
  for (;;) {
    const row = await request("tasks/" + submission.task_id);
    if (row.observed === "succeeded") return row.result;
    if (["failed", "cancelled", "lost"].includes(row.observed))
      throw new Error(row.error?.message ?? row.observed);
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
}
function Table({ headers, rows }: { headers: string[]; rows: ReactNode[][] }) {
  if (!rows.length) return <p className="v-empty">暂无记录</p>;
  return (
    <div className="v-scroll">
      <table>
        <thead>
          <tr>
            {headers.map((h, i) => (
              <th key={i}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function V2() {
  const qc = useQueryClient();
  const [tab, setTab] = useState("D");
  const [project, setProject] = useState("");
  const [selection, select] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [upload, setUpload] = useState(false);
  const [preview, setPreview] = useState<Row>();
  const [sql, setSql] = useState("SELECT * FROM dataset");
  const [filter, setFilter] = useState("");
  const [inspect, setInspect] = useState<Row>();
  const asset = ["D", "M", "C"].includes(tab);
  const catalog = useList<Catalog>(asset ? "catalog/" + tab : "");
  const projects = useList("projects");
  const workers = useList("workers", true);
  const bindings = useList(project ? "projects/" + project + "/bindings" : "");
  const list = useList(
    tab === "E" ? "experiments" : tab === "T" ? "tasks" : "",
    tab === "T",
  );
  const versions = catalog.data?.versions ?? [];
  const parent = ({ D: "dataset_id", M: "model_id", C: "source_id" } as Row)[
    tab
  ];
  const roots = catalog.data?.items ?? [];
  const selected = versions.find((v) => v.id === selection);
  const detail = useList<Row>(
    selected ? "catalog/" + tab + "/" + selection : "",
  );
  const linked = bindings.data?.find(
    (b) => b.version_id === selection && b.family === tab,
  );
  const [graph, setGraph] = useState("");
  const queryError = [catalog, projects, bindings, workers, list, detail].find(
    (q) => q.error,
  )?.error;
  async function act(fn: () => Promise<string>) {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      setMessage(await fn());
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      void qc.invalidateQueries({ queryKey: ["v2"] });
    }
  }
  function change(id: string) {
    select(id);
    setPreview(undefined);
    setInspect(undefined);
    setMessage("");
    setError("");
  }
  function form(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    return new FormData(e.currentTarget);
  }
  function page(offset: number) {
    void act(async () => {
      const res = await wait(
        await request("dataset-versions/" + selection + "/preview", {
          sql,
          offset,
          limit: 30,
        }),
      );
      setPreview(res);
      return "";
    });
  }
  return (
    <div className="v2">
      <aside>
        <div className="v-brand">
          <Layers /> ForgeLM <small>2.0</small>
        </div>
        {sections.map(([key, title, Icon], i) => (
          <div key={key}>
            {(i === 0 || i === 4) && (
              <h4>{i === 0 ? "全局资产" : "运行管理"}</h4>
            )}
            <button
              disabled={busy}
              className={tab === key ? "current" : ""}
              onClick={() => {
                change("");
                setTab(key);
                setFilter("");
                setUpload(false);
              }}
            >
              <Icon size={18} />
              {title}
            </button>
          </div>
        ))}
        <footer>
          {workers.data?.some((w) => w.state === "online")
            ? "● 本机 Worker 在线"
            : "Worker 未连接"}
        </footer>
      </aside>
      <main>
        <header>
          <h1>{sections.find((s) => s[0] === tab)?.[1]}</h1>
          <select
            aria-label="当前项目"
            value={project}
            onChange={(e) => setProject(e.target.value)}
          >
            <option value="">选择项目</option>
            {projects.data?.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
          {asset && (
            <button className="accent" onClick={() => setUpload(!upload)}>
              <Plus size={16} />
              导入
            </button>
          )}
        </header>
        {busy && <p role="status">正在处理…</p>}
        {message && <p role="status">{message}</p>}
        {(error || queryError) && (
          <p role="alert">{error || queryError?.message}</p>
        )}
        {asset && upload && (
          <form
            onSubmit={(e) => {
              const data = form(e);
              data.set("family", tab);
              void act(async () => {
                const r = await wait(await request("imports", data));
                change(r.outputs[0].version_id);
                setUpload(false);
                return "已导入";
              });
            }}
          >
            <input required name="name" placeholder="名称" />
            <select name="kind">
              {(
                {
                  D: ["raw", "supervised", "validation"],
                  M: ["weights", "tokenizer", "model"],
                  C: ["source", "plugin", "suite"],
                }[tab] ?? []
              ).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
            <select name="owner_id">
              <option value="">新建身份</option>
              {roots.map((r) => (
                <option key={r.id} value={r.id}>
                  追加版本 · {r.name}
                </option>
              ))}
            </select>
            <input type="file" required multiple name="files" />
            <button disabled={busy}>开始导入</button>
          </form>
        )}
        {asset && (
          <section>
            <div className="v-line">
              <h2>
                {roots.length} 项资产 · {versions.length} 个版本
              </h2>
              <input
                placeholder="按名称筛选"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
            </div>
            <Table
              headers={["名称", "版本", "类型", "状态", "创建时间"]}
              rows={versions.flatMap((v) => {
                const item = roots.find((r) => r.id === v[parent]);
                if (!item?.name.toLowerCase().includes(filter.toLowerCase()))
                  return [];
                return [
                  [
                    <button
                      className={selection === v.id ? "current" : "link"}
                      disabled={busy}
                      onClick={() => change(v.id)}
                    >
                      {item.name}
                    </button>,
                    "v" +
                      v.version +
                      (item.default_version_id === v.id ? " · 默认" : ""),
                    v.kind,
                    v.state,
                    time(v.created_at),
                  ],
                ];
              })}
            />
          </section>
        )}
        {selected && (
          <section>
            <div className="v-line">
              <h2>版本 v{selected.version}</h2>
              <code>{selection}</code>
              <button
                disabled={busy || !project}
                onClick={() =>
                  void act(async () => {
                    const path = "projects/" + project + "/bindings";
                    if (linked)
                      await request(
                        path + "/" + linked.id,
                        undefined,
                        "DELETE",
                      );
                    else
                      await request(path, {
                        family: tab,
                        version_id: selection,
                        purpose: "use",
                      });
                    return linked ? "已解绑" : "已绑定项目";
                  })
                }
              >
                {linked ? "解除绑定" : "绑定当前项目"}
              </button>
            </div>
            <Table
              headers={["文件", "角色", "FILE 版本"]}
              rows={(detail.data?.files ?? []).map((f: Row) => [
                f.path,
                f.role,
                f.file_version,
              ])}
            />
            {tab === "D" && (
              <>
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    page(0);
                  }}
                >
                  <input
                    aria-label="只读 SQL"
                    value={sql}
                    onChange={(e) => setSql(e.target.value)}
                  />
                  <button disabled={busy}>预览</button>
                </form>
                {preview && (
                  <>
                    <Table
                      headers={preview.columns.map((c: Row) => c.name)}
                      rows={preview.rows.map((r: unknown[]) => r.map(field))}
                    />
                    <div className="v-line">
                      共 {preview.total_rows} 行
                      <button
                        disabled={busy || !preview.offset}
                        onClick={() => page(preview.offset - 30)}
                      >
                        上一页
                      </button>
                      <button
                        disabled={busy || !preview.has_more}
                        onClick={() => page(preview.offset + 30)}
                      >
                        下一页
                      </button>
                    </div>
                  </>
                )}
                <div className="v-line">
                  {[false, true].map((all) => (
                    <button
                      className="danger"
                      key={String(all)}
                      disabled={busy}
                      onClick={() => {
                        if (
                          confirm(
                            all
                              ? "确认删除整个数据集及全部版本？"
                              : "确认删除当前版本？",
                          )
                        )
                          void act(async () => {
                            await request(
                              all
                                ? "datasets/" + selected.dataset_id
                                : "dataset-versions/" + selection,
                              undefined,
                              "DELETE",
                            );
                            change("");
                            return "已删除";
                          });
                      }}
                    >
                      {all ? "删除整个数据集" : "删除当前版本"}
                    </button>
                  ))}
                </div>
              </>
            )}
            {tab === "C" && (
              <form
                onSubmit={(e) => {
                  const data = form(e);
                  if (!confirm("允许此版本的 Python 代码以本机用户权限运行？"))
                    return;
                  void act(async () => {
                    await request("extensions", {
                      code_version_id: selection,
                      name: selection,
                      entrypoint: data.get("entrypoint"),
                      trusted: true,
                      capabilities: String(data.get("capabilities")).split(","),
                    });
                    return "已注册执行器";
                  });
                }}
              >
                <input
                  name="entrypoint"
                  placeholder="入口文件，如 train.py"
                  required
                />
                <input name="capabilities" defaultValue="train,evaluate" />
                <button disabled={busy}>信任并注册</button>
              </form>
            )}
            <details>
              <summary>版本属性</summary>
              <pre>{JSON.stringify(selected, null, 2)}</pre>
            </details>
          </section>
        )}
        {tab === "P" && (
          <section>
            <form
              onSubmit={(e) => {
                const data = form(e);
                void act(async () => {
                  const p = await request("projects", Object.fromEntries(data));
                  setProject(p.id);
                  return "项目已创建";
                });
              }}
            >
              <input name="name" placeholder="项目名称" required />
              <input name="workspace_uri" placeholder="工作区 URI" required />
              <button disabled={busy}>创建项目</button>
            </form>
            <Table
              headers={["项目", "工作区"]}
              rows={(projects.data ?? []).map((p) => [
                <button onClick={() => setProject(p.id)}>{p.name}</button>,
                p.workspace_uri,
              ])}
            />
            {project && (
              <>
                <h2>项目绑定</h2>
                <Table
                  headers={["类别", "版本", "用途"]}
                  rows={(bindings.data ?? []).map((b) => [
                    b.family,
                    b.version_id,
                    b.purpose,
                  ])}
                />
              </>
            )}
          </section>
        )}
        {tab === "W" && (
          <section>
            <h2>新建工作流实例</h2>
            <form
              onSubmit={(e) => {
                const name = String(form(e).get("name"));
                void act(async () => {
                  const spec = JSON.parse(graph);
                  const def = await request("definitions", {
                    project_id: project,
                    name,
                    kind: "workflow",
                  });
                  const rev = await request(
                    "definitions/" + def.id + "/revisions",
                    { spec },
                  );
                  const instance = await request("instances", {
                    project_id: project,
                    name,
                    revision_id: rev.id,
                  });
                  const run = await request(
                    "instances/" + instance.id + "/runs",
                    {},
                  );
                  return "已提交运行 " + run.run_id;
                });
              }}
            >
              <input name="name" placeholder="流程名称" required />
              <textarea
                required
                value={graph}
                onChange={(e) => setGraph(e.target.value)}
                placeholder='{"nodes": […]}'
              />
              <button disabled={!project || busy}>冻结修订并运行</button>
            </form>
          </section>
        )}
        {tab === "S" && (
          <section>
            <Table
              headers={["名称", "主机", "状态", "心跳"]}
              rows={(workers.data ?? []).map((w) => [
                w.name,
                w.hostname,
                w.state,
                time(w.heartbeat_at),
              ])}
            />
          </section>
        )}
        {(tab === "E" || tab === "T") && (
          <section>
            <Table
              headers={["类型", "状态", "时间", "操作"]}
              rows={(list.data ?? []).map((row) => [
                row.kind,
                row.observed ?? row.outcome,
                time(row.created_at),
                <button
                  onClick={() =>
                    void act(async () => {
                      setInspect(
                        await request(
                          (tab === "E" ? "experiments/" : "tasks/") + row.id,
                        ),
                      );
                      return "";
                    })
                  }
                >
                  详情
                </button>,
              ])}
            />
            {inspect && <pre>{JSON.stringify(inspect, null, 2)}</pre>}
          </section>
        )}
      </main>
    </div>
  );
}
