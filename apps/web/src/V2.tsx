import { useState, type FormEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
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

import {
  type Row,
  field,
  time,
  Table,
  useList,
  wait,
  request,
} from "./v2Common";
import { NodeBuilder } from "./v2Builder";
import { Labels, Playground, LocalPrograms, RunList, Trace } from "./v2Panels";
type Catalog = { items: Row[]; versions: Row[]; next_cursor?: string | null };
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
  const [pages, setPages] = useState<string[]>([]);
  const params = new URLSearchParams();
  if (filter) params.set("q", filter);
  if (pages.length) params.set("cursor", pages[pages.length - 1]);
  const catalog = useList<Catalog>(
    asset ? "catalog/" + tab + (params.size ? "?" + params : "") : "",
  );
  const next = catalog.data?.next_cursor;
  const projects = useList("projects");
  const workers = useList("workers", true);
  const bindings = useList(
    project
      ? "projects/" +
          project +
          "/bindings" +
          (tab === "W" ? "?include_asset=true" : "")
      : "",
  );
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
      const job = await request("dataset-versions/" + selection + "/preview", {
        sql,
        offset,
        limit: 30,
      });
      setPreview({ ...(await wait(job)), task_id: job.task_id });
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
                setPages([]);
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
        {tab === "C" && upload && (
          <form
            onSubmit={(e) => {
              const data = form(e);
              void act(async () => {
                const result = await wait(
                  await request("imports/git", Object.fromEntries(data)),
                );
                change(result.outputs[0].version_id);
                setUpload(false);
                return "已导入指定提交";
              });
            }}
          >
            <input required name="name" placeholder="代码名称" />
            <input required name="directory" placeholder="本机 Git 仓库目录" />
            <input
              required
              name="revision"
              defaultValue="HEAD"
              aria-label="Git 修订"
            />
            <button disabled={busy}>按提交导入</button>
          </form>
        )}
        {asset && upload && (
          <form
            onSubmit={(e) => {
              const data = form(e);
              data.set("family", tab);
              void act(async () => {
                const r = await wait(await request("imports", data));
                setPages([]);
                setFilter("");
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
              <option value="">新建身份（追加版本请先筛选到目标所在页）</option>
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
                第 {pages.length + 1} 页 · 本页 {roots.length} 项资产 ·{" "}
                {versions.length} 个版本
              </h2>
              <input
                placeholder="按名称筛选"
                value={filter}
                maxLength={256}
                disabled={busy}
                onChange={(e) => {
                  change("");
                  setPages([]);
                  setFilter(e.target.value);
                }}
              />
              <button
                disabled={busy || !pages.length}
                onClick={() => {
                  change("");
                  setPages(pages.slice(0, -1));
                }}
              >
                上一页
              </button>
              <button
                disabled={busy || !next}
                onClick={() => {
                  if (next) {
                    change("");
                    setPages([...pages, next]);
                  }
                }}
              >
                下一页
              </button>
            </div>
            <Table
              headers={["名称", "版本", "类型", "状态", "创建时间"]}
              rows={versions.flatMap((v) => {
                const item = roots.find((r) => r.id === v[parent]);
                if (!item) return [];
                return [
                  [
                    <button
                      className={selection === v.id ? "current" : "link"}
                      disabled={busy}
                      onClick={() => change(v.id)}
                    >
                      {tab === "M" ? v.label || item.name : item.name}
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
              <h2>{tab === "M" && selected.label ? selected.label : "版本 v" + selected.version}</h2>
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
            <Trace key={selection} family={tab} version={selection} />
            {tab === "M" && linked && (
              <Playground
                key={project + selection}
                project={project}
                version={selection}
                bindings={bindings.data ?? []}
                busy={busy}
                act={act}
              />
            )}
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
                    {linked && preview.labelable && (
                      <Labels
                        key={project + selection + preview.task_id}
                        preview={preview}
                        project={project}
                        version={selection}
                        busy={busy}
                        act={act}
                      />
                    )}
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
              </>
            )}
            {tab === "M" && (
              <div className="v-line">
                <form
                  key={selection + (selected.label ?? "")}
                  onSubmit={(event) => {
                    event.preventDefault();
                    const label = String(new FormData(event.currentTarget).get("label")).trim();
                    void act(async () => {
                      await request("model-versions/" + selection + "/label", { label }, "PATCH");
                      return "已更新权重显示名";
                    });
                  }}
                >
                  <input aria-label="权重显示名" name="label" required maxLength={80}
                    defaultValue={selected.label ?? ""} placeholder="训练内容与进度" />
                  <button disabled={busy}>保存显示名</button>
                </form>
                {Object.entries({
                  is_best: "最佳",
                  is_candidate: "候选",
                  is_official: "正式",
                }).map(([key, title]) => (
                  <button
                    className={selected[key] ? "current" : ""}
                    key={key}
                    disabled={busy}
                    onClick={() =>
                      void act(async () => {
                        await request(
                          "model-versions/" + selection + "/flags",
                          { [key]: !selected[key] },
                          "PATCH",
                        );
                        return "已更新模型标记";
                      })
                    }
                  >
                    {selected[key] ? "取消" : "标记"}
                    {title}
                  </button>
                ))}
              </div>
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
                          ? "确认删除整个资产及全部版本？"
                          : "确认删除当前版本？",
                      )
                    )
                      void act(async () => {
                        await request(
                          all
                            ? (tab === "D"
                                ? "datasets/"
                                : tab === "M"
                                  ? "models/"
                                  : "code-sources/") + selected[parent]
                            : (tab === "D"
                                ? "dataset-versions/"
                                : tab === "M"
                                  ? "model-versions/"
                                  : "code-versions/") + selection,
                          undefined,
                          "DELETE",
                        );
                        change("");
                        if (versions.length === 1) setPages(pages.slice(0, -1));
                        return "已删除";
                      });
                  }}
                >
                  {all
                    ? tab === "D"
                      ? "删除整个数据集"
                      : "删除整个资产"
                    : "删除当前版本"}
                </button>
              ))}
            </div>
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
                <input name="capabilities" defaultValue="train,autotune,evaluate" />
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
              headers={["项目", "工作区", "操作"]}
              rows={(projects.data ?? []).map((p) => [
                <button onClick={() => setProject(p.id)}>{p.name}</button>,
                p.workspace_uri,
                <button
                  disabled={busy}
                  className="danger"
                  onClick={() => {
                    if (confirm("删除项目及其绑定？全局资产会保留。"))
                      void act(async () => {
                        await request("projects/" + p.id, undefined, "DELETE");
                        if (project === p.id) setProject("");
                        return "已删除项目";
                      });
                  }}
                >
                  删除项目
                </button>,
              ])}
            />
            {project && (
              <>
                <h2>项目绑定</h2>
                <Table
                  headers={["类别", "版本", "用途", "操作"]}
                  rows={(bindings.data ?? []).map((b) => [
                    b.family,
                    b.version_id,
                    b.purpose,
                    <button
                      disabled={busy}
                      onClick={() =>
                        void act(async () => {
                          await request(
                            "projects/" + project + "/bindings/" + b.id,
                            undefined,
                            "DELETE",
                          );
                          return "已解除绑定";
                        })
                      }
                    >
                      解除绑定
                    </button>,
                  ])}
                />
              </>
            )}
          </section>
        )}
        {tab === "W" && (
          <section>
            <h2>新建工作流实例</h2>
            <NodeBuilder
              key={project}
              graph={graph}
              edit={setGraph}
              bindings={bindings.data ?? []}
            />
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
        {tab === "W" && project && (
          <RunList
            key={project}
            project={project}
            busy={busy}
            act={act}
            edit={setGraph}
          />
        )}
        {tab === "S" && <LocalPrograms busy={busy} act={act} />}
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
            {tab === "T" && inspect?.observed === "failed" && (
              <button
                disabled={busy}
                onClick={() =>
                  void act(async () => {
                    await request("tasks/" + inspect.id + "/retry", {});
                    setInspect(undefined);
                    return "已加入重试队列";
                  })
                }
              >
                重试任务
              </button>
            )}
            {tab === "T" &&
              ["running", "queued"].includes(inspect?.observed) &&
              inspect?.kind !== "deployment" && (
                <button
                  className="danger"
                  disabled={busy}
                  onClick={() =>
                    void act(async () => {
                      await request("tasks/" + inspect?.id + "/cancel", {});
                      setInspect(undefined);
                      return "已请求取消";
                    })
                  }
                >
                  取消任务
                </button>
              )}
            {tab === "T" &&
              inspect &&
              ["succeeded", "failed", "cancelled"].includes(
                inspect.observed,
              ) && (
                <button
                  className="danger"
                  disabled={busy}
                  onClick={() => {
                    if (
                      confirm(
                        "删除任务、尝试和事件记录？已发布的资产和实验会保留。",
                      )
                    )
                      void act(async () => {
                        await request(
                          "tasks/" + inspect.id,
                          undefined,
                          "DELETE",
                        );
                        setInspect(undefined);
                        return "已删除任务";
                      });
                  }}
                >
                  删除任务
                </button>
              )}
            {tab === "E" &&
              inspect?.files?.map((f: Row) => (
                <a
                  key={f.id}
                  href={"/api/experiments/" + inspect.id + "/files/" + f.id}
                  download={f.path}
                >
                  {f.role} · {f.path}
                </a>
              ))}
            {inspect && <pre>{JSON.stringify(inspect, null, 2)}</pre>}
          </section>
        )}
      </main>
    </div>
  );
}
