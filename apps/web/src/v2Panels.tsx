import { useState } from "react";
import {
  type Action,
  type Row,
  request,
  Table,
  useList,
  wait,
  time,
} from "./v2Common";

type Selection = Action & { project: string; version: string };

export function Trace({
  family,
  version,
}: {
  family: string;
  version: string;
}) {
  const [direction, setDirection] = useState("");
  const tree = useList<Row>(
    direction
      ? "lineage/" + family + "/" + version + "?direction=" + direction
      : "",
  );
  return (
    <details>
      <summary>版本血缘</summary>
      <div className="v-line">
        <button onClick={() => setDirection("upstream")}>追溯来源</button>
        <button onClick={() => setDirection("downstream")}>查看下游</button>
      </div>
      {tree.error && <p role="alert">{tree.error.message}</p>}
      {tree.data && (
        <Table
          headers={["起点", "操作", "角色", "关联版本", "边界"]}
          rows={tree.data.edges.map((e: Row) => [
            e.at,
            e.kind,
            e.ref.role,
            e.ref.version_id,
            e.boundary ?? "",
          ])}
        />
      )}
    </details>
  );
}

export function Labels({
  project,
  version,
  preview,
  busy,
  act,
}: Selection & { preview: Row }) {
  const [scheme, setScheme] = useState("");
  const [label, setLabel] = useState("");
  const [index, setIndex] = useState(0);
  const schemes = useList("definitions?kind=labels&project_id=" + project);
  const labels =
    schemes.data?.find((s) => s.current_revision_id === scheme)?.spec.labels ??
    {};
  const base = "dataset-versions/" + version + "/annotations";
  const history = useList(
    scheme
      ? base + "?project_id=" + project + "&scheme_revision_id=" + scheme
      : "",
  );
  const sample = preview.row_identities[index]?.record_id;
  const entries =
    history.data?.filter(
      (e) => e.sample_key === sample && e.label_key === label,
    ) ?? [];
  const scope = { project_id: project, scheme_revision_id: scheme };
  function change(action: string, seq?: number) {
    void act(async () => {
      await request(base, {
        ...scope,
        preview_task_id: preview.task_id,
        sample_key: sample,
        label_key: label,
        action,
        value: { seq },
        previous_seq: entries.at(-1)?.seq ?? 0,
      });
      return "已保存标注草稿";
    });
  }
  return (
    <details>
      <summary>标注当前页</summary>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const data = new FormData(e.currentTarget);
          void act(async () => {
            const items = String(data.get("keys"))
              .split(",")
              .map((k) => k.trim())
              .filter(Boolean);
            if (!items.length) throw Error("请填写标签");
            const d = await request("definitions", {
              kind: "labels",
              project_id: project,
              name: data.get("name"),
            });
            const r = await request("definitions/" + d.id + "/revisions", {
              spec: { labels: Object.fromEntries(items.map((k) => [k, k])) },
            });
            setScheme(r.id);
            setLabel(items[0]);
            return "方案已封版";
          });
        }}
      >
        <input name="name" required placeholder="方案名称" />
        <input required name="keys" placeholder="标签，用英文逗号分隔" />
        <button disabled={busy}>新建标签方案</button>
      </form>
      <div className="v-line">
        <select
          value={scheme}
          onChange={(e) => {
            setScheme(e.target.value);
            setLabel("");
          }}
        >
          <option value="">选择方案</option>
          {schemes.data?.map((s) => (
            <option key={s.id} value={s.current_revision_id}>
              {s.name}
            </option>
          ))}
        </select>
        <select value={label} onChange={(e) => setLabel(e.target.value)}>
          <option value="">选择标签</option>
          {Object.keys(labels).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
        <select
          value={index}
          onChange={(e) => setIndex(Number(e.target.value))}
        >
          {preview.rows.map((r: unknown[], i: number) => (
            <option key={i} value={i}>
              第 {i + 1} 行 · {String(r[0]).slice(0, 40)}
            </option>
          ))}
        </select>
        <button
          disabled={busy || !label || !sample || history.isFetching}
          onClick={() => change("set")}
        >
          添加标签
        </button>
        <button
          disabled={busy || !entries.length}
          onClick={() => change("remove")}
        >
          移除标签
        </button>
      </div>
      <Table
        headers={["修订", "操作", "时间", "历史"]}
        rows={entries.map((r) => [
          r.seq,
          r.action,
          time(r.created_at),
          <button disabled={busy} onClick={() => change("rollback", r.seq)}>
            恢复此修订
          </button>,
        ])}
      />
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const name = new FormData(e.currentTarget).get("name");
          void act(async () => {
            await wait(await request(base + "/seal", { ...scope, name }));
            return "已生成标注数据集";
          });
        }}
      >
        <input name="name" placeholder="新数据集名称" required />
        <button disabled={busy || !scheme}>封版整个方案</button>
      </form>
    </details>
  );
}

export function Playground({
  project,
  version,
  bindings,
  busy,
  act,
}: Selection & { bindings: Row[] }) {
  const [answer, setAnswer] = useState("");
  const [rid, setRid] = useState("");
  const [gate, setGate] = useState<Row>();
  const codes = bindings.filter((b) => b.family === "C");
  return (
    <>
      <div className="v-line">
        <button
          disabled={busy}
          onClick={() =>
            void act(async () => {
              setGate(
                await request("gates", {
                  project_id: project,
                  subject_id: version,
                }),
              );
              return "";
            })
          }
        >
          检查发布条件
        </button>
        {gate &&
          (gate.state === "passed" ? "检查通过" : gate.issues.join("、"))}
      </div>
      <details>
        <summary>Playground</summary>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            const data = new FormData(e.currentTarget);
            void act(async () => {
              setAnswer("");
              setRid("");
              const session = await request("sessions", {
                project_id: project,
                model_version_id: version,
                code_version_id: data.get("code"),
                archive: data.has("archive"),
              });
              const job = await request(
                "sessions/" + session.id + "/requests",
                { messages: [{ role: "user", content: data.get("prompt") }] },
              );
              await wait(job);
              const response = await request("requests/" + job.request_id);
              setRid(response.id);
              setAnswer(response.chunks.join(""));
              return "";
            });
          }}
        >
          <select name="code" required>
            <option value="">选择已绑定的推理代码</option>
            {codes.map((c) => (
              <option key={c.id} value={c.version_id}>
                {c.alias ?? c.version_id}
              </option>
            ))}
          </select>
          <label>
            <input type="checkbox" name="archive" />
            将回复归档到实验
          </label>
          <input required name="prompt" placeholder="输入消息" />
          <button disabled={busy || !codes.length}>发送</button>
        </form>
        {rid && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void act(async () => {
                await wait(
                  await request("requests/" + rid + "/feedback", {
                    approve: true,
                    correction: answer,
                  }),
                );
                setRid("");
                return "已保存为监督数据集";
              });
            }}
          >
            <textarea
              value={answer}
              required
              onChange={(e) => setAnswer(e.target.value)}
            />
            <button disabled={busy}>审核并回流</button>
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void act(async () => {
                  await request("requests/" + rid + "/feedback", {
                    approve: false,
                  });
                  setRid("");
                  return "已拒绝回流";
                })
              }
            >
              拒绝
            </button>
          </form>
        )}
      </details>
    </>
  );
}

export function LocalPrograms({ busy, act }: Action) {
  const extensions = useList("extensions");
  const deployments = useList("deployments");
  const audit = useList("audit");
  const plans = useList("maintenance");
  function deploy(
    extension_id: string,
    deployment_id?: string,
    action = "install",
  ) {
    if (action === "remove" && !confirm("移除此部署的本机副本？")) return;
    void act(async () => {
      await wait(
        await request("deployments", {
          extension_id,
          deployment_id,
          action,
          idempotency_key: crypto.randomUUID(),
        }),
      );
      return "部署操作已完成";
    });
  }
  return (
    <section>
      <h2>存储维护</h2>
      <div className="v-line">
        <button
          disabled={busy}
          onClick={() =>
            void act(async () => {
              const r = await request("maintenance/verify", {});
              return (
                "已检查 " + r.versions + " 个对象，异常成员 " + r.broken + " 个"
              );
            })
          }
        >
          校验湖内文件
        </button>
        <button
          disabled={busy}
          onClick={() => {
            if (
              confirm(
                "备份控制库和整个湖？备份期间暂停写入，需要足够的本地空间。",
              )
            )
              void act(async () => {
                const r = await request("maintenance/backup", {});
                return "备份已保存至 " + r.directory;
              });
          }}
        >
          创建完整备份
        </button>
      </div>
      <details>
        <summary>维护记录</summary>
        <Table
          headers={["类型", "状态", "时间", "结果"]}
          rows={(plans.data ?? []).map((r) => [
            r.kind,
            r.state,
            time(r.created_at),
            r.summary,
          ])}
        />
      </details>
      <h2>本机执行器</h2>
      <Table
        headers={["名称", "能力", "入口", "信任", "操作"]}
        rows={(extensions.data ?? []).map((r) => [
          r.external_key,
          JSON.parse(r.capabilities).join(", "),
          r.entrypoint,
          r.trusted ? "已信任" : "未信任",
          <div className="v-line">
            <button disabled={busy || !r.trusted} onClick={() => deploy(r.id)}>
              安装
            </button>
            <button
              disabled={busy || !r.trusted}
              onClick={() =>
                void act(async () => {
                  await request("extensions/" + r.id, undefined, "DELETE");
                  return "信任已撤销";
                })
              }
            >
              撤销信任
            </button>
          </div>,
        ])}
      />
      <h2>部署</h2>
      <Table
        headers={["代码版本", "代次", "状态", "操作"]}
        rows={(deployments.data ?? []).map((d) => [
          d.code_version_id,
          d.generation,
          d.observed,
          <div className="v-line">
            <button
              disabled={busy}
              onClick={() => deploy(JSON.parse(d.settings).extension_id, d.id)}
            >
              重新安装
            </button>
            <button
              disabled={busy || d.observed === "removed"}
              onClick={() =>
                deploy(JSON.parse(d.settings).extension_id, d.id, "remove")
              }
            >
              卸载
            </button>
          </div>,
        ])}
      />
      <details>
        <summary>审计记录</summary>
        <Table
          headers={["时间", "动作", "对象", "操作者"]}
          rows={(audit.data ?? []).map((r) => [
            time(r.occurred_at),
            r.action,
            r.subject_id,
            r.actor,
          ])}
        />
      </details>
    </section>
  );
}

export function RunList({
  project,
  busy,
  act,
  edit,
}: Action & { project: string; edit: (text: string) => void }) {
  const runs = useList("runs?project_id=" + project, true);
  const instances = useList("instances?project_id=" + project);
  const [selected, setSelected] = useState("");
  const details = useList<Row>(selected ? "runs/" + selected : "", true);
  const [from, setFrom] = useState("");
  return (
    <section>
      <h2>工作流实例</h2>
      <Table
        headers={["名称", "状态", "操作"]}
        rows={(instances.data ?? []).map((i) => [
          i.name,
          i.state,
          <div className="v-line">
            <button
              onClick={() => edit(JSON.stringify(JSON.parse(i.graph), null, 2))}
            >
              复制到编辑器
            </button>
            <button
              disabled={busy}
              onClick={() =>
                void act(async () => {
                  const r = await request("instances/" + i.id + "/runs", {});
                  setSelected(r.run_id);
                  return "已提交";
                })
              }
            >
              运行
            </button>
          </div>,
        ])}
      />
      <h2>执行历史</h2>
      <Table
        headers={["时间", "运行", "状态", "操作"]}
        rows={(runs.data ?? []).map((r) => [
          time(r.created_at),
          r.id,
          r.state,
          <button
            onClick={() => {
              setSelected(r.id);
              setFrom("");
            }}
          >
            查看节点
          </button>,
        ])}
      />
      {details.data && (
        <>
          <Table
            headers={["节点", "状态", "输入", "输出"]}
            rows={details.data.nodes.map((n: Row) => [
              n.node_key,
              n.state,
              n.inputs,
              n.outputs,
            ])}
          />
          <div className="v-line">
            <select value={from} onChange={(e) => setFrom(e.target.value)}>
              <option value="">全部节点</option>
              {details.data.nodes.map((n: Row) => (
                <option key={n.id}>{n.node_key}</option>
              ))}
            </select>
            <button
              disabled={busy}
              onClick={() =>
                void act(async () => {
                  const r = await request("runs/" + selected + "/rerun", {
                    from_nodes: from ? [from] : null,
                  });
                  setSelected(r.run_id);
                  return "已提交重跑";
                })
              }
            >
              从此处重跑
            </button>
          </div>
        </>
      )}
    </section>
  );
}
