import { useState } from "react";
import { type Row, useList, Table } from "./v2Common";

const kinds: Record<string, [string, string, string, Row]> = {
  convert: ["格式转换", "D", "D", { format: "parquet" }],
  split: ["切分训练与验证集", "D", "D", { validation_ratio: 0.1, seed: 42 }],
  clean: ["清洗去重", "D", "D", { rules: [{ op: "deduplicate" }] }],
  mixture: ["逻辑混合", "D", "D", { weights: [1, 1], seed: 42 }],
  analyze: ["数据分析", "D", "", { index: true }],
  initialize: ["模型初始化", "C", "M", {}],
  merge: ["合并模型", "MC", "M", {}],
  compare: ["模型或分词器比较", "M", "", {}],
  tokenizer: ["训练分词器", "DC", "M", {}],
  encode: ["编码", "DMC", "D", {}],
  view: ["训练视图", "D", "D", { seq_len: 2048 }],
  train: ["训练 / 微调", "DC", "M", {}],
  generate: ["生成监督数据", "MC", "D", {}],
  evaluate: ["评测", "MDC", "", {}],
  quantize: ["量化", "MC", "M", {}],
  release: ["构建交付包", "MC", "M", {}],
};
export function NodeBuilder({
  graph,
  edit,
  bindings,
}: {
  graph: string;
  edit: (graph: string) => void;
  bindings: Row[];
}) {
  const [kind, setKind] = useState("clean");
  const [args, setArgs] = useState(JSON.stringify(kinds.clean[3]));
  const [inputs, setInputs] = useState<Row[]>([]);
  const [error, setError] = useState("");
  const datasets = useList<Row>("catalog/D");
  const models = useList<Row>("catalog/M");
  const codes = useList<Row>("catalog/C");
  const catalog: Record<string, Row | undefined> = {
    D: datasets.data,
    M: models.data,
    C: codes.data,
  };
  let spec: Row;
  try {
    spec = JSON.parse(graph || '{"nodes":[]}');
    if (!Array.isArray(spec.nodes)) throw Error();
  } catch {
    return <p role="alert">请先修正编辑器中的工作流 JSON。</p>;
  }
  const options: Row[] = bindings.map((b) => {
    const family = catalog[b.family];
    const v = family?.versions?.find((r: Row) => r.id === b.version_id);
    const identity = family?.items?.find(
      (r: Row) => r.id === (v?.dataset_id ?? v?.model_id ?? v?.source_id),
    );
    return {
      family: b.family,
      version_id: b.version_id,
      title:
        b.alias ??
        (identity ? identity.name + " · v" + v.version : b.version_id),
      role:
        b.family === "C"
          ? "executor"
          : v?.kind === "tokenizer"
            ? "tokenizer"
            : b.family === "M"
              ? "model"
              : "source",
    };
  });
  for (const n of spec.nodes) {
    const output = kinds[n?.kind]?.[2];
    if (n?.kind === "split") {
      options.push(
        {
          family: "D",
          node: n.key,
          ordinal: 0,
          title: n.key + " · 训练",
          role: "source",
        },
        {
          family: "D",
          node: n.key,
          ordinal: 1,
          title: n.key + " · 验证",
          role: "validation",
        },
      );
      continue;
    }
    if (output)
      options.push({
        family: output,
        node: n.key,
        title: "上游 · " + n.key,
        role:
          n.kind === "tokenizer"
            ? "tokenizer"
            : output === "M"
              ? "model"
              : "source",
      });
  }
  return (
    <>
      <p>选择项目绑定的版本或上游节点。输入按添加顺序保存，可重复采样。</p>
      <div className="v-line">
        <select
          aria-label="节点类型"
          value={kind}
          onChange={(e) => {
            setKind(e.target.value);
            setArgs(JSON.stringify(kinds[e.target.value][3]));
            setInputs([]);
          }}
        >
          {Object.entries(kinds).map(([k, [name]]) => (
            <option key={k} value={k}>
              {name}
            </option>
          ))}
        </select>
        <select
          aria-label="添加输入"
          value=""
          onChange={(e) => {
            if (e.target.value !== "")
              setInputs([...inputs, options[Number(e.target.value)]]);
          }}
        >
          <option value="">添加输入</option>
          {options.map((item, i) => (
            <option key={i} value={i}>
              {item.family} · {item.title}
            </option>
          ))}
        </select>
        <small>必需输入 {kinds[kind][1].split("").join(" · ")}</small>
      </div>
      {inputs.length > 0 && (
        <Table
          headers={["顺序", "输入", "角色", "操作"]}
          rows={inputs.map((p, i) => [
            i + 1,
            p.title,
            <input
              value={p.role}
              onChange={(e) =>
                setInputs(
                  inputs.map((x, j) =>
                    i === j ? { ...x, role: e.target.value } : x,
                  ),
                )
              }
            />,
            <button onClick={() => setInputs(inputs.filter((_, j) => i !== j))}>
              移除
            </button>,
          ])}
        />
      )}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          try {
            const key = String(new FormData(e.currentTarget).get("key")).trim();
            if (!key || spec.nodes.some((n: Row) => n.key === key))
              throw Error("节点名称不能为空或重复");
            if (
              [...kinds[kind][1]].some(
                (f) => !inputs.some((i) => i.family === f),
              )
            )
              throw Error("请添加全部必需输入");
            const node = {
              key,
              kind,
              inputs: inputs.map(
                ({ family, role, node, version_id, ordinal }) => ({
                  family,
                  role,
                  node,
                  version_id,
                  ordinal,
                }),
              ),
              parameters: JSON.parse(args),
            };
            edit(
              JSON.stringify(
                { ...spec, nodes: [...spec.nodes, node] },
                null,
                2,
              ),
            );
            setInputs([]);
            setError("");
            e.currentTarget.reset();
          } catch (e) {
            setError((e as Error).message);
          }
        }}
      >
        <input required name="key" placeholder="节点名称" />
        <input
          required
          aria-label="参数 JSON"
          value={args}
          onChange={(e) => setArgs(e.target.value)}
        />
        <button type="submit">添加节点</button>
      </form>
      {error && <p role="alert">{error}</p>}
      {spec.nodes.length > 0 && (
        <Table
          headers={["节点", "操作类型", "直接输入"]}
          rows={spec.nodes.map((n: Row) => [
            String(n?.key),
            kinds[n?.kind]?.[0],
            Array.isArray(n?.inputs)
              ? n.inputs.map((i: Row) => i?.node ?? i?.version_id).join("、")
              : "",
          ])}
        />
      )}
    </>
  );
}
