import type { ModelVersion } from "./types";

type ModelIdentity = Pick<ModelVersion, "name" | "version"> & Partial<ModelVersion>;

const kindLabels: Record<string, string> = {
  base: "基础预训练", pretrain: "预训练", sft: "指令微调", dpo: "偏好优化",
  "continued-pretrain": "继续预训练", continued_pretrain: "继续预训练",
  merged: "合并模型", quantized: "量化模型",
};

/** Describe recorded properties, never infer capabilities from a version number. */
export function modelSummary(model: Partial<ModelVersion>): string {
  const parts: string[] = [];
  const count = model.parameter_count;
  if (typeof count === "number" && Number.isFinite(count) && count > 0) {
    const scale = count >= 1e9 ? 1e9 : count >= 1e6 ? 1e6 : 1;
    parts.push(`${Number((count / scale).toFixed(2)).toLocaleString("en-US")}${scale === 1e9 ? "B" : scale === 1e6 ? "M" : ""} 参数`);
  }
  if (model.kind) parts.push(kindLabels[model.kind] || model.kind);
  const description = model.metadata_json?.description;
  if (typeof description === "string" && description.trim()) parts.push(description.trim());
  const step = model.source_checkpoint?.step;
  if (typeof step === "number" && Number.isFinite(step) && step >= 0) {
    parts.push(`训练至 ${step.toLocaleString("en-US")} 步`);
  }
  if (!parts.length) return "模型特点待补充";
  return parts.join(" · ");
}

export function modelOptionLabel(model: ModelIdentity): string {
  return `${model.name} V${model.version} · ${modelSummary(model)}`;
}
