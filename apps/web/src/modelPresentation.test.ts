import { describe, expect, it } from "vitest";
import { modelOptionLabel, modelSummary } from "./modelPresentation";

describe("model descriptions", () => {
  it("distinguishes models using recorded training properties", () => {
    expect(modelOptionLabel({ name: "Example", version: 12, kind: "sft", parameter_count: 306_000_000, metadata_json: { description: "中文问答实验" }, source_checkpoint: { step: 12000 } }))
      .toBe("Example V12 · 306M 参数 · 指令微调 · 中文问答实验 · 训练至 12,000 步");
  });
  it("does not invent characteristics for incomplete or custom records", () => {
    expect(modelSummary({})).toBe("模型特点待补充");
    expect(modelSummary({ kind: "custom-stage", parameter_count: 0, metadata_json: { description: " " } })).toBe("custom-stage");
    expect(modelSummary({ parameter_count: NaN, metadata_json: { description: {} } })).toBe("模型特点待补充");
    expect(modelSummary({ parameter_count: 1_500_000_000, source_checkpoint: { step: 0 } })).toBe("1.5B 参数 · 训练至 0 步");
  });
});
