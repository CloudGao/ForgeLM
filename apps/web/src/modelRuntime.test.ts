import { describe, expect, it } from "vitest";
import { workerCanRunModel } from "./modelRuntime";

describe("model worker declarations", () => {
  const worker = { id: "local", name: "Local", status: "online", capabilities: ["native", "builtin.local-process"], resources: { gpus: [{}], cpu_count: 8 }, labels: { environment: "linux" } };
  const model = { inference_source: { type: "native", adapter_id: "native", worker_ids: ["local"], resource_request: { gpus: 1, cpus: 4, worker_selector: { labels: { environment: "linux" } } } } };
  it("requires online capabilities, resource declarations and source visibility", () => {
    expect(workerCanRunModel(worker, model, "native")).toBe(true);
    expect(workerCanRunModel({ ...worker, status: "offline" }, model, "native")).toBe(false);
    expect(workerCanRunModel({ ...worker, capabilities: ["native"] }, model, "native")).toBe(false);
    expect(workerCanRunModel({ ...worker, resources: { gpus: [], cpu_count: 8 } }, model, "native")).toBe(false);
    expect(workerCanRunModel({ ...worker, id: "remote" }, model, "native")).toBe(false);
    expect(workerCanRunModel({ ...worker, labels: { environment: "windows" } }, model, "native")).toBe(false);
  });
});
