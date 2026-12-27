import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ModelWeights } from "./ModelWeights";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it.each([
  ["downloading", "下载中", 0.37, "37"],
  ["verifying", "校验中", 0.82, "82"],
  ["downloading", "下载中", 0, "0"],
])("shows weight download phase %s and progress %s", async (phase, label, progress, percent) => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const body = url.endsWith("/model-weights")
      ? { items: [{ id: "weight", state: "running", task_id: "download", asset: { name: "Test" }, locations: [] }] }
      : url.includes("/tasks/download")
        ? { observed_state: "running", current_phase: phase, progress }
        : [];
    return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><ModelWeights /></QueryClientProvider>);
  expect(await screen.findByText(`总进度 ${percent}%`)).toBeInTheDocument();
  expect(screen.getByText(label)).toBeInTheDocument();
  expect(screen.getByLabelText(`进度 ${percent}%`)).toBeInTheDocument();
  expect(screen.queryByText("运行中")).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: /^下载$/ })).toBeDisabled();
  client.clear();
});


it("shows lake file rows without legacy replica operations", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const body = url.endsWith("/model-weights")
      ? { lake_upload: true, items: [{ id: "v1", state: "ready", storage_backend: "ducklake", asset: { name: "Local" } }] }
      : url.endsWith("/v1/files") ? [{ id: "f1", path: "part.bin", role: "weight" }] : [];
    return new Response(JSON.stringify(body));
  }));
  const client = new QueryClient();
  render(<QueryClientProvider client={client}><ModelWeights /></QueryClientProvider>);
  fireEvent.click(await screen.findByRole("button", { name: "查看文件" }));
  expect(await screen.findByRole("link", { name: "part.bin" })).toHaveAttribute("href", "/api/catalog/model-versions/v1/files/f1");
  expect(screen.queryByTitle("删除权重登记")).not.toBeInTheDocument();
  client.clear();
});
