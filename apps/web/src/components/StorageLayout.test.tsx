import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { StorageLayout } from "./StorageLayout";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
it("previews exactly one project and its destination without executing automatically", async () => {
  const requests: { url: string; body: any }[] = [];
  const plan = { id: "move", status: "planned", confirmation_phrase: "迁移已核验的存储位置", summary: { item_count: 1 }, items: [] };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "POST") requests.push({ url, body: JSON.parse(String(init.body)) });
    const body = url.endsWith("/storage/layout") ? { root: "/storage", directories: {}, projects: [
      { id: "p1", name: "项目一", current: "/storage/projects/p1", target: "/storage/projects/p1" },
      { id: "catalog", name: "全局目录", system_kind: "global_data_catalog" },
    ], plans: [] } : plan;
    return new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });
  }));
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><StorageLayout /></QueryClientProvider>);
  const preview = await screen.findByRole("button", { name: "预览项目换盘" });
  expect(preview).toBeDisabled();
  expect(screen.queryByRole("option", { name: "全局目录" })).not.toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("迁移项目"), { target: { value: "p1" } });
  fireEvent.change(screen.getByLabelText("新项目目录"), { target: { value: " /new-disk/project " } });
  fireEvent.click(preview);
  expect(await screen.findByRole("button", { name: "执行已核验的迁移" })).toBeDisabled();
  expect(requests).toEqual([{ url: "/api/storage/relocations/preview", body: { scope: "workspace", project_ids: ["p1"], target_root: "/new-disk/project" } }]);
  expect(screen.getByText("项目换盘需要全平台维护窗口")).toBeInTheDocument();
});
it("shows protected paths and uses the relocation action with exact confirmation", async () => {
  const requests: string[] = [];
  const plan = { id: "plan", status: "interrupted", confirmation_phrase: "迁移已核验的存储位置", summary: { item_count: 1, bytes: 4, blocked: [{ source: "/old/paused", reason: "暂停任务恢复目录保留" }] }, items: [{ id: "item", path: "/old/data", size_bytes: 4, status: "moved", metadata_json: { destination: "/new/dataset/data" } }] };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "POST") requests.push(url);
    const body = url.endsWith("/storage/layout") ? { root: "/new", directories: { dataset: "/new/dataset" }, projects: [], plans: [] } : plan;
    return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  }));
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><StorageLayout /></QueryClientProvider>);
  fireEvent.click(await screen.findByRole("button", { name: "预览资产迁移" }));
  expect(await screen.findByText("暂停任务恢复目录保留")).toBeInTheDocument();
  const execute = screen.getByRole("button", { name: "校验并继续迁移" });
  expect(execute).toBeDisabled();
  fireEvent.change(screen.getByLabelText("迁移确认"), { target: { value: plan.confirmation_phrase } });
  fireEvent.click(execute);
  await waitFor(() => expect(requests).toEqual(["/api/storage/relocations/preview", "/api/storage/relocations/plan/execute"]));
});
