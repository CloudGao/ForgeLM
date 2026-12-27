import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { V2 } from "./V2";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("selects the exact version, binds it and renders a Worker preview", async () => {
  const fetcher = vi.fn(async (path: string, options: RequestInit) => {
    const rows: Record<string, unknown> = {
      "/api/projects": [{ id: "p", name: "实验项目" }],
      "/api/catalog/D": {
        items: [{ id: "d", name: "天文样例", default_version_id: "v" }],
        versions: [
          { id: "v", dataset_id: "d", version: 2, kind: "raw", state: "ready" },
        ],
      },
      "/api/catalog/D/v": {
        files: [{ path: "train.parquet", role: "source", file_version: 1 }],
      },
      "/api/dataset-versions/v/preview": { task_id: "task" },
      "/api/tasks/task": {
        observed: "succeeded",
        result: {
          columns: [{ name: "text" }],
          rows: [["行星"]],
          total_rows: 1,
        },
      },
    };
    return { ok: true, json: async () => rows[path] ?? [] };
  });
  vi.stubGlobal("fetch", fetcher);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <V2 />
    </QueryClientProvider>,
  );
  fireEvent.click(await screen.findByText("天文样例"));
  expect(await screen.findByText("train.parquet")).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("当前项目"), {
    target: { value: "p" },
  });
  fireEvent.click(screen.getByText("绑定当前项目"));
  expect(await screen.findByText("已绑定项目")).toBeInTheDocument();
  expect(fetcher).toHaveBeenCalledWith(
    "/api/projects/p/bindings",
    expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ family: "D", version_id: "v", purpose: "use" }),
    }),
  );
  fireEvent.click(screen.getByText("预览"));
  expect(await screen.findByText("行星")).toBeInTheDocument();
});

it("runs the local installation and waits for the task receipt", async () => {
  const fetcher = vi.fn(async (path: string) => {
    const rows: Record<string, unknown> = {
      "/api/extensions": [
        {
          id: "ext",
          external_key: "demo-program",
          capabilities: '["train"]',
          trusted: 1,
          entrypoint: "train.py",
        },
      ],
      "/api/deployments": [],
      "/api/tasks/install": {
        observed: "succeeded",
        result: { generation: 1 },
      },
    };
    return { ok: true, json: async () => rows[path] ?? [] };
  });
  const rpc = vi.fn(async (path: string, options: RequestInit) =>
    path === "/api/deployments" && options.method === "POST"
      ? { ok: true, json: async () => ({ task_id: "install" }) }
      : fetcher(path),
  );
  vi.stubGlobal("fetch", rpc);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <V2 />
    </QueryClientProvider>,
  );
  fireEvent.click(screen.getByText("Worker"));
  fireEvent.click(await screen.findByText("安装"));
  expect(await screen.findByText("部署操作已完成")).toBeInTheDocument();
  expect(fetcher).toHaveBeenCalledWith("/api/tasks/install");
});
it("opens a model session with the selected project and archival off", async () => {
  const rpc = vi.fn(async (path: string, options: RequestInit) => {
    const rows: Record<string, unknown> = {
      "/api/projects": [{ id: "p", name: "实验项目" }],
      "/api/catalog/M": {
        items: [{ id: "m", name: "模型测试" }],
        versions: [{ model_id: "m", id: "v", version: 1 }],
      },
      "/api/projects/p/bindings": [
        { id: "b", version_id: "v", family: "M" },
        { id: "c", version_id: "code", family: "C" },
      ],
      "/api/sessions": { id: "s" },
      "/api/sessions/s/requests": { task_id: "t", request_id: "r" },
      "/api/tasks/t": { observed: "succeeded", result: {} },
      "/api/requests/r": { id: "r", chunks: ["hello"] },
    };
    return { ok: true, json: async () => rows[path] ?? [] };
  });
  vi.stubGlobal("fetch", rpc);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <V2 />
    </QueryClientProvider>,
  );
  await screen.findByText("实验项目");
  fireEvent.change(screen.getByLabelText("当前项目"), {
    target: { value: "p" },
  });
  fireEvent.click(screen.getByText("模型"));
  fireEvent.click(await screen.findByText("模型测试"));
  fireEvent.click(await screen.findByText("Playground"));
  fireEvent.change(screen.getByText("选择已绑定的推理代码").parentElement!, {
    target: { value: "code" },
  });
  fireEvent.change(screen.getByPlaceholderText("输入消息"), {
    target: { value: "hi" },
  });
  fireEvent.click(screen.getByText("发送"));
  expect(await screen.findByDisplayValue("hello")).toBeInTheDocument();
  expect(rpc).toHaveBeenCalledWith(
    "/api/sessions",
    expect.objectContaining({
      body: JSON.stringify({
        project_id: "p",
        model_version_id: "v",
        code_version_id: "code",
        archive: false,
      }),
    }),
  );
});

it("pages the catalog and restarts search across all pages", async () => {
  const rpc = vi.fn(async (path: string) => {
    const name = path.endsWith("cursor=12%3Ab")
      ? "second"
      : path.endsWith("q=find")
        ? "found"
        : "first";
    return {
      ok: true,
      json: async () =>
        path.startsWith("/api/catalog/D")
          ? {
              items: [{ id: "d", name }],
              versions: [{ id: "a", dataset_id: "d", version: 1 }],
              next_cursor: name === "first" ? "12:b" : null,
            }
          : [],
    };
  });
  vi.stubGlobal("fetch", rpc);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <V2 />
    </QueryClientProvider>,
  );
  await screen.findByText("first");
  fireEvent.click(screen.getByText("下一页"));
  await screen.findByText("second");
  expect(screen.getByText("下一页")).toBeDisabled();
  fireEvent.click(screen.getByText("上一页"));
  await screen.findByText("first");
  fireEvent.click(screen.getByText("下一页"));
  await screen.findByText("second");
  fireEvent.change(screen.getByPlaceholderText("按名称筛选"), {
    target: { value: "find" },
  });
  await screen.findByText("found");
  expect(screen.getByText("上一页")).toBeDisabled();
  fireEvent.click(screen.getByText("工作流"));
  expect(rpc.mock.calls.map(([url]) => url)).not.toContain("/api/catalog/M");
});
