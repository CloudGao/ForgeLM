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
