import { type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
export type Row = Record<string, any>;
export type Action = {
  busy: boolean;
  act: (fn: () => Promise<string>) => Promise<void>;
};
const field = (v: unknown) =>
  typeof v === "object" ? JSON.stringify(v) : String(v ?? "—");
const time = (stamp: string) =>
  new Date(stamp).toLocaleString("zh-CN", { hour12: false });
export async function request(path: string, data?: unknown, method?: string) {
  const form = data instanceof FormData;
  const r = await fetch("/api/" + path, {
    method: method ?? (data === undefined ? "GET" : "POST"),
    headers:
      form || data === undefined ? {} : { "Content-Type": "application/json" },
    body: form ? data : JSON.stringify(data),
  });
  const result = await r.json();
  if (!r.ok) throw new Error(field(result.detail ?? result));
  return result;
}
function useList<T = Row[]>(path: string, refresh = false) {
  return useQuery<T>({
    queryKey: ["v2", path],
    queryFn: () => request(path),
    enabled: !!path,
    refetchInterval: refresh ? 3000 : false,
  });
}
async function wait(submission: Row) {
  for (;;) {
    const row = await request("tasks/" + submission.task_id);
    if (row.observed === "succeeded") return row.result;
    if (["failed", "cancelled", "lost"].includes(row.observed))
      throw new Error(row.error?.message ?? row.observed);
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
}
function Table({ headers, rows }: { headers: string[]; rows: ReactNode[][] }) {
  if (!rows.length) return <p className="v-empty">暂无记录</p>;
  return (
    <div className="v-scroll">
      <table>
        <thead>
          <tr>
            {headers.map((h, i) => (
              <th key={i}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export { field, time, Table, useList, wait };
