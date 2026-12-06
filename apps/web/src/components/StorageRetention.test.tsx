import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { StorageRetention } from "./StorageRetention";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
it("persists retention settings without submitting a cleanup", async () => {
  let policy = { shared_cache_cleanup: "manual", shared_cache_max_age_hours: 168,
    shared_cache_max_bytes: 20 * 1024 ** 3, backup_cleanup: "retain", backup_keep_last: 3, backup_min_age_days: 30 };
  const writes: any[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: any, init: any) => {
    expect(String(input)).toMatch(/storage\/maintenance-policy$/);
    if (init?.method) {
      expect(init.method).toBe("PUT");
      policy = JSON.parse(init.body);
      writes.push(policy);
    }
    return new Response(JSON.stringify(policy), { headers: { "Content-Type": "application/json" } });
  }));
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><StorageRetention /></QueryClientProvider>);
  fireEvent.change(await screen.findByLabelText("平台备份策略"), { target: { value: "manual" } });
  await waitFor(() => expect(writes).toHaveLength(1));
  await waitFor(() => expect(screen.getByLabelText("共享缓存容量上限 GiB（0 为不限）")).toBeEnabled());
  fireEvent.blur(screen.getByLabelText("共享缓存容量上限 GiB（0 为不限）"), { target: { value: "5" } });
  await waitFor(() => expect(writes).toHaveLength(2));
  expect(writes[1]).toMatchObject({ backup_cleanup: "manual", backup_keep_last: 3, shared_cache_max_bytes: 5 * 1024 ** 3 });
});
