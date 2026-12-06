import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api";
import { ErrorMessage, Field, Panel } from "./ui";

export function StorageRetention() {
  const client = useQueryClient();
  const policy = useQuery({ queryKey: ["storage-maintenance-policy"], queryFn: () => api<Record<string, any>>("/storage/maintenance-policy") });
  const save = useMutation({ mutationFn: (changes: Record<string, unknown>) => api("/storage/maintenance-policy", {
    method: "PUT", body: JSON.stringify({ ...policy.data, ...changes }),
  }), onSuccess: () => client.invalidateQueries({ queryKey: ["storage-maintenance-policy"] }) });
  const data = policy.data;
  return <Panel title="共享缓存与备份保留" description="共享缓存由空闲 Worker 回收；备份始终先生成清理预览。策略调整后重新扫描，执行时会再次检查当前策略。">
    {data && !Array.isArray(data) && <div className="form-grid">
      <Field label="共享计算缓存"><select aria-label="共享计算缓存策略" value={data.shared_cache_cleanup} disabled={save.isPending}
        onChange={(e) => save.mutate({ shared_cache_cleanup: e.target.value })}>
        <option value="manual">手动选择回收</option><option value="auto">按年龄或容量自动回收</option><option value="retain">长期保留</option>
      </select></Field>
      <Field label="平台数据库备份"><select aria-label="平台备份策略" value={data.backup_cleanup} disabled={save.isPending}
        onChange={(e) => save.mutate({ backup_cleanup: e.target.value })}>
        <option value="retain">长期保留</option><option value="manual">按保留规则提供清理预览</option>
      </select></Field>
      {[
        { name: "shared_cache_max_age_hours", label: "共享缓存保留小时", min: 1, max: 87600, unit: 1 },
        { name: "shared_cache_max_bytes", label: "共享缓存容量上限 GiB（0 为不限）", min: 0, max: 1048576, unit: 1024 ** 3 },
        { name: "backup_keep_last", label: "至少保留最新备份份数", min: 1, max: 10000, unit: 1 },
        { name: "backup_min_age_days", label: "备份最少保留天数", min: 1, max: 3650, unit: 1 },
      ].map(({ name, label, min, max, unit }) => <Field key={name} label={label}><input aria-label={label} type="number" min={min} max={max}
        key={String(data[name])} defaultValue={data[name] / unit} disabled={save.isPending}
        onBlur={(e) => { const n = Number(e.target.value); if (e.target.value !== "" && Number.isInteger(n) && n >= min && n <= max && n * unit !== data[name]) save.mutate({ [name]: n * unit }); }} /></Field>)}
    </div>}
    <ErrorMessage error={policy.error || save.error} />
  </Panel>;
}
