export function workerCanRunModel(worker: any, model: any, adapterId: string, requestedGpus = 0): boolean {
  const capabilities = new Set<string>(worker.capabilities || []);
  if (worker.status !== "online" || (!capabilities.has("*") && (!capabilities.has(adapterId) || !capabilities.has("builtin.local-process")))) return false;
  const source = model?.inference_source;
  const profileRequest = source?.adapter_id === adapterId ? source?.resource_request || {} : {};
  const selector = profileRequest.worker_selector || {};
  const requiredGpus = Math.max(Number(profileRequest.gpus || 0), requestedGpus);
  if (requiredGpus > Number(worker.resources?.gpus?.length || 0)) return false;
  if (Number(profileRequest.cpus || 0) > Number(worker.resources?.cpu_count || 0)) return false;
  if (selector.worker_id && selector.worker_id !== worker.id) return false;
  if (selector.worker_name && selector.worker_name !== worker.name) return false;
  if (selector.worker_ids?.length && !selector.worker_ids.includes(worker.id)) return false;
  if (Object.entries(selector.labels || {}).some(([key, value]) => worker.labels?.[key] !== value)) return false;
  if (selector.capabilities?.some((capability: string) => !capabilities.has("*") && !capabilities.has(capability))) return false;
  if (!source || source.type === "pretrained" || source.type === "managed" || source.globally_accessible) return true;
  return ["external", "command", "native"].includes(source.type) && source.worker_ids?.includes(worker.id);
}

