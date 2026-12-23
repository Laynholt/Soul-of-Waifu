export type LlmDiskKind = 'number' | 'string' | 'boolean';
export const LLM_DISK_FIELDS: Array<[string, string, LlmDiskKind]> = [
  ['temperature', 'temperature', 'number'],
  ['top_p', 'topP', 'number'],
  ['max_tokens', 'maxTokens', 'number'],
  ['frequency_penalty', 'frequencyPenalty', 'number'],
  ['presence_penalty', 'presencePenalty', 'number'],
  ['context_size', 'contextSize', 'number'],
  ['reasoning_effort', 'reasoningEffort', 'string'],
  ['reasoning_mode', 'enableReasoningMode', 'boolean'],
  ['server_endpoint', 'serverEndpoint', 'string'],
  ['auto_start_local', 'autoStartLocal', 'boolean'],
  ['compute_device', 'computeDevice', 'string'],
  ['gpu_backend', 'gpuBackend', 'string'],
  ['cuda_variant', 'cudaVariant', 'string'],
  ['kv_cache_type', 'kvCacheType', 'string'],
  ['mlock_status', 'enableMlock', 'boolean'],
  ['flash_attention_status', 'enableFlashAttention', 'boolean'],
  ['gpu_layers', 'gpuLayers', 'number'],
  ['main_gpu', 'mainGpu', 'number'],
  ['tensor_split', 'tensorSplit', 'string'],
  ['moe_cache_mib','moeCacheMib','number'],
  ['moe_cache_cpu_share','moeCacheCpuShare','number'],
  ['cpu_moe_layers', 'cpuMoeLayers', 'number'],
  ['llm_ubatch_size', 'microBatchSize', 'number'],
  ['llm_value_cache_type', 'valueCacheType', 'string'],
  ['llm_batch_size', 'promptBatchSize', 'number'],
  ['cpu_threads', 'cpuThreads', 'number'],
  ['custom_args', 'customArgs', 'string'],
  ['chat_template', 'chatTemplate', 'string'],
  ['stop_strings', 'stopStrings', 'string'],
  ['draft_enabled', 'draftEnabled', 'boolean'],
  ['draft_file', 'draftFile', 'string'],
  ['draft_max', 'draftMax', 'number'],
  ['llm_speculative_mode', 'speculativeMode', 'string'],
  ['llm_draft_gpu_layers', 'draftGpuLayers', 'number'],
  ['llm_draft_p_min', 'draftPMin', 'number'],
  ['mmproj_enabled', 'mmprojEnabled', 'boolean'],
  ['mmproj_file', 'mmprojFile', 'string'],
  ['llm_parallel_slots', 'parallelSlots', 'number'],
  ['llm_kv_unified', 'kvUnified', 'boolean'],
  ['llm_cache_reuse', 'cacheReuse', 'number'],
  ['llm_no_warmup', 'noWarmup', 'boolean'],
  ['llm_no_mmap', 'noMmap', 'boolean'],
  ['llm_auto_fit', 'autoFit', 'boolean'],
  ['llm_sleep_idle_seconds', 'sleepIdleSeconds', 'number'],
  ['llm_prompt_cache_friendly_order', 'promptCacheFriendlyOrder', 'boolean'],
  ['endpoint_samplers', 'useEndpointSamplers', 'boolean'],
  ['adv_sampling', 'enableAdvancedSampling', 'boolean'],
  ['adaptive_p_enabled', 'adaptivePEnabled', 'boolean'],
  ['adaptive_target', 'adaptiveTarget', 'number'],
  ['adaptive_decay', 'adaptiveDecay', 'number'],
  ['top_n_sigma_enabled', 'topNSigmaEnabled', 'boolean'],
  ['top_n_sigma', 'topNSigma', 'number'],
  ['min_p_enabled', 'minPEnabled', 'boolean'],
  ['dyn_temp_enabled', 'dynamicTempEnabled', 'boolean'],
  ['xtc_enabled', 'xtcEnabled', 'boolean'],
  ['top_k_enabled', 'topKEnabled', 'boolean'],
  ['top_k', 'topK', 'number'],
  ['repeat_enabled', 'repeatEnabled', 'boolean'],
  ['repeat_penalty', 'repeatPenalty', 'number'],
  ['repeat_last_n', 'repeatLastN', 'number'],
  ['dry_penalty_last_n', 'dryPenaltyLastN', 'number'],
  ['dry_enabled', 'dryEnabled', 'boolean'],
  ['min_p', 'minP', 'number'],
  ['dyn_temp_min', 'dynamicTempMin', 'number'],
  ['dyn_temp_max', 'dynamicTempMax', 'number'],
  ['xtc_probability', 'xtcProbability', 'number'],
  ['xtc_threshold', 'xtcThreshold', 'number'],
  ['dry_multiplier', 'dryMultiplier', 'number'],
  ['dry_base', 'dryBase', 'number'],
  ['dry_allowed_length', 'dryAllowedLength', 'number'],
  ['llm_preset', 'activePreset', 'string'],
];
function coerce(kind: LlmDiskKind, value: unknown): number | string | boolean | undefined {
  if (value === undefined || value === null) return undefined;
  if (kind === 'number') {
    const n = typeof value === 'number' ? value : Number(value);
    return Number.isFinite(n) ? n : undefined;
  }
  if (kind === 'boolean') {
    if (typeof value === 'boolean') return value;
    if (typeof value === 'number') return value !== 0;
    if (typeof value === 'string') {
      const low = value.trim().toLowerCase();
      if (['1', 'true', 'yes', 'on'].includes(low)) return true;
      if (['0', 'false', 'no', 'off', ''].includes(low)) return false;
      return undefined;
    }
    return undefined;
  }
  return String(value);
}
export function serializeLocalLlmForDisk(llm: Record<string, any>): Record<string, number | string | boolean | Record<string, string>> {
  const out: Record<string, number | string | boolean | Record<string, string>> = {};
  for (const [diskKey, prop, kind] of LLM_DISK_FIELDS) {
    const v = coerce(kind, llm?.[prop]);
    if (v !== undefined) out[diskKey] = v;
  }
  const byModel = llm?.draftByModel;
  if (byModel && typeof byModel === 'object' && !Array.isArray(byModel)) {
    const clean: Record<string, string> = {};
    for (const [k, v] of Object.entries(byModel)) {
      if (typeof k === 'string' && typeof v === 'string' && k.trim() && v.trim()) {
        clean[k] = v;
      }
    }
    if (Object.keys(clean).length > 0) out.draft_by_model = clean;
  }
  return out;
}
export function inferSamplerSwitches(values: Record<string, unknown>) {
  const switches: Record<string, boolean> = {};
  for (const [key, amount] of [['minPEnabled', 'minP'], ['xtcEnabled', 'xtcProbability'], ['dryEnabled', 'dryMultiplier']]) {
    if (values[key] === undefined && values[amount] !== undefined) switches[key] = Number(values[amount]) > 0;
  }
  if (values.dynamicTempEnabled === undefined && values.dynamicTempMin !== undefined && values.dynamicTempMax !== undefined) {
    switches.dynamicTempEnabled = Number(values.dynamicTempMin) > 0 && Number(values.dynamicTempMax) > Number(values.dynamicTempMin);
  }
  return switches;
}
export function applyLocalLlmFromDisk<T extends Record<string, any>>(llm: T, ms: Record<string, any>): { llm: T; applied: number } {
  if (!ms || typeof ms !== 'object') return { llm, applied: 0 };
  const loaded: Record<string, unknown> = {};
  let applied = 0;
  for (const [diskKey, prop, kind] of LLM_DISK_FIELDS) {
    if (!(diskKey in ms)) continue;
    const v = coerce(kind, (ms as Record<string, any>)[diskKey]);
    if (v !== undefined) {
      (llm as Record<string, any>)[prop] = v;
      loaded[prop] = v;
      applied++;
    }
  }
  if ('draft_by_model' in ms && ms.draft_by_model) {
    let rawMap = ms.draft_by_model;
    if (typeof rawMap === 'string') {
      try { rawMap = JSON.parse(rawMap); } catch { rawMap = null; }
    }
    if (rawMap && typeof rawMap === 'object' && !Array.isArray(rawMap)) {
      const clean: Record<string, string> = {};
      for (const [k, v] of Object.entries(rawMap as Record<string, unknown>)) {
        if (typeof k === 'string' && typeof v === 'string' && k.trim() && v.trim()) {
          clean[k] = v;
        }
      }
      (llm as Record<string, any>).draftByModel = clean;
      applied++;
    }
  }
  if (!('llm_speculative_mode' in ms) && loaded.draftEnabled === true) {
    (llm as Record<string, any>).speculativeMode = 'draft';
  }
  Object.assign(llm, inferSamplerSwitches(loaded));
  return { llm, applied };
}
