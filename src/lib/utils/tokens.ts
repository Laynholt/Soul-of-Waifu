import { countTokensExact, countTokensBatchExact } from '../ipc';
import { estimateTokenCount } from './chat-parsers';
const TOKEN_CACHE = new Map<string, number>();
const MAX_CACHE_SIZE = 5000;
const IN_FLIGHT = new Map<string, Promise<number>>();
const LOCAL_TOKENIZE_TIMEOUT_MS = 1500;
const LOCAL_TOKENIZE_CONCURRENCY = 4;

let localTokenizerEndpoint: string | null = null;
let localTokenizerModelKey: string | null = null;
let localProviderGuard: (() => boolean) | null = null;
let cacheGeneration = 0;

type Listener = () => void;
const listeners = new Set<Listener>();
export function onTokenCacheUpdate(fn: Listener): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}
let notifyScheduled = false;
function scheduleNotify() {
  if (notifyScheduled) return;
  notifyScheduled = true;
  const runListeners = () => {
    notifyScheduled = false;
    for (const fn of Array.from(listeners)) {
      try {
        fn();
      } catch {}
    }
  };
  if (typeof requestAnimationFrame !== 'undefined') {
    requestAnimationFrame(runListeners);
  } else if (typeof queueMicrotask !== 'undefined') {
    queueMicrotask(runListeners);
  } else {
    setTimeout(runListeners, 0);
  }
}

export function clearTokenCache(): void {
  cacheGeneration += 1;
  TOKEN_CACHE.clear();
  IN_FLIGHT.clear();
  scheduleNotify();
}

export function setLocalTokenizerProviderGuard(fn: (() => boolean) | null): void {
  localProviderGuard = fn;
}

function normalizeTokenizerBase(endpoint: string | null): string | null {
  const raw = (endpoint || '').trim();
  if (!raw) return null;
  return raw.replace(/\/v1\/chat\/completions\/?$/, '').replace(/\/v1\/?$/, '').replace(/\/+$/, '');
}

export function setLocalTokenizerEndpoint(endpoint: string | null, modelKey?: string | null): void {
  const nextBase = normalizeTokenizerBase(endpoint);
  const nextModel = (modelKey || '').trim() || null;
  const modelChanged = nextModel !== localTokenizerModelKey;
  const endpointChanged = nextBase !== localTokenizerEndpoint;
  localTokenizerEndpoint = nextBase;
  localTokenizerModelKey = nextModel;
  if (modelChanged || (endpointChanged && !nextBase)) {
    clearTokenCache();
  }
}

function activeLocalBase(): string | null {
  if (!localTokenizerEndpoint) return null;
  if (localProviderGuard && !localProviderGuard()) return null;
  return localTokenizerEndpoint;
}

function cacheKeyFor(text: string): string {
  const base = activeLocalBase();
  return base ? `local:${localTokenizerModelKey || base}\0${text}` : `default\0${text}`;
}

async function tokenizeViaLocalServer(baseUrl: string, text: string): Promise<number | null> {
  try {
    const res = await fetch(`${baseUrl}/tokenize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: text, add_special: false }),
      signal: AbortSignal.timeout(LOCAL_TOKENIZE_TIMEOUT_MS),
    });
    if (!res.ok) return null;
    const data = await res.json();
    const tokens = data?.tokens;
    return Array.isArray(tokens) && tokens.length > 0 ? tokens.length : null;
  } catch {
    return null;
  }
}

function getCached(text: string): number | undefined {
  return TOKEN_CACHE.get(cacheKeyFor(text));
}
function putCacheKey(key: string, count: number, gen: number) {
  if (gen !== cacheGeneration) return;
  if (TOKEN_CACHE.size >= MAX_CACHE_SIZE) {
    const iter = TOKEN_CACHE.keys();
    for (let i = 0; i < MAX_CACHE_SIZE / 2; i++) {
      const next = iter.next();
      if (next.done) break;
      TOKEN_CACHE.delete(next.value);
    }
  }
  TOKEN_CACHE.set(key, count);
}
function setCacheKey(key: string, count: number, gen: number) {
  if (gen !== cacheGeneration) return;
  putCacheKey(key, count, gen);
  scheduleNotify();
}
export function countTokensHeuristic(text: string | null | undefined): number {
  return estimateTokenCount(text);
}
const pendingSyncTexts = new Set<string>();
let syncDebounceTimer: ReturnType<typeof setTimeout> | null = null;
function scheduleSyncCount(text: string) {
  const key = cacheKeyFor(text);
  if (TOKEN_CACHE.has(key) || IN_FLIGHT.has(key)) return;
  pendingSyncTexts.add(text);
  if (syncDebounceTimer !== null) return;
  syncDebounceTimer = setTimeout(() => {
    syncDebounceTimer = null;
    const texts = Array.from(pendingSyncTexts);
    pendingSyncTexts.clear();
    if (texts.length === 0) return;
    if (texts.length === 1) {
      void countTokens(texts[0]);
    } else {
      void countTokensBatch(texts);
    }
  }, 150);
}
export function countTokensSync(text: string | null | undefined): number {
  if (!text) return 0;
  const cached = getCached(text);
  if (cached !== undefined) return cached;
  scheduleSyncCount(text);
  return estimateTokenCount(text);
}
export async function countTokens(text: string | null | undefined): Promise<number> {
  if (!text) return 0;
  const cached = getCached(text);
  if (cached !== undefined) return cached;
  const gen = cacheGeneration;
  const key = cacheKeyFor(text);
  const inFlight = IN_FLIGHT.get(key);
  if (inFlight) return inFlight;
  const localBase = activeLocalBase();
  const promise = (async () => {
    if (localBase) {
      const localCount = await tokenizeViaLocalServer(localBase, text);
      if (localCount !== null) {
        setCacheKey(key, localCount, gen);
        return localCount;
      }
    }
    try {
      const exact = await countTokensExact(text);
      if (typeof exact === 'number' && Number.isFinite(exact) && exact > 0) {
        setCacheKey(key, exact, gen);
        return exact;
      }
    } catch {}
    const h = estimateTokenCount(text);
    setCacheKey(key, h, gen);
    return h;
  })().finally(() => {
    IN_FLIGHT.delete(key);
  });
  IN_FLIGHT.set(key, promise);
  return promise;
}
export async function countTokensBatch(texts: string[]): Promise<number[]> {
  if (!texts || texts.length === 0) return [];
  const gen = cacheGeneration;
  const results: Array<number | null> = texts.map((t) => (!t ? 0 : getCached(t) ?? null));
  const missingIndices: number[] = [];
  const missingTexts: string[] = [];
  const missingKeys: string[] = [];
  for (let i = 0; i < texts.length; i++) {
    if (results[i] === null) {
      missingIndices.push(i);
      missingTexts.push(texts[i]);
      missingKeys.push(cacheKeyFor(texts[i]));
    }
  }
  if (missingTexts.length > 0) {
    const localBase = activeLocalBase();
    const fallbackIndices: number[] = [];
    const fallbackTexts: string[] = [];
    const fallbackKeys: string[] = [];

    if (localBase) {
      let cursor = 0;
      let localFailed = false;
      const workerCount = Math.min(LOCAL_TOKENIZE_CONCURRENCY, missingTexts.length);
      const workers = Array.from({ length: workerCount }, async () => {
        while (!localFailed && gen === cacheGeneration) {
          const j = cursor++;
          if (j >= missingTexts.length) break;
          const count = await tokenizeViaLocalServer(localBase, missingTexts[j]);
          if (count !== null) {
            results[missingIndices[j]] = count;
            putCacheKey(missingKeys[j], count, gen);
          } else {
            localFailed = true;
            break;
          }
        }
      });
      await Promise.all(workers);
      for (let j = 0; j < missingIndices.length; j++) {
        if (results[missingIndices[j]] === null) {
          fallbackIndices.push(missingIndices[j]);
          fallbackTexts.push(missingTexts[j]);
          fallbackKeys.push(missingKeys[j]);
        }
      }
    } else {
      fallbackIndices.push(...missingIndices);
      fallbackTexts.push(...missingTexts);
      fallbackKeys.push(...missingKeys);
    }

    if (fallbackTexts.length > 0) {
      try {
        const batchCounts = await countTokensBatchExact(fallbackTexts);
        for (let j = 0; j < fallbackIndices.length; j++) {
          const origIdx = fallbackIndices[j];
          const val = batchCounts[j];
          if (typeof val === 'number' && Number.isFinite(val) && val > 0) {
            results[origIdx] = val;
            putCacheKey(fallbackKeys[j], val, gen);
          } else {
            const h = estimateTokenCount(fallbackTexts[j]);
            results[origIdx] = h;
            putCacheKey(fallbackKeys[j], h, gen);
          }
        }
      } catch {
        for (let j = 0; j < fallbackIndices.length; j++) {
          const origIdx = fallbackIndices[j];
          const h = estimateTokenCount(fallbackTexts[j]);
          results[origIdx] = h;
          putCacheKey(fallbackKeys[j], h, gen);
        }
      }
    }
    if (gen === cacheGeneration) scheduleNotify();
  }
  return results.map((r) => r ?? 0);
}
