#!/usr/bin/env node
/**
 * Unit tests for exact local /tokenize counting, cache invalidation on model switch,
 * and fallback on error/timeout (Task 7).
 */
import assert from 'node:assert/strict';
import http from 'node:http';
import { createServer } from 'vite';

const vite = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

let server;
try {
  const mod = await vite.ssrLoadModule('/src/lib/utils/tokens.ts');
  const {
    countTokens,
    countTokensBatch,
    setLocalTokenizerEndpoint,
    clearTokenCache,
    onTokenCacheUpdate,
  } = mod;

  assert.equal(typeof setLocalTokenizerEndpoint, 'function', 'setLocalTokenizerEndpoint must be exported');
  assert.equal(typeof clearTokenCache, 'function', 'clearTokenCache must be exported');

  // Spin up local HTTP server mimicking llama-server POST /tokenize
  let mode = 'modelA';
  let requestCount = 0;
  let maxConcurrent = 0;
  let active = 0;

  server = http.createServer((req, res) => {
    if (req.method === 'POST' && req.url === '/tokenize') {
      active++;
      if (active > maxConcurrent) maxConcurrent = active;
      requestCount++;
      let body = '';
      req.on('data', (chunk) => { body += chunk; });
      req.on('end', () => {
        const reqMode = mode;
        setTimeout(() => {
          active--;
          if (reqMode === 'error') {
            res.writeHead(503, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: 'busy' }));
            return;
          }
          const parsed = JSON.parse(body || '{}');
          const content = String(parsed.content || '');
          // Model A counts words * 3; Model B counts words * 5 to prove cache invalidation
          const words = content.trim().split(/\s+/).filter(Boolean).length;
          const mult = reqMode === 'modelA' ? 3 : 5;
          const tokens = Array.from({ length: words * mult }, (_, i) => i + 1);
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ tokens }));
        }, 15);
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  // 1. Exact counting via /tokenize & caching
  setLocalTokenizerEndpoint(`${baseUrl}/v1/chat/completions`, 'models/a.gguf');
  const n1 = await countTokens('hello local llama server');
  assert.equal(n1, 12, 'Should use /tokenize count (4 words * 3 = 12)');
  const callsAfterFirst = requestCount;
  const n1Cached = await countTokens('hello local llama server');
  assert.equal(n1Cached, 12);
  assert.equal(requestCount, callsAfterFirst, 'Second identical call should hit cache');
  console.log('PASS: test_local_tokenize_exact_and_cached');

  // 2. Model switch invalidates cache and notifies listeners
  let notified = 0;
  const unsub = onTokenCacheUpdate(() => { notified++; });
  mode = 'modelB';
  setLocalTokenizerEndpoint(baseUrl, 'models/b.gguf');
  await new Promise((r) => setTimeout(r, 20));
  assert.ok(notified >= 1, 'Model switch must notify cache listeners');
  const n2 = await countTokens('hello local llama server');
  assert.equal(n2, 20, 'After model switch, new model tokenizer count (4 * 5 = 20) must be returned');
  unsub();
  console.log('PASS: test_model_switch_invalidates_cache');

  // 3. Batch bounded concurrency <= 4
  clearTokenCache();
  maxConcurrent = 0;
  const batchInputs = Array.from({ length: 10 }, (_, i) => `unique sentence number ${i}`);
  const batchCounts = await countTokensBatch(batchInputs);
  assert.deepEqual(batchCounts, Array(10).fill(20));
  assert.ok(maxConcurrent <= 4, `Batch concurrency must be <= 4, got ${maxConcurrent}`);
  console.log('PASS: test_batch_bounded_concurrency');

  // 4. In-flight request from Model A must NOT poison Model B cache after model switch
  {
    clearTokenCache();
    mode = 'modelA';
    setLocalTokenizerEndpoint(baseUrl, 'models/a.gguf');
    const inflightA = countTokens('race condition test text');
    // Wait briefly so the request hits the server under modelA, then switch while response is in flight
    await new Promise((r) => setTimeout(r, 5));
    mode = 'modelB';
    setLocalTokenizerEndpoint(baseUrl, 'models/b.gguf');
    await inflightA;
    const countB = await countTokens('race condition test text');
    assert.equal(countB, 20, `Model B must get its own count (20), not stale Model A count (${countB})`);
    console.log('PASS: test_inflight_request_does_not_poison_new_model_cache');
  }

  // 5. Transparent fallback when /tokenize returns 503 (no crash, stops hammering server)
  clearTokenCache();
  mode = 'error';
  requestCount = 0;
  const fbSingle = await countTokens('fallback test string when server is busy');
  assert.ok(fbSingle > 0, 'Single count must fall back to heuristic/tiktoken on HTTP error');
  requestCount = 0;
  const fbBatch = await countTokensBatch(
    Array.from({ length: 8 }, (_, i) => `fallback batch item ${i}`),
  );
  assert.equal(fbBatch.length, 8);
  assert.ok(fbBatch.every((c) => c > 0), 'Every batch item must fall back cleanly');
  assert.ok(requestCount <= 4, `Should stop dispatching after first failure, saw ${requestCount} calls`);
  console.log('PASS: test_fallback_on_error_without_cascading_requests');

  setLocalTokenizerEndpoint(null, null);
  console.log('ALL LOCAL TOKENIZER TESTS PASSED (4/4)');
} finally {
  if (server) await new Promise((resolve) => server.close(resolve));
  await vite.close();
}
