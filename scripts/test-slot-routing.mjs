#!/usr/bin/env node
/**
 * Unit tests for Local LLM explicit prompt caching & slot isolation (Task 4).
 */
import assert from 'node:assert/strict';
import { createServer } from 'vite';

const vite = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

try {
  const mod = await vite.ssrLoadModule('/src/lib/api/chat-client.ts');
  const { buildLocalExtraBody, applyLocalSlotAndCache, fetchLocalProps, resetLocalPropsCache } = mod;

  assert.equal(typeof applyLocalSlotAndCache, 'function', 'applyLocalSlotAndCache must be exported');
  assert.equal(typeof fetchLocalProps, 'function', 'fetchLocalProps must be exported');
  assert.equal(typeof resetLocalPropsCache, 'function', 'resetLocalPropsCache must be exported');

  // 1. buildLocalExtraBody enables cache_prompt: true
  {
    const { extra } = buildLocalExtraBody({ enableAdvancedSampling: false }, 512);
    assert.equal(extra.cache_prompt, true, 'buildLocalExtraBody must emit cache_prompt: true');
    console.log('PASS: test_build_local_extra_body_cache_prompt');
  }

  // 2. Interactive Local LLM payload has cache_prompt: true and id_slot: 0 when totalSlots === 2
  {
    const dualProps = { vision: false, totalSlots: 2, nCtx: 8192, fetchedAt: Date.now() };
    const out = applyLocalSlotAndCache({ model: 'local', messages: [] }, 'Local LLM', dualProps, 'interactive');
    assert.equal(out.cache_prompt, true);
    assert.equal(out.id_slot, 0);

    const singleProps = { vision: false, totalSlots: 1, nCtx: 8192, fetchedAt: Date.now() };
    const outSingle = applyLocalSlotAndCache({ model: 'local', messages: [] }, 'Local LLM', singleProps, 'interactive');
    assert.equal(outSingle.cache_prompt, true);
    assert.equal('id_slot' in outSingle, false, 'Must omit id_slot when totalSlots < 2');
    console.log('PASS: test_interactive_slot_routing');
  }

  // 3. Background sendSummaryDetailed payload has id_slot: 1 on dual-slot and omits id_slot on single-slot
  {
    const dualProps = { vision: false, totalSlots: 2, nCtx: 8192, fetchedAt: Date.now() };
    const bgDual = applyLocalSlotAndCache({ model: 'local', messages: [] }, 'Local LLM', dualProps, 'background');
    assert.equal(bgDual.cache_prompt, false);
    assert.equal(bgDual.id_slot, 1);

    const singleProps = { vision: false, totalSlots: 1, nCtx: 8192, fetchedAt: Date.now() };
    const bgSingle = applyLocalSlotAndCache({ model: 'local', messages: [] }, 'Local LLM', singleProps, 'background');
    assert.equal(bgSingle.cache_prompt, false);
    assert.equal('id_slot' in bgSingle, false, 'Background call must omit id_slot when totalSlots === 1');

    const bgNull = applyLocalSlotAndCache({ model: 'local', messages: [] }, 'Local LLM', null, 'background');
    assert.equal('id_slot' in bgNull, false, 'Background call must omit id_slot when /props unavailable');
    console.log('PASS: test_background_slot_isolation');
  }

  // 4. Non-local providers NEVER receive cache_prompt or id_slot
  {
    const dualProps = { vision: true, totalSlots: 2, nCtx: 8192, fetchedAt: Date.now() };
    for (const provider of ['Open AI', 'Anthropic', 'OpenRouter', 'DeepSeek', 'Gemini', 'Z.AI']) {
      for (const role of ['interactive', 'background']) {
        const out = applyLocalSlotAndCache({ model: 'gpt-4o', messages: [] }, provider, dualProps, role);
        assert.equal('cache_prompt' in out, false, `${provider} must never receive cache_prompt`);
        assert.equal('id_slot' in out, false, `${provider} must never receive id_slot`);
      }
    }
    console.log('PASS: test_cloud_providers_untouched');
  }

  console.log('ALL SLOT ROUTING TESTS PASSED (4/4)');
} finally {
  await vite.close();
}
