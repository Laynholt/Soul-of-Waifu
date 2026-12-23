#!/usr/bin/env node
/**
 * Unit tests for speculative decoding architecture guard & per-model draft persistence (Task 7b).
 */
import assert from 'node:assert/strict';
import { createServer } from 'vite';

const vite = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

try {
  const modelsMod = await vite.ssrLoadModule('/src/lib/stores/models.svelte.ts');
  const ioMod = await vite.ssrLoadModule('/src/lib/utils/llm-settings-io.ts');

  assert.equal(typeof modelsMod.isDraftArchCompatible, 'function', 'isDraftArchCompatible must be exported');

  // 1. Compatible architectures
  assert.equal(modelsMod.isDraftArchCompatible('qwen3moe', 'qwen3'), true);
  assert.equal(modelsMod.isDraftArchCompatible('qwen3', 'qwen3_mtp'), true);
  assert.equal(modelsMod.isDraftArchCompatible('llama', 'llama'), true);
  assert.equal(modelsMod.isDraftArchCompatible(undefined, 'qwen3'), true, 'Unknown arch should not false-block');
  assert.equal(modelsMod.isDraftArchCompatible('gemma3', null), true, 'Unknown draft arch should not false-block');

  // 2. Incompatible architectures must be blocked
  assert.equal(modelsMod.isDraftArchCompatible('gemma3', 'qwen3'), false);
  assert.equal(modelsMod.isDraftArchCompatible('llama', 'qwen3moe'), false);
  assert.equal(modelsMod.isDraftArchCompatible('qwen2', 'qwen3'), false);
  console.log('PASS: test_draft_arch_compatibility_guard');

  // 3. Persistence of speculativeMode, draftByModel, draftGpuLayers, draftPMin + legacy upgrade
  {
    const disk = ioMod.serializeLocalLlmForDisk({
      speculativeMode: 'ngram-cache',
      draftGpuLayers: 40,
      draftPMin: 0.75,
      draftByModel: { '/models/qwen3.gguf': '/models/qwen3-mtp.gguf' },
    });
    assert.equal(disk.llm_speculative_mode, 'ngram-cache');
    assert.equal(disk.llm_draft_gpu_layers, 40);
    assert.equal(disk.llm_draft_p_min, 0.75);
    assert.ok(disk.draft_by_model, 'draft_by_model must serialize when non-empty');

    const loaded = { speculativeMode: 'off', draftByModel: {}, draftGpuLayers: 99, draftPMin: 0.75 };
    ioMod.applyLocalLlmFromDisk(loaded, disk);
    assert.equal(loaded.speculativeMode, 'ngram-cache');
    assert.equal(loaded.draftGpuLayers, 40);
    assert.equal(loaded.draftPMin, 0.75);
    assert.deepEqual(loaded.draftByModel, { '/models/qwen3.gguf': '/models/qwen3-mtp.gguf' });

    // Legacy user with draft_enabled: true and no llm_speculative_mode migrates to 'draft'
    const legacyLoaded = { speculativeMode: 'off', draftEnabled: false };
    ioMod.applyLocalLlmFromDisk(legacyLoaded, { draft_enabled: true });
    assert.equal(legacyLoaded.speculativeMode, 'draft');
    console.log('PASS: test_speculative_settings_roundtrip_and_migration');
  }

  console.log('ALL SPECULATIVE TESTS PASSED (2/2)');
} finally {
  await vite.close();
}
