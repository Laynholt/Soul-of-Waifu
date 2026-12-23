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

    // Clearing the last per-model binding MUST emit draft_by_model: {} so Rust merge_settings clears disk
    const clearedDisk = ioMod.serializeLocalLlmForDisk({ draftByModel: {} });
    assert.equal('draft_by_model' in clearedDisk, true, 'Empty draftByModel must still emit draft_by_model key');
    assert.deepEqual(clearedDisk.draft_by_model, {});

    const loaded = { speculativeMode: 'off', draftByModel: {}, draftGpuLayers: 99, draftPMin: 0.75 };
    ioMod.applyLocalLlmFromDisk(loaded, disk);
    assert.equal(loaded.speculativeMode, 'ngram-cache');
    assert.equal(loaded.draftGpuLayers, 40);
    assert.equal(loaded.draftPMin, 0.75);
    assert.deepEqual(loaded.draftByModel, { '/models/qwen3.gguf': '/models/qwen3-mtp.gguf' });

    // Explicit empty binding sentinel per model must persist and not be stripped
    const sentinelDisk = ioMod.serializeLocalLlmForDisk({ draftByModel: { '/models/gemma3.gguf': '' } });
    assert.deepEqual(sentinelDisk.draft_by_model, { '/models/gemma3.gguf': '' });
    const sentinelLoaded = { draftByModel: {} };
    ioMod.applyLocalLlmFromDisk(sentinelLoaded, sentinelDisk);
    assert.deepEqual(sentinelLoaded.draftByModel, { '/models/gemma3.gguf': '' });

    // Legacy user with draft_enabled: true and no llm_speculative_mode migrates to 'draft'
    const legacyLoaded = { speculativeMode: 'off', draftEnabled: false };
    ioMod.applyLocalLlmFromDisk(legacyLoaded, { draft_enabled: true });
    assert.equal(legacyLoaded.speculativeMode, 'draft');
    console.log('PASS: test_speculative_settings_roundtrip_and_migration');
  }

  // 4. selectAutoDraft must never auto-select an incompatible sibling MTP file
  {
    assert.equal(typeof modelsMod.selectAutoDraft, 'function', 'selectAutoDraft must be exported');
    const models = [
      { id: 'gemma3', fileName: 'gemma3-12b.gguf', fullPath: '/models/gemma3-12b.gguf', meta: { architecture: 'gemma3' } },
      { id: 'qwen3', fileName: 'qwen3-30b.gguf', fullPath: '/models/qwen3-30b.gguf', meta: { architecture: 'qwen3moe' } },
      { id: 'qwen3-mtp', fileName: 'qwen3-mtp.gguf', fullPath: '/models/qwen3-mtp.gguf', meta: { architecture: 'qwen3' } },
    ];
    assert.equal(
      modelsMod.selectAutoDraft(models, '/models/gemma3-12b.gguf', {}),
      '',
      'gemma3 must not auto-select incompatible qwen3-mtp.gguf from same folder',
    );
    assert.equal(
      modelsMod.selectAutoDraft(models, '/models/qwen3-30b.gguf', {}),
      '/models/qwen3-mtp.gguf',
      'qwen3moe should auto-select compatible qwen3-mtp.gguf',
    );
    console.log('PASS: test_select_auto_draft_checks_arch_compatibility');
  }

  console.log('ALL SPECULATIVE TESTS PASSED (3/3)');
} finally {
  await vite.close();
}
