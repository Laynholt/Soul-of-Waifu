#!/usr/bin/env node
/**
 * Unit tests for KV-cache-friendly prompt prefix stabilization (Task 3).
 * Loads the real TypeScript module through Vite SSR so Svelte rune imports resolve cleanly.
 */
import assert from 'node:assert/strict';
import { createServer } from 'vite';

const vite = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

try {
  const { buildAssembledPrompt } = await vite.ssrLoadModule('/src/lib/utils/prompt-engine.ts');

  const baseInput = {
    characterName: 'Akari',
    userName: 'Traveler',
    userDescription: 'A curious mapmaker',
    characterInformation: 'Akari is an archivist in the floating citadel of Aurelia.',
    systemPrompt: 'Stay in character and reply vividly.',
    scenario: 'Evening inside the Observatory Deck.',
    selectedPresetId: 'Default',
    selectedPersonaId: 'None',
    selectedLorebooks: ['world'],
    personas: {},
    presets: {},
    globalAuthorNotes: 'Keep prose grounded and atmospheric.',
    chatAuthorNote: null,
    sowVariables: [
      {
        id: 'mood',
        name: 'mood',
        owner: 'character',
        prompt_template: 'Current mood: {value}',
        default: 'calm',
      },
    ],
    variablesState: { mood: 'curious' },
    summaryText: 'Akari and Traveler met at the Observatory Deck.',
    history: [],
    pendingUserText: 'Hello Akari, tell me about the compass.',
    lorebooks: {
      world: {
        name: 'World',
        entries: [
          {
            name: 'Always-On Citadel',
            constant: true,
            trigger_type: 'always_on',
            content: 'Aurelia floats above the cloud sea on brass resonance spires.',
          },
          {
            name: 'Compass Lore',
            keys: ['compass'],
            trigger_type: 'keyword',
            content: 'The Brass Compass points toward unstable resonance crystals.',
          },
          {
            name: 'Lantern Lore',
            keys: ['lantern'],
            trigger_type: 'keyword',
            content: 'Signal lanterns flicker amber before a cloudstorm arrives.',
          },
        ],
      },
    },
    directorNote: '',
    contextSize: 8192,
    extraSystemBlocks: ['--- [SOUL MEMORY] ---\nTurn 1 recalled: Traveler asked about maps.'],
    providerStyle: 'openai',
    timeContext: { nowMs: 1766500000000, tzOffsetMin: 0 },
  };

  function textOf(content) {
    if (typeof content === 'string') return content;
    return content.map((p) => (p.type === 'text' ? p.text : '')).join('\n');
  }

  // Test 1: Byte-identical top system prefix & history across turns when volatile blocks change
  {
    const turn1 = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: true,
    });
    const turn2 = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: true,
      variablesState: { mood: 'excited' },
      extraSystemBlocks: ['--- [SOUL MEMORY] ---\nTurn 2 recalled: Traveler spotted amber lanterns.'],
      history: [
        { role: 'user', content: 'Hello Akari, tell me about the compass.', seq: 1 },
        { role: 'assistant', content: 'It is resting on the brass lectern beside the star charts.', seq: 2 },
      ],
      pendingUserText: 'Look outside — is that a signal lantern?',
    });
    const turn3 = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: true,
      variablesState: { mood: 'focused' },
      extraSystemBlocks: ['--- [SOUL MEMORY] ---\nTurn 3 recalled: Cloudstorm approaching.'],
      history: [
        { role: 'user', content: 'Hello Akari, tell me about the compass.', seq: 1 },
        { role: 'assistant', content: 'It is resting on the brass lectern beside the star charts.', seq: 2 },
        { role: 'user', content: 'Look outside — is that a signal lantern?', seq: 3 },
        { role: 'assistant', content: 'Yes, amber light means a cloudstorm is rolling in.', seq: 4 },
      ],
      pendingUserText: 'Should we seal the observatory shutters?',
    });

    assert.equal(turn1.messages[0].role, 'system');
    assert.equal(turn2.messages[0].role, 'system');
    assert.equal(
      turn1.messages[0].content,
      turn2.messages[0].content,
      'Turn 1 and Turn 2 top system prefix must be byte-identical',
    );
    assert.equal(
      turn2.messages[0].content,
      turn3.messages[0].content,
      'Turn 2 and Turn 3 top system prefix must be byte-identical',
    );
    // Always-on lore stays in stable prefix
    assert.match(textOf(turn1.messages[0].content), /Aurelia floats above the cloud sea/);
    // History turns 1..2 are byte-identical between turn2 and turn3
    assert.deepEqual(turn2.messages[1], turn3.messages[1], 'History turn 1 must stay byte-identical');
    assert.deepEqual(turn2.messages[2], turn3.messages[2], 'History turn 2 must stay byte-identical');
    console.log('PASS: test_prefix_identical_across_turns_when_state_memory_lore_change');
  }

  // Test 2: Volatile blocks (state, RAG memory, dynamic lore) are present in tail and NOT dropped
  {
    const res = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: true,
      variablesState: { mood: 'excited' },
      extraSystemBlocks: ['--- [SOUL MEMORY] ---\nUnique memory marker #7742'],
      history: [
        { role: 'user', content: 'Earlier question.', seq: 1 },
        { role: 'assistant', content: 'Earlier answer.', seq: 2 },
      ],
      pendingUserText: 'Tell me about the lantern.',
    });
    const topSys = textOf(res.messages[0].content);
    const tailText = res.messages.slice(1).map((m) => textOf(m.content)).join('\n');
    const lastUser = textOf(res.messages.at(-1).content);

    assert.doesNotMatch(topSys, /Current mood: excited/, 'Volatile state must not be in top system');
    assert.doesNotMatch(topSys, /Unique memory marker #7742/, 'Volatile RAG memory must not be in top system');
    assert.doesNotMatch(topSys, /Signal lanterns flicker amber/, 'Dynamic keyword lore must not be in top system');

    assert.match(tailText, /Current mood: excited/, 'Volatile state must be present in tail');
    assert.match(tailText, /Unique memory marker #7742/, 'Volatile RAG memory must be present in tail');
    assert.match(tailText, /Signal lanterns flicker amber/, 'Dynamic keyword lore must be present in tail');
    assert.match(lastUser, /Tell me about the lantern\./, 'Pending user text must remain in final user message');
    assert.ok(res.breakdown.state > 0, 'breakdown.state token count preserved');
    assert.ok(res.breakdown.memory > 0, 'breakdown.memory token count preserved');
    assert.ok(res.breakdown.lore_active > 0, 'breakdown.lore_active token count preserved');
    console.log('PASS: test_volatile_blocks_present_in_tail');
  }

  // Test 3: Empty history and Anthropic strict role alternation (no consecutive system messages)
  {
    for (const style of ['openai', 'anthropic']) {
      const res = buildAssembledPrompt({
        ...baseInput,
        loreState: {},
        cacheFriendlyTail: true,
        providerStyle: style,
        history: [],
      });
      for (let i = 1; i < res.messages.length; i++) {
        assert.notEqual(
          res.messages[i - 1].role === 'system' && res.messages[i].role === 'system',
          true,
          `Must not produce consecutive system messages (${style})`,
        );
      }
      const firstNonSystem = res.messages.find((m) => m.role !== 'system');
      assert.equal(firstNonSystem?.role, 'user', `First non-system message must be user (${style})`);
      if (style === 'anthropic') {
        const nonSystem = res.messages.filter((m) => m.role !== 'system');
        assert.equal(
          res.messages.filter((m) => m.role === 'system').length,
          1,
          'Anthropic must have at most one top system message',
        );
        for (let i = 1; i < nonSystem.length; i++) {
          assert.notEqual(nonSystem[i - 1].role, nonSystem[i].role, 'Anthropic roles must strictly alternate');
        }
      }
    }
    console.log('PASS: test_empty_history_and_anthropic_alternation');
  }

  // Test 4: Legacy mode (cacheFriendlyTail: false / omitted) unchanged
  {
    const res = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: false,
    });
    const topSys = textOf(res.messages[0].content);
    assert.match(topSys, /Current mood: curious/, 'Legacy mode keeps state in top system');
    assert.match(topSys, /Turn 1 recalled/, 'Legacy mode keeps memory in top system');
    assert.match(topSys, /Brass Compass points toward/, 'Legacy mode keeps dynamic lore in top system');
    console.log('PASS: test_legacy_mode_unchanged');
  }

  // Test 5: Time macros in system/author blocks do not bust top prefix across minutes, and budget accounts for tail wrapper
  {
    const t1 = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: true,
      systemPrompt: 'Stay in character. Clock: {{current_time}}.',
      timeContext: { nowMs: 1766500000000, tzOffsetMin: 0 },
    });
    const t2 = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: true,
      systemPrompt: 'Stay in character. Clock: {{current_time}}.',
      timeContext: { nowMs: 1766500600000, tzOffsetMin: 0 }, // +10 minutes later
    });
    assert.equal(
      t1.messages[0].content,
      t2.messages[0].content,
      'Top system prefix must stay byte-identical even when {{current_time}} changes',
    );
    assert.notEqual(
      textOf(t1.messages.at(-1).content),
      textOf(t2.messages.at(-1).content),
      'Current time must still be delivered in the volatile tail block',
    );
    const legacyBudget = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: false,
      contextSize: 8192,
    });
    const tailBudget = buildAssembledPrompt({
      ...baseInput,
      loreState: {},
      cacheFriendlyTail: true,
      contextSize: 8192,
    });
    assert.ok(
      tailBudget.breakdown.total_fitted > legacyBudget.breakdown.total_fitted,
      'Tail mode breakdown.total_fitted must account for [SCENE CONTEXT] wrapper and split lore header overhead',
    );
    console.log('PASS: test_time_macro_prefix_stability_and_budget_accounting');
  }

  console.log('ALL PROMPT CACHE TESTS PASSED (5/5)');
} finally {
  await vite.close();
}
