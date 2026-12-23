#!/usr/bin/env node
/**
 * Reproducible Before/After benchmark harness for Soul-of-Waifu local llama-server.
 * Zero external dependencies (Node >= 20 built-in fetch + node:child_process + node:fs).
 */
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';

const USAGE = `Usage:
  node scripts/bench-local-llm.mjs [options]
  node scripts/bench-local-llm.mjs --compare <before.json> <after.json>

Options:
  --endpoint <url>     llama-server base URL (default: http://127.0.0.1:48596)
  --label <name>       Run label stored in report (default: run)
  --layout <top|tail>  Volatile RP block placement: top (legacy) or tail (optimized) (default: top)
  --bg-slot <0|1|none> Slot used for interleaved background summary call (default: 0)
  --turns <n>          Number of RP turns in Scenario A (default: 5)
  --max-tokens <n>     Max generated tokens per turn (default: 64)
  --temperature <f>    Sampling temperature (default: 0.7)
  --out <file>         Write JSON benchmark report to <file>
  --compare <a> <b>    Print Markdown delta table comparing two JSON reports
  --help, -h           Show this help text
`;

function parseArgs(argv) {
  const opts = {
    endpoint: 'http://127.0.0.1:48596',
    label: 'run',
    layout: 'top',
    bgSlot: '0',
    turns: 5,
    maxTokens: 64,
    temperature: 0.7,
    out: null,
    compare: null,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      opts.help = true;
    } else if (arg === '--endpoint' && argv[i + 1]) {
      opts.endpoint = argv[++i].replace(/\/+$/, '');
    } else if (arg === '--label' && argv[i + 1]) {
      opts.label = argv[++i];
    } else if (arg === '--layout' && argv[i + 1]) {
      opts.layout = argv[++i];
    } else if (arg === '--bg-slot' && argv[i + 1]) {
      opts.bgSlot = argv[++i];
    } else if (arg === '--turns' && argv[i + 1]) {
      opts.turns = Math.max(2, Number.parseInt(argv[++i], 10) || 5);
    } else if (arg === '--max-tokens' && argv[i + 1]) {
      opts.maxTokens = Math.max(8, Number.parseInt(argv[++i], 10) || 64);
    } else if (arg === '--temperature' && argv[i + 1]) {
      const t = Number.parseFloat(argv[++i]);
      if (Number.isFinite(t) && t >= 0) opts.temperature = t;
    } else if (arg === '--out' && argv[i + 1]) {
      opts.out = argv[++i];
    } else if (arg === '--compare' && argv[i + 1] && argv[i + 2]) {
      opts.compare = [argv[++i], argv[++i]];
    }
  }
  return opts;
}

function queryNvidiaVramMiB() {
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-gpu=memory.used', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', timeout: 3000, stdio: ['ignore', 'pipe', 'ignore'] },
    );
    const values = out
      .split(/\r?\n/)
      .map((s) => Number.parseFloat(s.trim()))
      .filter((n) => Number.isFinite(n));
    return values.length > 0 ? Math.round(values.reduce((a, b) => a + b, 0)) : null;
  } catch {
    return null;
  }
}

function buildStaticSystemPrompt() {
  const base = [
    'You are Akari, an observant, warm-hearted archivist living in the floating clockwork citadel of Aurelia.',
    'Stay strictly in character, respond concisely in 2-4 sentences, and weave subtle sensory details into every reply.',
    'World lore & rules:',
  ];
  const entries = [];
  for (let i = 1; i <= 32; i++) {
    entries.push(
      `[Lore #${i}] The Lantern Guild maintains the Brass Aqueduct sector ${i}, calibrating resonance crystals each dusk to keep the outer spires aloft above the cloud sea while cataloging traveler journals in velvet-bound ledgers.`,
    );
  }
  return [...base, ...entries].join('\n');
}

function buildVolatileBlock(turnIndex) {
  const moods = ['curious', 'thoughtful', 'amused', 'focused', 'nostalgic'];
  const locations = ['Observatory Deck', 'East Reading Room', 'Lantern Gallery', 'Tea Alcove', 'Clockwork Bridge'];
  const mood = moods[(turnIndex - 1) % moods.length];
  const loc = locations[(turnIndex - 1) % locations.length];
  const ts = `2026-12-23 18:${String(10 + turnIndex * 3).padStart(2, '0')}`;
  return [
    '[SCENE CONTEXT — CURRENT TURN]',
    `Current time: ${ts}`,
    `[STATE] location="${loc}"; mood="${mood}"; trust=${45 + turnIndex * 2}; turn=${turnIndex}`,
    `[MEMORY] Turn ${turnIndex} recall: Traveler previously mentioned searching for ledger #${100 + turnIndex} near the ${loc}.`,
    `[DYNAMIC LORE] Sector ${turnIndex} chimes softly whenever the evening barometer shifts.`,
  ].join('\n');
}

const USER_TURNS = [
  'Good evening, Akari. Did the evening courier drop off the brass compass case yet?',
  'Can we check the ledger index for any ship logs mentioning the northern cloud ridge?',
  'That reminds me — how long has the resonance spire been humming at this pitch?',
  'Let us step onto the balcony for a moment. Do you see the signal lanterns flickering?',
  'Before we wrap up tonight, what single entry in the archive still puzzles you most?',
];

async function fetchProps(endpoint) {
  try {
    const res = await fetch(`${endpoint}/props`, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) return null;
    const data = await res.json();
    return {
      totalSlots: Number(data?.total_slots) || 1,
      nCtx: Number(data?.default_generation_settings?.n_ctx) || null,
      vision: typeof data?.modalities?.vision === 'boolean' ? data.modalities.vision : null,
      modelPath: data?.model_path ?? null,
    };
  } catch {
    return null;
  }
}

async function runStreamingChat(endpoint, payload) {
  const t0 = performance.now();
  let ttftMs = null;
  let content = '';
  let timings = null;
  let usage = null;
  let streamError = null;

  const res = await fetch(`${endpoint}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...payload, stream: true }),
    signal: AbortSignal.timeout(180_000),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`HTTP ${res.status} from /v1/chat/completions: ${errText.slice(0, 300)}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      const raw = line.slice(5).trim();
      if (!raw || raw === '[DONE]') continue;
      try {
        const chunk = JSON.parse(raw);
        if (chunk.error) {
          streamError =
            typeof chunk.error === 'string'
              ? chunk.error
              : (chunk.error.message || JSON.stringify(chunk.error));
        }
        if (chunk.timings) timings = chunk.timings;
        if (chunk.usage) usage = chunk.usage;
        const delta = chunk.choices?.[0]?.delta;
        const piece = delta?.content || delta?.reasoning_content || '';
        if (piece) {
          if (ttftMs === null) ttftMs = performance.now() - t0;
          content += piece;
        }
      } catch {
        // ignore partial non-JSON lines
      }
    }
  }
  if (streamError) {
    throw new Error(`llama-server SSE error: ${streamError}`);
  }
  if (!content && !timings) {
    throw new Error('llama-server returned an empty SSE stream with no tokens or timings');
  }
  const totalMs = performance.now() - t0;
  const cacheN = Number.isFinite(timings?.cache_n) ? timings.cache_n : 0;
  const promptN = Number.isFinite(timings?.prompt_n) ? timings.prompt_n : 0;
  const denom = cacheN + promptN;
  const cacheHitRatio = denom > 0 ? cacheN / denom : null;

  return {
    content: content.trim(),
    ttftMs: ttftMs !== null ? Math.round(ttftMs * 10) / 10 : Math.round(totalMs * 10) / 10,
    totalMs: Math.round(totalMs * 10) / 10,
    cache_n: cacheN,
    prompt_n: promptN,
    cacheHitRatio: cacheHitRatio !== null ? Math.round(cacheHitRatio * 10000) / 10000 : null,
    prompt_ms: Number.isFinite(timings?.prompt_ms) ? Math.round(timings.prompt_ms * 10) / 10 : null,
    prompt_per_second: Number.isFinite(timings?.prompt_per_second)
      ? Math.round(timings.prompt_per_second * 100) / 100
      : null,
    predicted_n: Number.isFinite(timings?.predicted_n) ? timings.predicted_n : (usage?.completion_tokens ?? null),
    predicted_per_second: Number.isFinite(timings?.predicted_per_second)
      ? Math.round(timings.predicted_per_second * 100) / 100
      : null,
  };
}

async function runTokenizeCheck(endpoint) {
  const fixture =
    'Привет, Акари! Проверь, пожалуйста, архивный журнал #104 в Восточной галерее. ' +
    'The brass barometer dropped by 4.2 hPa while the resonance crystals hummed softly across Aurelia.';
  const heuristic = Math.ceil(fixture.length / 3.5);
  try {
    const t0 = performance.now();
    const res = await fetch(`${endpoint}/tokenize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: fixture, add_special: false }),
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) return { supported: false, heuristic, exact: null, errorPct: null, latencyMs: null };
    const data = await res.json();
    const exact = Array.isArray(data?.tokens) ? data.tokens.length : null;
    const latencyMs = Math.round((performance.now() - t0) * 10) / 10;
    const errorPct =
      exact && exact > 0 ? Math.round((Math.abs(heuristic - exact) / exact) * 10000) / 100 : null;
    return { supported: exact !== null, heuristic, exact, errorPct, latencyMs };
  } catch {
    return { supported: false, heuristic, exact: null, errorPct: null, latencyMs: null };
  }
}

function median(values) {
  const nums = values.filter((v) => typeof v === 'number' && Number.isFinite(v)).sort((a, b) => a - b);
  if (nums.length === 0) return null;
  const mid = Math.floor(nums.length / 2);
  return nums.length % 2 === 1 ? nums[mid] : Math.round(((nums[mid - 1] + nums[mid]) / 2) * 100) / 100;
}

function summarizeReport(turns, vramMiB) {
  const warm = turns.slice(1);
  return {
    turn1TtftMs: turns[0]?.ttftMs ?? null,
    medianWarmTtftMs: median(warm.map((t) => t.ttftMs)),
    medianWarmCacheHitRatio: median(warm.map((t) => t.cacheHitRatio)),
    postBgTurnTtftMs: turns[3]?.ttftMs ?? null,
    postBgTurnCacheHitRatio: turns[3]?.cacheHitRatio ?? null,
    medianPromptTps: median(turns.map((t) => t.prompt_per_second)),
    medianGenTps: median(turns.map((t) => t.predicted_per_second)),
    vramMiB,
  };
}

function fmtDelta(before, after, lowerIsBetter = false) {
  if (before === null || after === null || before === undefined || after === undefined) {
    return 'n/a';
  }
  if (before === 0) {
    if (after === 0) return '0.0% (~)';
    const marker = lowerIsBetter ? (after < 0 ? 'better' : 'worse') : (after > 0 ? 'better' : 'worse');
    return `${after > 0 ? '+∞' : '-∞'} (${marker})`;
  }
  const pct = ((after - before) / Math.abs(before)) * 100;
  const sign = pct > 0 ? '+' : '';
  const good = lowerIsBetter ? pct < 0 : pct > 0;
  const marker = Math.abs(pct) < 0.5 ? '~' : good ? 'better' : 'worse';
  return `${sign}${pct.toFixed(1)}% (${marker})`;
}

function compareReports(beforePath, afterPath) {
  const before = JSON.parse(readFileSync(beforePath, 'utf8'));
  const after = JSON.parse(readFileSync(afterPath, 'utf8'));
  const b = before.summary ?? {};
  const a = after.summary ?? {};
  const rows = [
    ['Turn 1 TTFT (ms)', b.turn1TtftMs, a.turn1TtftMs, true],
    ['Median Warm TTFT (Turns 2..N, ms)', b.medianWarmTtftMs, a.medianWarmTtftMs, true],
    ['Post-BG Turn 4 TTFT (ms)', b.postBgTurnTtftMs, a.postBgTurnTtftMs, true],
    [
      'Median Warm KV-Cache Hit Ratio',
      b.medianWarmCacheHitRatio != null ? `${(b.medianWarmCacheHitRatio * 100).toFixed(1)}%` : null,
      a.medianWarmCacheHitRatio != null ? `${(a.medianWarmCacheHitRatio * 100).toFixed(1)}%` : null,
      false,
      b.medianWarmCacheHitRatio,
      a.medianWarmCacheHitRatio,
    ],
    [
      'Post-BG Turn 4 KV-Cache Hit Ratio',
      b.postBgTurnCacheHitRatio != null ? `${(b.postBgTurnCacheHitRatio * 100).toFixed(1)}%` : null,
      a.postBgTurnCacheHitRatio != null ? `${(a.postBgTurnCacheHitRatio * 100).toFixed(1)}%` : null,
      false,
      b.postBgTurnCacheHitRatio,
      a.postBgTurnCacheHitRatio,
    ],
    ['Median Prefill Speed (pp t/s)', b.medianPromptTps, a.medianPromptTps, false],
    ['Median Generation Speed (tg t/s)', b.medianGenTps, a.medianGenTps, false],
    ['VRAM Used (MiB)', b.vramMiB, a.vramMiB, true],
  ];

  const lines = [
    `# Local LLM Benchmark Comparison: \`${before.label}\` vs \`${after.label}\``,
    '',
    `- **Before:** layout=\`${before.layout}\`, bgSlot=\`${before.bgSlot}\`, totalSlots=\`${before.props?.totalSlots ?? '?'}\`, nCtx=\`${before.props?.nCtx ?? '?'}\``,
    `- **After:** layout=\`${after.layout}\`, bgSlot=\`${after.bgSlot}\`, totalSlots=\`${after.props?.totalSlots ?? '?'}\`, nCtx=\`${after.props?.nCtx ?? '?'}\``,
    '',
    '| Metric | Before | After | Delta |',
    '| --- | ---: | ---: | ---: |',
  ];
  for (const [name, bDisp, aDisp, lowerBetter, bRaw, aRaw] of rows) {
    const bv = bRaw !== undefined ? bRaw : bDisp;
    const av = aRaw !== undefined ? aRaw : aDisp;
    lines.push(`| ${name} | ${bDisp ?? 'n/a'} | ${aDisp ?? 'n/a'} | ${fmtDelta(bv, av, lowerBetter)} |`);
  }
  console.log(lines.join('\n'));
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(USAGE);
    process.exit(0);
  }
  if (opts.compare) {
    compareReports(opts.compare[0], opts.compare[1]);
    process.exit(0);
  }

  const props = await fetchProps(opts.endpoint);
  if (!props) {
    console.error(`Failed to reach llama-server /props at ${opts.endpoint}. Ensure local server is running.`);
    process.exit(1);
  }

  const vramBefore = queryNvidiaVramMiB();
  const staticSystem = buildStaticSystemPrompt();
  const history = [];
  const turnResults = [];
  let bgResult = null;

  for (let i = 1; i <= opts.turns; i++) {
    // Interleave a background summary/memory call between Turn 3 and Turn 4
    if (i === 4 && opts.bgSlot !== 'none') {
      const bgPayload = {
        model: 'local',
        max_tokens: 48,
        temperature: 0.2,
        messages: [
          {
            role: 'system',
            content: 'Summarize the key facts from the conversation transcript below in 2 bullet points.',
          },
          {
            role: 'user',
            content: history.map((m) => `${m.role}: ${m.content}`).join('\n'),
          },
        ],
      };
      const bgSlotNum = Number.parseInt(opts.bgSlot, 10);
      if (Number.isInteger(bgSlotNum) && bgSlotNum >= 0 && bgSlotNum < props.totalSlots) {
        bgPayload.id_slot = bgSlotNum;
        bgPayload.cache_prompt = bgSlotNum === 0;
      }
      bgResult = await runStreamingChat(opts.endpoint, bgPayload);
    }

    const volatileBlock = buildVolatileBlock(i);
    const userMsg = USER_TURNS[(i - 1) % USER_TURNS.length];
    const messages =
      opts.layout === 'tail'
        ? [
            { role: 'system', content: staticSystem },
            ...history,
            { role: 'user', content: `${volatileBlock}\n[/SCENE CONTEXT]\n\n${userMsg}` },
          ]
        : [
            { role: 'system', content: `${staticSystem}\n\n${volatileBlock}` },
            ...history,
            { role: 'user', content: userMsg },
          ];

    const payload = {
      model: 'local',
      max_tokens: opts.maxTokens,
      temperature: opts.temperature,
      cache_prompt: true,
      messages,
    };
    if (props.totalSlots >= 2) {
      payload.id_slot = 0;
    }

    const res = await runStreamingChat(opts.endpoint, payload);
    turnResults.push({ turn: i, ...res, contentPreview: res.content.slice(0, 80) });
    history.push({ role: 'user', content: userMsg });
    history.push({ role: 'assistant', content: res.content || 'I see, let us check the archive.' });
  }

  const tokenize = await runTokenizeCheck(opts.endpoint);
  const vramAfter = queryNvidiaVramMiB();
  const vramMiB = vramAfter ?? vramBefore;
  const summary = summarizeReport(turnResults, vramMiB);

  const report = {
    timestamp: new Date().toISOString(),
    label: opts.label,
    endpoint: opts.endpoint,
    layout: opts.layout,
    bgSlot: opts.bgSlot,
    props,
    vramBeforeMiB: vramBefore,
    vramAfterMiB: vramAfter,
    summary,
    backgroundCall: bgResult,
    turns: turnResults.map(({ content, ...rest }) => rest),
    tokenize,
  };

  if (opts.out) {
    writeFileSync(opts.out, JSON.stringify(report, null, 2), 'utf8');
    console.log(`Saved benchmark report to ${opts.out}`);
  }
  console.log(JSON.stringify({ label: report.label, props, summary, tokenize }, null, 2));
}

main().catch((err) => {
  console.error(err?.stack || String(err));
  process.exit(1);
});
