#!/usr/bin/env node
/*
 * PR #9 Layer 1 (HAP-01 ~ HAP-21) 全量回归测试（纯 host Node 22.6+ / Node 24 执行）
 * 直接加载 entry/src/main/ets 真实源码，配合轻量 HarmonyOS Kit Mock 验证所有 21 项缺陷修复。
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as nodeModule from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const { stripTypeScriptTypes } = nodeModule;
if (typeof stripTypeScriptTypes !== 'function') {
  console.error(
    `Error: ${process.argv[1]} requires Node.js >= 22.6.0 (module.stripTypeScriptTypes), ` +
    `current runtime is ${process.version}.`
  );
  process.exit(1);
}

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const etsRoot = join(root, 'entry/src/main/ets');

function readEts(rel) {
  return readFileSync(join(etsRoot, rel), 'utf8');
}

function toDataUrl(jsCode) {
  return `data:text/javascript;base64,${Buffer.from(jsCode, 'utf8').toString('base64')}`;
}

function stripEts(source, mode = 'transform') {
  const typeExports = [];
  for (const m of source.matchAll(/^export\s+(?:interface|type)\s+([A-Za-z0-9_]+)/gm)) {
    typeExports.push(m[1]);
  }
  const js = stripTypeScriptTypes(source, { mode });
  const stubs = typeExports.map(name => `export const ${name} = undefined;`).join('\n');
  return stubs ? `${js}\n${stubs}\n` : js;
}

function makeMockUrl(code) {
  return toDataUrl(code);
}

// ── 加载基础纯模块 ──────────────────────────────────────────────────────────

const typesUrl = toDataUrl(stripEts(readEts('model/Types.ets')));
const constantsUrl = toDataUrl(
  stripEts(readEts('model/Constants.ets').replace(/from '\.\/Types'/g, `from '${typesUrl}'`))
);
const brandUrl = toDataUrl(stripEts(readEts('model/Brand.ets')));
const thirdPartyModule = 'model/ThirdParty';
const thirdPartyUrl = toDataUrl(
  stripEts(readEts(thirdPartyModule + '.ets').replace(/from '\.\/Brand'/g, `from '${brandUrl}'`))
);
const modelPolicyUrl = toDataUrl(
  stripEts(readEts('model/ModelPolicy.ets').replace(/from '\.\/Types'/g, `from '${typesUrl}'`))
);
// GitCodeDir 在 host 测试中只需 gitCodeDirUrlForModel；当前无目录通道配置，恒返回空串
const gitCodeDirUrl = toDataUrl('export function gitCodeDirUrlForModel() { return ""; }');
const modelLayoutUrl = toDataUrl(stripEts(readEts('model/ModelLayout.ets')));
const multimodalUrl = toDataUrl(stripEts(readEts('model/Multimodal.ets')));
const thinkParserUrl = toDataUrl(stripEts(readEts('model/ThinkParser.ets')));
const toolCallParserUrl = toDataUrl(stripEts(readEts('model/ToolCallParser.ets')));
const workbuddyConfigUrl = toDataUrl(stripEts(readEts('model/WorkbuddyConfig.ets')));
const errorCatalogUrl = toDataUrl(stripEts(readEts('service/ErrorCatalog.ets')));
const promptBuilderUrl = toDataUrl(
  stripEts(readEts('service/PromptBuilder.ets').replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`))
);

const Types = await import(typesUrl);
const PromptBuilder = await import(promptBuilderUrl);
const ThinkParser = await import(thinkParserUrl);

let passed = 0;
let failed = 0;
async function test(name, fn) {
  try {
    await fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}`);
    console.error(`        ${String(err && err.stack ? err.stack : err).split('\n').slice(0, 3).join('\n        ')}`);
  }
}

console.log('ModelStack HAP QA Regression Tests (HAP-01 ~ HAP-21)');

function makeModelEntry(overrides = {}) {
  const defaultName = overrides.name || 'Qwen4-35B-A3B';
  return {
    id: 'qwen4-id',
    name: defaultName,
    enName: overrides.enName !== undefined ? overrides.enName : defaultName,
    source: Types.ModelSource.LOCAL,
    license: '',
    organization: 'Qwen',
    description: '',
    dir: '/data/models/qwen4-35b',
    packageRoot: '/data/models/qwen4-35b',
    size: 20 * 1024 * 1024 * 1024,
    version: '1.0',
    installedAt: 1700000000000,
    updateAt: 1700000000000,
    latestVersion: '',
    prefillOmc: '/data/models/qwen4-35b/prefill.omc',
    decodeOmc: '/data/models/qwen4-35b/verify_s4.omc',
    prefillWeight: '/data/models/qwen4-35b/weight',
    decodeWeight: '/data/models/qwen4-35b/weight',
    metaJson: '/data/models/qwen4-35b/model.json',
    tokenizerPath: '/data/models/qwen4-35b/tokenizer.json',
    tokenizerType: 'Qwen',
    chatTemplate: '',
    stopStrings: ['<|im_end|>'],
    temperature: 0.8,
    topK: 40,
    topP: 0.9,
    maxTokens: 512,
    repetitionPenalty: 1.1,
    hasModelDefaults: false,
    compat: 'cann',
    selfTestState: 'unknown',
    selfTestReason: '',
    selfTestAt: 0,
    selfTestVersion: '',
    state: Types.ModelState.NOT_LOADED,
    lastError: '',
    ...overrides
  };
}

// ── 共享 Harness 辅助：动态编译带 Mock 的 Service 模块 ────────────────────────

function makeArkTsUtilMockUrl() {
  return makeMockUrl(`
    export const util = {
      TextEncoder: class {
        encodeInto(str) { return new TextEncoder().encode(str); }
      },
      TextDecoder: {
        create() {
          const dec = new TextDecoder('utf-8');
          return {
            decodeToString(arr, opts) { return dec.decode(arr, opts); }
          };
        }
      }
    };
  `);
}

const arkTsUtilMockUrl = makeArkTsUtilMockUrl();
const logMockUrl = makeMockUrl(`
  export const LogService = {
    debug() {}, info() {}, warn() {}, error() {}
  };
`);

// ============================================================================
// 1. Platform.ets (HAP-17) + EngineService.ets (HAP-01, HAP-04, HAP-05, HAP-17)
// ============================================================================

const platformHarness = {
  accessThrows: false,
  accessVision: false,
  checkSocCalls: [],
  checkSocResult: true
};
globalThis.__platformHarness = platformHarness;

const platformFsMockUrl = makeMockUrl(`
  export default {
    accessSync(p) {
      if (globalThis.__platformHarness.accessThrows) throw new Error('EACCES');
      return globalThis.__platformHarness.accessVision;
    }
  };
`);
const platformCoreMockUrl = makeMockUrl(`
  export default {
    checkSoc(p) {
      globalThis.__platformHarness.checkSocCalls.push(p);
      return globalThis.__platformHarness.checkSocResult;
    }
  };
`);
const platformSrc = readEts('service/Platform.ets')
  .replace(/from 'libcannlmcore\.so'/g, `from '${platformCoreMockUrl}'`)
  .replace(/from '@ohos\.file\.fs'/g, `from '${platformFsMockUrl}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`);
const PlatformMod = await import(toDataUrl(stripEts(platformSrc)));

await test('HAP-17：Platform.matchesPlatform 在 fs.accessSync(vision) 抛异常时不崩溃', () => {
  platformHarness.accessThrows = true;
  platformHarness.checkSocCalls = [];
  platformHarness.checkSocResult = true;
  const entry = makeModelEntry();
  assert.equal(PlatformMod.matchesPlatform(entry), true);
  assert.equal(platformHarness.checkSocCalls.length, 2);
  platformHarness.accessThrows = false;
});

const engineHarness = {
  matchesPlatformCalls: 0,
  matchesPlatformResult: true,
  healthDelayMs: 0,
  healthStatusCode: 200,
  healthBody: JSON.stringify({ status: 'ok', model: 'Qwen4-35B-A3B-256K-MTP3', model_dir: '/data/local/tmp/bench_opt_v6/pkg' }),
  nativeLoadCalls: [],
  nativeLoadResult: { ok: true, loadMs: 50 },
  probeNnCalls: [],
  statSizes: {},
  streamHandler: null,
  lastStreamRequestOpts: null
};
globalThis.__engineHarness = engineHarness;

const enginePlatformMockUrl = makeMockUrl(`
  export function matchesPlatform(entry) {
    globalThis.__engineHarness.matchesPlatformCalls++;
    return globalThis.__engineHarness.matchesPlatformResult;
  }
`);
const engineFsMockUrl = makeMockUrl(`
  export const fileIo = {
    accessSync(p) { return p === globalThis.__engineHarness.markerPath; },
    lstatSync() {
      const h = globalThis.__engineHarness;
      return { isFile() { return !h.isLink; }, size: h.marker.length };
    },
    statSync(p) {
      const sz = globalThis.__engineHarness.statSizes[p];
      return { isDirectory() { return false; }, size: sz !== undefined ? sz : 1024 };
    },
    readTextSync(p) {
      if (p === globalThis.__engineHarness.markerPath) return globalThis.__engineHarness.marker;
      throw new Error('ENOENT');
    }
  };
`);
const engineCoreMockUrl = makeMockUrl(`
  export default {
    ping() { return JSON.stringify({ ok: true, engineLoaded: true }); },
    status() { return JSON.stringify({ phase: 'idle' }); },
    async loadModelAsync(cfg) {
      globalThis.__engineHarness.nativeLoadCalls.push(JSON.parse(cfg));
      return JSON.stringify(globalThis.__engineHarness.nativeLoadResult);
    },
    async unloadModelAsync() { return JSON.stringify({ ok: true, unloadMs: 1 }); },
    probeNn(p) {
      globalThis.__engineHarness.probeNnCalls.push(p);
      return '{"ok":true}';
    },
    generate() { return JSON.stringify({ ok: true, requestId: 1 }); },
    cancel() { return JSON.stringify({ ok: true }); }
  };
`);
const engineNetworkMockUrl = makeMockUrl(`
  export const http = {
    RequestMethod: { GET: 'GET', POST: 'POST' },
    HttpDataType: { STRING: 0 },
    HttpProtocol: { HTTP1_1: 0 },
    createHttp() {
      const listeners = {};
      const req = {
        destroyed: false,
        on(ev, fn) { listeners[ev] = fn; },
        destroy() { req.destroyed = true; },
        async request(url, opts) {
          const h = globalThis.__engineHarness;
          if (h.healthDelayMs > 0) {
            await new Promise(r => setTimeout(r, h.healthDelayMs));
          }
          return { responseCode: h.healthStatusCode, result: h.healthBody };
        },
        requestInStream(url, opts, cb) {
          globalThis.__engineHarness.lastStreamRequestOpts = { url, opts };
          if (globalThis.__engineHarness.streamHandler) {
            globalThis.__engineHarness.streamHandler(req, url, opts, listeners, cb);
          }
        }
      };
      return req;
    }
  };
`);
const engineSettingsMockUrl = makeMockUrl(`
  export const settingsStore = {
    current() { return { offloadMode: globalThis.__engineHarness.offloadMode || 'auto' }; }
  };
`);
const engineSrc = readEts('service/EngineService.ets')
  .replace('function resolveModelAssets(', 'export function resolveModelAssets(')
  .replace(/from '\.\/Platform'/g, `from '${enginePlatformMockUrl}'`)
  .replace(/from '@kit\.CoreFileKit'/g, `from '${engineFsMockUrl}'`)
  .replace(/from '@kit\.NetworkKit'/g, `from '${engineNetworkMockUrl}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from '@kit\.ArkTS'/g, `from '${arkTsUtilMockUrl}'`)
  .replace(/from 'libcannlmcore\.so'/g, `from '${engineCoreMockUrl}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`)
  .replace(/from '\.\.\/model\/Multimodal'/g, `from '${multimodalUrl}'`)
  .replace(/from '\.\.\/model\/ModelPolicy'/g, `from '${modelPolicyUrl}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`)
  .replace(/from '\.\/SettingsStore'/g, `from '${engineSettingsMockUrl}'`);
const EngineMod = await import(toDataUrl(stripEts(engineSrc)));
await test('MTP shared weights require a valid package-side marker and never change ordinary models', () => {
  const entry = makeModelEntry();
  const resolve = EngineMod.resolveModelAssets;
  assert.equal(resolve(entry).prefillWeight, entry.prefillWeight);
  engineHarness.markerPath = entry.packageRoot + '.shared-weights';
  engineHarness.marker = 'model_01\n';
  try {
    const assets = resolve(entry);
    assert.equal(assets.prefillWeight, '/data/service/el1/public/for-all-app/aimodels/model_01/weight');
    assert.equal(assets.decodeWeight, assets.prefillWeight);
    const ordinary = { ...entry, decodeOmc: entry.packageRoot + '/decode.omc' };
    assert.equal(resolve(ordinary).decodeWeight, entry.decodeWeight);
    engineHarness.isLink = true;
    assert.throws(() => resolve(entry), /Invalid shared weight/);
    engineHarness.isLink = false;
    for (const marker of ['', '..', 'a/b', '/absolute', 'a'.repeat(258)]) {
      engineHarness.marker = marker;
      assert.throws(() => resolve(entry), /Invalid shared weight/);
    }
  } finally {
    delete engineHarness.isLink;
    delete engineHarness.markerPath;
    delete engineHarness.marker;
  }
});


await test('HAP-01：cliServerMatchesEntry 严格校验模型身份，绝不把 MiniCPM/V4.7 劫持到 Qwen4 CLI', async () => {
  const health = { status: 'ok', model: 'Qwen4-35B-A3B-256K-MTP3', model_dir: '/data/local/tmp/bench_opt_v6/pkg' };
  const qwen4 = makeModelEntry({ id: 'q4', name: 'Qwen4-35B-A3B', enName: 'Qwen4-35B-A3B' });
  const qwen4ByDir = makeModelEntry({ id: 'q4d', name: 'MyCustomName', enName: 'Custom', dir: '/data/local/tmp/bench_opt_v6/pkg/' });
  const qwen4Small = makeModelEntry({ id: 'q4s', name: 'Qwen4-8B', enName: 'Qwen4-8B' });
  const minicpm5 = makeModelEntry({ id: 'm5', name: 'MiniCPM5-2B', enName: 'MiniCPM5-2B', size: 2e9 });
  const v47 = makeModelEntry({ id: 'v47', name: 'MiniCPM-V-4.7-1B', enName: 'MiniCPM-V-4.7-1B', size: 2e9 });

  assert.equal(EngineMod.cliServerMatchesEntry(health, qwen4), true);
  assert.equal(EngineMod.cliServerMatchesEntry(health, qwen4ByDir), true);
  assert.equal(EngineMod.cliServerMatchesEntry(health, qwen4Small), false);
  assert.equal(EngineMod.cliServerMatchesEntry(health, minicpm5), false);
  assert.equal(EngineMod.cliServerMatchesEntry(health, v47), false);
  assert.equal(EngineMod.cliServerMatchesEntry({ status: 'ok' }, qwen4), false);

  // 动态 loadModel：V4.7 走原生加载而不是 CLI 代理；同一 CLI 端口禁止两个模型同时绑定
  const svc = new EngineMod.EngineService();
  engineHarness.nativeLoadCalls = [];
  assert.equal(await svc.loadModel(v47), true);
  assert.equal(engineHarness.nativeLoadCalls.length, 1);
  assert.equal(engineHarness.nativeLoadCalls[0].modelId, 'v47');
  await svc.unloadModel('v47');

  // 非大独占模型：首个匹配模型绑定 CLI 代理，第二个同名模型不能二次绑定同一 CLI 服务（回落原生加载）
  const prevHealth = engineHarness.healthBody;
  engineHarness.healthBody = JSON.stringify({ status: 'ok', model: 'MiniCPM5-2B', model_dir: '/data/m5-a' });
  const m5A = makeModelEntry({ id: 'm5a', name: 'MiniCPM5-2B', dir: '/data/m5-a', size: 1e9 });
  const m5B = makeModelEntry({ id: 'm5b', name: 'MiniCPM5-2B', dir: '/data/m5-b', size: 1e9 });
  engineHarness.nativeLoadCalls = [];
  assert.equal(await svc.loadModel(m5A), true);
  assert.equal(engineHarness.nativeLoadCalls.length, 0); // bound CLI proxy
  assert.equal(await svc.loadModel(m5B), true);
  assert.equal(engineHarness.nativeLoadCalls.length, 1); // fell back to native, did NOT double-bind CLI
  engineHarness.healthBody = prevHealth;
});

await test('HAP-04：EngineService.loadModel 跨 await probeCliServer 并发重入不重复入队且不破坏状态机', async () => {
  const svc = new EngineMod.EngineService();
  const q4 = makeModelEntry({ id: 'q4-race', name: 'Qwen4-35B-A3B' });
  engineHarness.healthDelayMs = 40;
  const p1 = svc.loadModel(q4);
  const p2 = svc.loadModel(q4);
  const [r1, r2] = await Promise.all([p1, p2]);
  engineHarness.healthDelayMs = 0;

  assert.equal(r1, true);
  assert.equal(r2, false);
  assert.deepEqual(svc.loadedModelIds(), ['q4-race']);
  assert.equal(svc.isTransitioning(), false);
  assert.equal(q4.state, Types.ModelState.LOADED);
});

await test('HAP-05：CLI 代理取消不死锁、同步异常不卡队、提前 EOF 判错、token 计数正确、透传 seed 与 readTimeout>0', async () => {
  const svc = new EngineMod.EngineService();
  const q4 = makeModelEntry({ id: 'q4-cli', name: 'Qwen4-35B-A3B' });
  assert.equal(await svc.loadModel(q4), true);

  // 1) 取消时即使 requestInStream 永不回调（destroy 抑制回调），也不死锁且能继续派发下一条请求
  engineHarness.streamHandler = () => { /* simulate hung stream where destroy suppresses cb */ };
  const errors1 = [];
  const handlers1 = { onToken() {}, onDone() {}, onError(m) { errors1.push(m); } };
  const p1 = svc.infer({
    modelId: 'q4-cli', prompt: 'p1',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 64, repetitionPenalty: 1.0 },
    stopStrings: [], seed: 42
  }, handlers1);
  assert.ok(engineHarness.lastStreamRequestOpts.opts.readTimeout > 0, 'readTimeout must not be 0');
  const sentBody = JSON.parse(new TextDecoder().decode(engineHarness.lastStreamRequestOpts.opts.extraData));
  assert.equal(sentBody.seed, 42);
  assert.equal(svc.cancelRequest(handlers1), true);
  const res1 = await p1;
  assert.equal(res1.finishReason, 'canceled');
  assert.deepEqual(errors1, ['canceled']);
  assert.equal(svc.isModelBusy('q4-cli'), false);

  // 2) 同步抛异常不卡死队列
  engineHarness.streamHandler = () => { throw new Error('sync boom'); };
  const errors2 = [];
  const res2 = await svc.infer({
    modelId: 'q4-cli', prompt: 'p2',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 64, repetitionPenalty: 1.0 },
    stopStrings: []
  }, { onToken() {}, onDone() {}, onError(m) { errors2.push(m); } });
  assert.equal(res2.finishReason, 'error');
  assert.ok(errors2[0].includes('sync boom'));
  assert.equal(svc.isModelBusy('q4-cli'), false);

  // 3) 提前 EOF（HTTP 200 但无 [DONE] 且无 finish_reason）必须报错而非伪装 stop
  engineHarness.streamHandler = (req, url, opts, listeners, cb) => {
    listeners.dataReceive(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n').buffer);
    cb({ code: 0, message: '' }, 200);
  };
  const errors3 = [];
  const res3 = await svc.infer({
    modelId: 'q4-cli', prompt: 'p3',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 64, repetitionPenalty: 1.0 },
    stopStrings: []
  }, { onToken() {}, onDone() {}, onError(m) { errors3.push(m); } });
  assert.equal(res3.finishReason, 'error');
  assert.equal(errors3.length, 1);

  // 4) 正常多段无 usage 时 tokenCount 按非空 delta 累加（不卡在 1）
  engineHarness.streamHandler = (req, url, opts, listeners, cb) => {
    const sse =
      'data: {"choices":[{"delta":{"content":"A"}}]}\n\n' +
      'data: {"choices":[{"delta":{"content":"B"}}]}\n\n' +
      'data: {"choices":[{"delta":{"content":"C"},"finish_reason":"stop"}]}\n\n' +
      'data: [DONE]\n\n';
    listeners.dataReceive(new TextEncoder().encode(sse).buffer);
    cb({ code: 0, message: '' }, 200);
  };
  let doneTokens = 0;
  const res4 = await svc.infer({
    modelId: 'q4-cli', prompt: 'p4',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 64, repetitionPenalty: 1.0 },
    stopStrings: []
  }, { onToken() {}, onDone(_t, _r, c) { doneTokens = c; }, onError() { throw new Error('unexpected'); } });
  assert.equal(res4.text, 'ABC');
  assert.equal(res4.tokens, 3);
  assert.equal(doneTokens, 3);
  assert.equal(res4.usage, undefined, 'delta count must not be reported as token usage');

  engineHarness.streamHandler = (req, url, opts, listeners, cb) => {
    assert.equal(JSON.parse(new TextDecoder().decode(opts.extraData)).stream_options.include_usage, true);
    const sse = [
      { choices: [{ delta: { content: 'ABCDE' }, finish_reason: 'stop' }], usage: null },
      { choices: [], usage: { prompt_tokens: 13, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 8 } } }
    ].map(chunk => 'data: ' + JSON.stringify(chunk) + '\n\n').join('') + 'data: [DONE]\n\n';
    listeners.dataReceive(new TextEncoder().encode(sse).buffer);
    cb({ code: 0, message: '' }, 200);
  };
  const metered = await svc.infer({
    modelId: 'q4-cli', prompt: 'p5',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 64, repetitionPenalty: 1.0 },
    stopStrings: []
  }, { onToken() {}, onDone() {}, onError(m) { throw new Error(m); } });
  assert.deepEqual(metered.usage, {
    prompt_tokens: 13, completion_tokens: 5, total_tokens: 18, prompt_tokens_details: { cached_tokens: 8 }
  });
});

await test('HAP-17 & NAPI-08 UI：enqueue 缓存平台校验不重复读 omc，OOM/大文件跳过同步 probeNn', async () => {
  const svc = new EngineMod.EngineService();
  const m = makeModelEntry({ id: 'm-cache', name: 'MiniCPM5-1B', size: 1e9 });
  engineHarness.matchesPlatformCalls = 0;
  engineHarness.nativeLoadResult = { ok: true, loadMs: 10 };
  assert.equal(await svc.loadModel(m), true);
  assert.equal(engineHarness.matchesPlatformCalls, 1);
  // 连续 3 次 enqueue（直接调用 infer）不应再次触发 matchesPlatform
  svc.infer({ modelId: 'm-cache', prompt: 'a', defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 16, repetitionPenalty: 1.0 }, stopStrings: [] }, { onToken() {}, onDone() {}, onError() {} });
  svc.infer({ modelId: 'm-cache', prompt: 'b', defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 16, repetitionPenalty: 1.0 }, stopStrings: [] }, { onToken() {}, onDone() {}, onError() {} });
  assert.equal(engineHarness.matchesPlatformCalls, 1);

  // NAPI-08 UI 侧：OOM 或 > 64 MiB .omc 失败跳过同步 probeNn
  const svc2 = new EngineMod.EngineService();
  engineHarness.probeNnCalls = [];
  engineHarness.nativeLoadResult = { ok: false, message: 'Device OOM allocating buffer' };
  assert.equal(await svc2.loadModel(makeModelEntry({ id: 'm-oom', name: 'MiniCPM5-2B', size: 2e9 })), false);
  assert.equal(engineHarness.probeNnCalls.length, 0);

  engineHarness.nativeLoadResult = { ok: false, message: 'ExecutorCreate failed' };
  engineHarness.statSizes['/big/prefill.omc'] = 100 * 1024 * 1024;
  assert.equal(await svc2.loadModel(makeModelEntry({ id: 'm-big', name: 'MiniCPM5-Big', size: 2e9, prefillOmc: '/big/prefill.omc' })), false);
  assert.equal(engineHarness.probeNnCalls.length, 0);
});

// ============================================================================
// 2. HttpServer.ets (HAP-02, HAP-03, HAP-06, HAP-07, HAP-08, HAP-10, HAP-14, HAP-20)
// ============================================================================

const httpHarness = {
  loadedModels: [],
  inferCalls: [],
  cancelCalls: [],
  inferRunner: null,
  onConnect: null,
  settings: {
    defaultModelId: '',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 512, repetitionPenalty: 1.1 }
  }
};
globalThis.__httpHarness = httpHarness;

const httpSocketMockUrl = makeMockUrl(`
  export const socket = {
    constructTCPSocketServerInstance() {
      return {
        on(ev, fn) {
          if (ev === 'connect') globalThis.__httpHarness.onConnect = fn;
        },
        async listen() {},
        async close() {}
      };
    }
  };
`);
const httpEngineMockUrl = makeMockUrl(`
  export const engineService = {
    loadedModels() { return globalThis.__httpHarness.loadedModels; },
    supportsVision() { return false; },
    isCliProxy() { return false; },
    infer(req, handlers) {
      globalThis.__httpHarness.inferCalls.push({ req, handlers });
      if (globalThis.__httpHarness.inferRunner) {
        return globalThis.__httpHarness.inferRunner(req, handlers);
      }
      return Promise.resolve({ text: '', finishReason: 'stop', tokens: 0 });
    },
    cancelRequest(handlers) {
      globalThis.__httpHarness.cancelCalls.push(handlers);
      return true;
    }
  };
`);
const httpFsMockUrl = makeMockUrl(`
  export const fileIo = {
    OpenMode: { READ_ONLY: 1, WRITE_ONLY: 2, READ_WRITE: 4, CREATE: 8, TRUNC: 16 },
    openSync() { return { fd: 1 }; },
    writeSync() { return 0; },
    closeSync() {},
    unlinkSync() {}
  };
`);
const httpSettingsMockUrl = makeMockUrl(`
  export const settingsStore = {
    current() { return globalThis.__httpHarness.settings; }
  };
`);
const httpSrc = readEts('service/HttpServer.ets')
  .replace(/from '@kit\.NetworkKit'/g, `from '${httpSocketMockUrl}'`)
  .replace(/from '@kit\.CoreFileKit'/g, `from '${httpFsMockUrl}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from '@kit\.ArkTS'/g, `from '${arkTsUtilMockUrl}'`)
  .replace(/from '\.\/EngineService'/g, `from '${httpEngineMockUrl}'`)
  .replace(/from '\.\/SettingsStore'/g, `from '${httpSettingsMockUrl}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`)
  .replace(/from '\.\/PromptBuilder'/g, `from '${promptBuilderUrl}'`)
  .replace(/from '\.\.\/model\/Multimodal'/g, `from '${multimodalUrl}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`)
  .replace(/from '\.\.\/model\/Constants'/g, `from '${constantsUrl}'`)
  .replace(/from '\.\.\/model\/ModelPolicy'/g, `from '${modelPolicyUrl}'`)
  .replace(/from '\.\.\/model\/ThinkParser'/g, `from '${thinkParserUrl}'`)
  .replace(/from '\.\.\/model\/ToolCallParser'/g, `from '${toolCallParserUrl}'`)
  .replace(/from '\.\.\/model\/ThirdParty'/g, `from '${thirdPartyUrl}'`)
  .replace(/from '\.\.\/model\/WorkbuddyConfig'/g, `from '${workbuddyConfigUrl}'`);
const HttpMod = await import(toDataUrl(stripEts(httpSrc)));

let nextClientId = 1;
function makeMockConnection(opts = {}) {
  const listeners = {};
  const sent = [];
  let closedAt = -1;
  let sendSeq = 0;
  let closeResolve;
  const closedPromise = new Promise(r => { closeResolve = r; });
  const conn = {
    clientId: nextClientId++,
    sent,
    events: [],
    on(ev, fn) { listeners[ev] = fn; },
    async send(pkt) {
      if (opts.failAfter !== undefined && sendSeq >= opts.failAfter) {
        throw new Error('EPIPE');
      }
      const mySeq = sendSeq++;
      if (opts.sendDelayMs) {
        await new Promise(r => setTimeout(r, opts.sendDelayMs));
      }
      sent.push(pkt.data);
      conn.events.push(`send:${mySeq}`);
    },
    async close() {
      closedAt = sendSeq;
      conn.events.push('close');
      closeResolve();
    },
    emitMessage(strOrBytes) {
      const bytes = typeof strOrBytes === 'string' ? new TextEncoder().encode(strOrBytes) : strOrBytes;
      const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      listeners.message({ message: buf });
    },
    emitClose() { if (listeners.close) listeners.close(); },
    emitError(msg) { if (listeners.error) listeners.error({ message: msg }); },
    waitClosed() { return closedPromise; },
    fullResponse() { return sent.join(''); },
    get closedAt() { return closedAt; }
  };
  return conn;
}

const server = new HttpMod.HttpServer();
await server.start('127.0.0.1', 11434, 'secret-key-123');
const qwen4Model = makeModelEntry({ id: 'q4', name: 'Qwen4-35B-A3B', hasModelDefaults: false });
const deepseekModel = makeModelEntry({ id: 'ds', name: 'DeepSeek-R1-Distill', hasModelDefaults: false, stopStrings: [] });
httpHarness.loadedModels = [qwen4Model, deepseekModel];

async function sendRawHttp(rawPackets, connOpts = {}) {
  const conn = makeMockConnection(connOpts);
  httpHarness.onConnect(conn);
  const pkts = Array.isArray(rawPackets) ? rawPackets : [rawPackets];
  for (const p of pkts) {
    conn.emitMessage(p);
  }
  await conn.waitClosed();
  return conn;
}

function buildPost(path, bodyStr, extraHeaders = '') {
  const byteLen = Buffer.byteLength(bodyStr, 'utf8');
  return `POST ${path} HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nAuthorization: Bearer secret-key-123\r\nContent-Type: application/json\r\nContent-Length: ${byteLen}\r\n${extraHeaders}\r\n${bodyStr}`;
}

await test('Usage: chat and raw completions only emit an opt-in usage chunk before DONE', async () => {
  const usage = { prompt_tokens: 33, completion_tokens: 7, total_tokens: 40, prompt_tokens_details: { cached_tokens: 8 } };
  httpHarness.inferRunner = async (_req, handlers) => {
    handlers.onToken('</think>answer');
    handlers.onDone('</think>answer', 'stop', 7, usage);
    return { text: 'answer', finishReason: 'stop', tokens: 7, usage };
  };
  for (const chat of [true, false]) {
    const path = chat ? '/v1/chat/completions' : '/v1/completions';
    const input = chat ? { messages: [{ role: 'user', content: 'hi' }] } : { prompt: 'hi' };
    const send = async opts => (await sendRawHttp(buildPost(path,
      JSON.stringify({ model: 'Qwen4-35B-A3B', ...input, ...opts })))).fullResponse();
    const nonStream = await send({ stream: false });
    assert.deepEqual(JSON.parse(nonStream.split('\r\n\r\n')[1]).usage, usage);
    for (const enabled of [undefined, false, true]) {
      const raw = await send({ stream: true, stream_options: enabled === undefined ? undefined : { include_usage: enabled } });
      const lines = raw.split('\n').filter(line => line.startsWith('data: '));
      assert.equal(lines.pop(), 'data: [DONE]');
      const chunks = lines.map(line => JSON.parse(line.slice(6)));
      if (enabled) {
        const tail = chunks.pop();
        assert.deepEqual(tail.choices, []);
        assert.deepEqual(tail.usage, usage);
        assert.equal(tail.id, chunks[0].id);
        assert.equal(tail.object, chunks[0].object);
      }
      assert.equal(chunks.at(-1).choices[0].finish_reason, 'stop');
      for (const chunk of chunks) assert.equal(chunk.usage, enabled ? null : undefined);
    }
    for (const invalid of [true, [], { include_usage: 'true' }]) {
      assert.match(await send({ stream: true, stream_options: invalid }), /^HTTP\/1\.1 400/);
    }
    assert.match(await send({ stream: false, stream_options: { include_usage: true } }), /^HTTP\/1\.1 400/);
  }
});

await test('HAP-02：streamInference 串行化 send 队列并在全部 chunk 与 [DONE] 落盘后再 close()', async () => {
  httpHarness.inferRunner = (_req, handlers) => {
    setTimeout(() => {
      handlers.onToken('<think>step1');
      handlers.onToken('</think>\nHello ');
      handlers.onToken('world!');
      handlers.onDone('<think>step1</think>\nHello world!', 'stop', 3);
    }, 5);
    return Promise.resolve({ text: '<think>step1</think>\nHello world!', finishReason: 'stop', tokens: 3 });
  };
  const body = JSON.stringify({ model: 'Qwen4-35B-A3B', stream: true, messages: [{ role: 'user', content: 'hi' }] });
  const conn = await sendRawHttp(buildPost('/v1/chat/completions', body), { sendDelayMs: 12 });
  const raw = conn.fullResponse();
  assert.equal(conn.events[conn.events.length - 1], 'close', 'close must occur strictly after all sends');
  assert.ok(raw.includes('data: [DONE]\n\n'), 'must deliver [DONE] before closing');
  assert.ok(raw.includes('"finish_reason":"stop"'));
  assert.ok(raw.includes('"reasoning_content":"step1"'));
  assert.ok(raw.includes('"content":"Hello "'));
  assert.ok(raw.includes('"content":"world!"'));
});

await test('HAP-03：严格校验 null/异类型数值字段、允许 top_k=0、stop 字符串不逐字拆分、model/messages 校验返回 400', async () => {
  httpHarness.inferCalls = [];
  httpHarness.inferRunner = (_req, handlers) => {
    handlers.onDone('</think>ok', 'stop', 1);
    return Promise.resolve({ text: '</think>ok', finishReason: 'stop', tokens: 1 });
  };

  // null 数值参数 + top_k: 0 + 单字符串 stop
  const okBody = JSON.stringify({
    model: 'Qwen4-35B-A3B',
    messages: [{ role: 'user', content: 'hi' }],
    temperature: null,
    top_p: null,
    top_k: 0,
    max_tokens: null,
    repetition_penalty: null,
    stop: '<|im_end|>'
  });
  const okConn = await sendRawHttp(buildPost('/v1/chat/completions', okBody));
  assert.ok(okConn.fullResponse().startsWith('HTTP/1.1 200 OK'));
  const lastReq = httpHarness.inferCalls[httpHarness.inferCalls.length - 1].req;
  assert.equal(lastReq.defaults.temperature, 0.7);
  assert.equal(lastReq.defaults.topK, 0, 'top_k=0 must be preserved, not overwritten to 40');
  assert.deepEqual(lastReq.stopStrings, ['<|im_end|>'], 'stop string must not be split into characters');

  // stop: null 合法
  const stopNullConn = await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B', messages: [{ role: 'user', content: 'hi' }], stop: null
  })));
  assert.ok(stopNullConn.fullResponse().startsWith('HTTP/1.1 200 OK'));

  // 非法字段全部返回 400
  const badPayloads = [
    JSON.stringify({ messages: [{ role: 'user', content: 'hi' }], top_p: '0.9' }),
    JSON.stringify({ messages: [{ role: 'user', content: 'hi' }], temperature: '0.5' }),
    JSON.stringify({ model: null, messages: [{ role: 'user', content: 'hi' }] }),
    JSON.stringify({ model: 'Qwen4-35B-A3B', messages: 'not-an-array' }),
    JSON.stringify({ model: 'Qwen4-35B-A3B', messages: [{ role: 'user', content: 'hi' }], stop: 123 })
  ];
  for (const payload of badPayloads) {
    const c = await sendRawHttp(buildPost('/v1/chat/completions', payload));
    assert.ok(c.fullResponse().startsWith('HTTP/1.1 400 Bad Request'), `Expected 400 for ${payload}, got ${c.fullResponse().slice(0, 40)}`);
  }
});

await test('HAP-06：客户端 close / error / send 失败时立即取消在途推理', async () => {
  httpHarness.cancelCalls = [];
  httpHarness.inferRunner = () => new Promise(() => {}); // stays active until canceled

  // 1) 非流式连接 close 取消
  const c1 = makeMockConnection();
  httpHarness.onConnect(c1);
  c1.emitMessage(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B', stream: false, messages: [{ role: 'user', content: 'hi' }]
  })));
  assert.equal(httpHarness.cancelCalls.length, 0);
  c1.emitClose();
  assert.equal(httpHarness.cancelCalls.length, 1);

  // 2) 流式 sendChunk 失败自动取消
  let streamHandlers = null;
  httpHarness.inferRunner = (_req, handlers) => {
    streamHandlers = handlers;
    return new Promise(() => {});
  };
  const c2 = makeMockConnection({ failAfter: 1 }); // header succeeds (seq 0), first SSE chunk fails (seq 1)
  httpHarness.onConnect(c2);
  c2.emitMessage(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B', stream: true, messages: [{ role: 'user', content: 'hi' }]
  })));
  await new Promise(r => setTimeout(r, 15));
  streamHandlers.onToken('</think>hello');
  await new Promise(r => setTimeout(r, 15));
  assert.equal(httpHarness.cancelCalls.length, 2);
});

await test('HAP-07：Content-Length 严格校验、413 超限、100-continue、chunked 解码与防 pipelining 双派发', async () => {
  httpHarness.inferCalls = [];
  httpHarness.inferRunner = (_req, handlers) => {
    handlers.onDone('</think>ok', 'stop', 1);
    return Promise.resolve({ text: '</think>ok', finishReason: 'stop', tokens: 1 });
  };

  // 非法 Content-Length → 400
  const negCl = await sendRawHttp('POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret-key-123\r\nContent-Length: -5\r\n\r\n');
  assert.ok(negCl.fullResponse().startsWith('HTTP/1.1 400 Bad Request'));
  const badCl = await sendRawHttp('POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret-key-123\r\nContent-Length: 10abc\r\n\r\n');
  assert.ok(badCl.fullResponse().startsWith('HTTP/1.1 400 Bad Request'));

  // Content-Length > 16 MiB → 413
  const bigCl = await sendRawHttp('POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret-key-123\r\nContent-Length: 20000000\r\n\r\n');
  assert.ok(bigCl.fullResponse().startsWith('HTTP/1.1 413 Payload Too Large'));

  // Header > 64 KiB → 413
  const hugeHeader = 'POST /health HTTP/1.1\r\nX-Pad: ' + 'A'.repeat(70 * 1024);
  const bigHdrConn = await sendRawHttp(hugeHeader);
  assert.ok(bigHdrConn.fullResponse().startsWith('HTTP/1.1 413 Payload Too Large'));

  // Expect: 100-continue
  const body = JSON.stringify({ model: 'Qwen4-35B-A3B', messages: [{ role: 'user', content: 'hi' }] });
  const headPart = `POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret-key-123\r\nExpect: 100-continue\r\nContent-Length: ${Buffer.byteLength(body)}\r\n\r\n`;
  const contConn = await sendRawHttp([headPart, body]);
  assert.ok(contConn.fullResponse().startsWith('HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK'));

  // Transfer-Encoding: chunked 分包解码
  const part1 = body.slice(0, 15);
  const part2 = body.slice(15);
  const chunkedHead = 'POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret-key-123\r\nTransfer-Encoding: chunked\r\n\r\n';
  const chunkedPkt1 = `${part1.length.toString(16)}\r\n${part1}\r\n`;
  const chunkedPkt2 = `${part2.length.toString(16)}\r\n${part2}\r\n0\r\n\r\n`;
  const chConn = await sendRawHttp([chunkedHead, chunkedPkt1, chunkedPkt2]);
  assert.ok(chConn.fullResponse().startsWith('HTTP/1.1 200 OK'));

  // 非法 chunked → 400
  const badChConn = await sendRawHttp(chunkedHead + 'ZZZZ\r\n0\r\n\r\n');
  assert.ok(badChConn.fullResponse().startsWith('HTTP/1.1 400 Bad Request'));

  // HTTP pipelining 不重复派发
  const before = httpHarness.inferCalls.length;
  const req1 = buildPost('/v1/chat/completions', body);
  await sendRawHttp(req1 + req1);
  assert.equal(httpHarness.inferCalls.length - before, 1);
});

await test('HAP-08 & HAP-10 & HAP-14：透出 reasoning_content、不吞流式字符、非 chat 不剥 <think>、忽略旧档位参数、DeepSeek <think>\\n', async () => {
  // 1) 流式前导空格不因 onDone .trim() 错位吞字（"  Hello " + "world!" -> 完整 "  Hello world!"）
  httpHarness.inferRunner = (_req, handlers) => {
    setTimeout(() => {
      handlers.onToken('  Hello ');
      handlers.onDone('  Hello world!', 'stop', 2);
    }, 2);
    return Promise.resolve({ text: '  Hello world!', finishReason: 'stop', tokens: 2 });
  };
  httpHarness.loadedModels.push(makeModelEntry({ id: 'mini', name: 'MiniCPM5-1B' }));
  const cStream = await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'MiniCPM5-1B', stream: true, messages: [{ role: 'user', content: 'hi' }]
  })));
  const sseLines = cStream.fullResponse().split('\n').filter(l => l.startsWith('data: {'));
  let combined = '';
  for (const line of sseLines) {
    const obj = JSON.parse(line.slice(6));
    if (obj.choices && obj.choices[0].delta && obj.choices[0].delta.content) {
      combined += obj.choices[0].delta.content;
    }
  }
  httpHarness.loadedModels.pop();
  assert.equal(combined, '  Hello world!');

  // 2) 非流式请求保留 reasoning_content，忽略嵌套档位。
  httpHarness.inferCalls = [];
  httpHarness.inferRunner = (_req, handlers) => {
    handlers.onDone('my deep thought</think>\nFinal answer', 'stop', 5);
    return Promise.resolve({ text: 'my deep thought</think>\nFinal answer', finishReason: 'stop', tokens: 5 });
  };
  const cChat = await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B',
    reasoning_effort: null,
    chat_template_kwargs: { reasoning_effort: 'low', enable_thinking: false, preserve_thinking: true },
    messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }]
  })));
  const chatJson = JSON.parse(cChat.fullResponse().split('\r\n\r\n')[1]);
  assert.equal(chatJson.choices[0].message.content, 'Final answer');
  assert.equal(chatJson.choices[0].message.reasoning_content, 'my deep thought');
  const defaultRequest = httpHarness.inferCalls[0].req;
  assert.ok(defaultRequest.prompt.includes('Reasoning effort is set to high.'));
  assert.equal(defaultRequest.reasoningEffort, undefined);
  assert.equal(defaultRequest.enableThinking, undefined);
  assert.equal(defaultRequest.preserveThinking, true);

  // 3) DeepSeek <think>\n 预填识别（HAP-14）
  httpHarness.inferRunner = (_req, handlers) => {
    handlers.onDone('ds cot</think>\nDS answer', 'stop', 4);
    return Promise.resolve({ text: 'ds cot</think>\nDS answer', finishReason: 'stop', tokens: 4 });
  };
  const cDs = await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'DeepSeek-R1-Distill',
    messages: [{ role: 'user', content: 'hi' }]
  })));
  const dsJson = JSON.parse(cDs.fullResponse().split('\r\n\r\n')[1]);
  assert.equal(dsJson.choices[0].message.content, 'DS answer');
  assert.equal(dsJson.choices[0].message.reasoning_content, 'ds cot');

  // 4) 原始 /v1/completions 与 /api/generate 不剥离 <think>
  httpHarness.inferRunner = (_req, handlers) => {
    handlers.onDone('<think>raw</think>answer', 'stop', 3);
    return Promise.resolve({ text: '<think>raw</think>answer', finishReason: 'stop', tokens: 3 });
  };
  const cComp = await sendRawHttp(buildPost('/v1/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B', prompt: 'raw prompt'
  })));
  const compJson = JSON.parse(cComp.fullResponse().split('\r\n\r\n')[1]);
  assert.equal(compJson.choices[0].text, '<think>raw</think>answer');
});

await test('HAP-AGENTIC：HttpServer 完整 OpenAI Agentic Loop（stream+非stream）、tool_choice 与多轮 KV 保活切档', async () => {
  const tools = [
    {
      type: 'function',
      function: {
        name: 'read_skill',
        description: 'Read skill',
        parameters: { type: 'object', properties: { skill_name: { type: 'string' } } }
      }
    },
    {
      type: 'function',
      function: {
        name: 'calculate',
        description: 'Calc',
        parameters: { type: 'object', properties: { expression: { type: 'string' }, precision: { type: 'integer' } } }
      }
    }
  ];

  // 1) Non-streaming tool call -> message.tool_calls + content=null + finish_reason='tool_calls'
  httpHarness.inferCalls = [];
  httpHarness.inferRunner = (_req, handlers) => {
    const out = 'read skill first</think><tool_call>\n<function=read_skill>\n<parameter=skill_name>\nlatency-triage\n</parameter>\n</function>\n</tool_call>';
    handlers.onDone(out, 'stop', 24);
    return Promise.resolve({ text: out, finishReason: 'stop', tokens: 24 });
  };
  const c1 = await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B',
    stream: false,
    reasoning_effort: 'low',
    tools,
    messages: [{ role: 'user', content: 'diagnose inference-gw' }]
  })));
  const r1 = JSON.parse(c1.fullResponse().split('\r\n\r\n')[1]);
  assert.equal(r1.choices[0].finish_reason, 'tool_calls');
  assert.equal(r1.choices[0].message.content, null);
  assert.equal(r1.choices[0].message.reasoning_content, 'read skill first');
  assert.equal(r1.choices[0].message.tool_calls.length, 1);
  assert.equal(r1.choices[0].message.tool_calls[0].function.name, 'read_skill');
  assert.deepEqual(JSON.parse(r1.choices[0].message.tool_calls[0].function.arguments), { skill_name: 'latency-triage' });
  const prompt1 = httpHarness.inferCalls[0].req.prompt;
  assert.ok(prompt1.includes('<tools>\n'));

  // 2) Streaming SSE Turn 2 with assistant.tool_calls + role:tool -> 100% prefix match + typed integer param + finish_reason='tool_calls'
  httpHarness.inferRunner = (_req, handlers) => {
    const full = 'compute headroom</think><tool_call>\n<function=calculate>\n<parameter=expression>\n(100 - 84.5)\n</parameter>\n<parameter=precision>\n2\n</parameter>\n</function>\n</tool_call>';
    for (let i = 0; i < full.length; i += 4) {
      handlers.onToken(full.slice(i, i + 4));
    }
    handlers.onDone(full, 'stop', 30);
    return Promise.resolve({ text: full, finishReason: 'stop', tokens: 30 });
  };
  const c2 = await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B',
    stream: true,
    reasoning_effort: 'low',
    tools,
    messages: [
      { role: 'user', content: 'diagnose inference-gw' },
      r1.choices[0].message,
      { role: 'tool', tool_call_id: r1.choices[0].message.tool_calls[0].id, content: '# Skill: latency-triage' }
    ]
  })));
  const raw2 = c2.fullResponse();
  assert.ok(!raw2.includes('<tool_call>'), 'streaming SSE must never leak raw <tool_call> XML');
  const sseChunks2 = raw2.split('\n').filter(l => l.startsWith('data: {')).map(l => JSON.parse(l.slice(6)));
  const tcChunks2 = sseChunks2.flatMap(c => (c.choices[0].delta && c.choices[0].delta.tool_calls) || []);
  assert.equal(tcChunks2.length, 1);
  assert.equal(tcChunks2[0].function.name, 'calculate');
  assert.deepEqual(JSON.parse(tcChunks2[0].function.arguments), { expression: '(100 - 84.5)', precision: 2 });
  assert.equal(sseChunks2[sseChunks2.length - 1].choices[0].finish_reason, 'tool_calls');
  const prompt2 = httpHarness.inferCalls[1].req.prompt;
  assert.ok(prompt2.startsWith(prompt1), 'Turn 2 prompt must preserve exact Turn 1 prefix for KV-cache reuse');
  assert.ok(prompt2.includes('<|im_start|>tool\n# Skill: latency-triage\n<|im_end|>\n'));

  // 3) Legacy effort fields must not override the default across turns.
  httpHarness.inferCalls = [];
  httpHarness.inferRunner = (_req, handlers) => {
    handlers.onDone('5', 'stop', 1);
    return Promise.resolve({ text: '5', finishReason: 'stop', tokens: 1 });
  };
  await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B', stream: false, reasoning_effort: 'off', enable_thinking: false,
    messages: [{ role: 'user', content: '2+3?' }]
  })));
  assert.equal(httpHarness.inferCalls[0].req.enableThinking, undefined);
  assert.equal(httpHarness.inferCalls[0].req.reasoningEffort, undefined);
  const sp1 = httpHarness.inferCalls[0].req.prompt;
  assert.ok(sp1.startsWith('<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n'));
  assert.ok(sp1.endsWith('<|im_start|>assistant\n<think>'));

  await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B', stream: false, reasoning_effort: 'high',
    messages: [{ role: 'user', content: '2+3?' }, { role: 'assistant', content: '5' }, { role: 'user', content: 'Solve CRT' }]
  })));
  const sp2 = httpHarness.inferCalls[1].req.prompt;
  assert.ok(sp2.startsWith(sp1 + '</think>5<|im_end|>\n'));
  assert.ok(sp2.endsWith('<|im_start|>assistant\n<think>'));

  await sendRawHttp(buildPost('/v1/chat/completions', JSON.stringify({
    model: 'Qwen4-35B-A3B', stream: false, reasoning_effort: 'xhigh',
    messages: [{ role: 'user', content: '2+3?' }, { role: 'assistant', content: '5' }, { role: 'user', content: 'Prove' }]
  })));
  const sp3 = httpHarness.inferCalls[2].req.prompt;
  assert.ok(sp3.startsWith(sp1 + '</think>5<|im_end|>\n'));
  assert.ok(sp3.endsWith('<|im_start|>assistant\n<think>'));
  assert.ok(!sp3.includes('xhigh'));
});

await test('HAP-20 (HttpServer)：Bearer 大小写不敏感、CORS 仅放行本机 Origin（禁止通配 *）', async () => {
  // 小写 bearer 通过鉴权
  const cAuth = await sendRawHttp('GET /v1/models HTTP/1.1\r\nAuthorization: bearer secret-key-123\r\n\r\n');
  assert.ok(cAuth.fullResponse().startsWith('HTTP/1.1 200 OK'));
  const cUpper = await sendRawHttp('GET /v1/models HTTP/1.1\r\nAuthorization: BEARER secret-key-123\r\n\r\n');
  assert.ok(cUpper.fullResponse().startsWith('HTTP/1.1 200 OK'));
  const cWrong = await sendRawHttp('GET /v1/models HTTP/1.1\r\nAuthorization: Basic secret-key-123\r\n\r\n');
  assert.ok(cWrong.fullResponse().startsWith('HTTP/1.1 401 Unauthorized'));

  // 外部 Origin 不得返回 Access-Control-Allow-Origin: *
  const cEvil = await sendRawHttp('GET /health HTTP/1.1\r\nOrigin: https://evil.example.com\r\n\r\n');
  assert.ok(cEvil.fullResponse().startsWith('HTTP/1.1 200 OK'));
  assert.ok(!cEvil.fullResponse().includes('Access-Control-Allow-Origin'));

  // 本机 Origin 回显允许
  const cLocal = await sendRawHttp('GET /health HTTP/1.1\r\nOrigin: http://localhost:5173\r\n\r\n');
  assert.ok(cLocal.fullResponse().includes('Access-Control-Allow-Origin: http://localhost:5173'));
});

// ============================================================================
// 3. WorkbuddyService.ets (HAP-12)
// ============================================================================

const wbHarness = {
  files: new Map(),
  openError: null,
  maxReadPerCall: 7 // simulate short reads
};
globalThis.__wbHarness = wbHarness;

const wbFsMockUrl = makeMockUrl(`
  let fdSeq = 1;
  const openMap = new Map();
  export const fileIo = {
    OpenMode: { READ_ONLY: 1, WRITE_ONLY: 2, READ_WRITE: 4, CREATE: 8, TRUNC: 16 },
    accessSync() { return false; }, // HarmonyOS file://docs/... URI 恒返回 false!
    readTextSync() { throw { code: 13900001, message: 'readTextSync unsupported on URI' }; },
    openSync(target) {
      if (globalThis.__wbHarness.openError) throw globalThis.__wbHarness.openError;
      if (!globalThis.__wbHarness.files.has(target)) {
        throw { code: 13900002, message: 'No such file or directory' };
      }
      const fd = fdSeq++;
      openMap.set(fd, Buffer.from(globalThis.__wbHarness.files.get(target), 'utf8'));
      return { fd };
    },
    readSync(fd, buf, opts) {
      const data = openMap.get(fd);
      const offset = opts && opts.offset ? opts.offset : 0;
      if (offset >= data.length) return 0;
      const n = Math.min(globalThis.__wbHarness.maxReadPerCall, data.length - offset, buf.byteLength);
      new Uint8Array(buf, 0, n).set(data.subarray(offset, offset + n));
      return n;
    },
    closeSync(fd) { openMap.delete(fd); },
    listFileSync() { return []; }
  };
  export const picker = {};
`);
const wbAppMockUrl = makeMockUrl(`
  export const appService = {
    context() { return null; },
    loadedModels() { return []; },
    defaultModel() { return null; },
    getSettings() { return { defaults: { maxTokens: 512 } }; },
    baseUrl() { return 'http://127.0.0.1:11434/v1'; },
    apiKey() { return 'k'; },
    serviceStatus() { return { running: true }; }
  };
`);
const wbSrc = readEts('service/WorkbuddyService.ets')
  .replace(/from '@kit\.CoreFileKit'/g, `from '${wbFsMockUrl}'`)
  .replace(/from '@kit\.AbilityKit'/g, `from '${makeMockUrl('export const bundleManager = {}; export const common = undefined; export const Want = undefined;')}'`)
  .replace(/from '@kit\.ArkData'/g, `from '${makeMockUrl('export const preferences = {};')}'`)
  .replace(/from '@kit\.ArkTS'/g, `from '${arkTsUtilMockUrl}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`)
  .replace(/from '\.\.\/model\/ThirdParty'/g, `from '${thirdPartyUrl}'`)
  .replace(/from '\.\.\/model\/ModelLayout'/g, `from '${modelLayoutUrl}'`)
  .replace(/from '\.\.\/model\/WorkbuddyConfig'/g, `from '${workbuddyConfigUrl}'`)
  .replace(/from '\.\/AppService'/g, `from '${wbAppMockUrl}'`)
  .replace(/from '\.\/ApiKeyService'/g, `from '${makeMockUrl('export function maskApiKey(k){return k;}')}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`);
const WbMod = await import(toDataUrl(stripEts(wbSrc)));

await test('HAP-12：WorkbuddyService.prepareWrite 在 URI accessSync=false 下不清空现有模型且循环读满短读', () => {
  const uri = 'file://docs/storage/Users/currentUser/.workbuddy/models.json';
  const existingJson = JSON.stringify({
    availableModels: ['claude-3-7'],
    models: [
      { id: 'user-deepseek', name: 'DeepSeek Cloud', model: 'deepseek-chat' },
      { id: 'user-gpt', name: 'OpenAI GPT', model: 'gpt-4o' }
    ]
  });
  wbHarness.files.set(uri, existingJson);
  wbHarness.openError = null;
  wbHarness.maxReadPerCall = 7;

  const newEntry = {
    id: 'local-model-hub', name: 'ModelStack · Qwen4', vendor: 'ModelStack',
    url: 'http://127.0.0.1:11434/v1', endpoint: 'http://127.0.0.1:11434/v1/chat/completions',
    apiKey: 'k', model: 'Qwen4', useCustomProtocol: false,
    supportsToolCall: false, supportsImages: false, supportsReasoning: false,
    maxInputTokens: 8192, maxOutputTokens: 2048
  };
  const prep = WbMod.workbuddyService.prepareWrite(uri, [newEntry]);
  assert.equal(prep.ok, true);
  assert.equal(prep.existed, true);
  const parsed = JSON.parse(prep.text);
  assert.deepEqual(parsed.availableModels, ['claude-3-7']);
  assert.equal(parsed.models.length, 3, 'Must preserve both existing user models + add ModelStack entry');
  assert.equal(parsed.models[0].id, 'user-deepseek');
  assert.equal(parsed.models[1].id, 'user-gpt');
  assert.equal(parsed.models[2].id, 'local-model-hub');

  // 真实不存在 (ENOENT 13900002) → 当作新建文件
  const prepNew = WbMod.workbuddyService.prepareWrite('file://docs/new-models.json', [newEntry]);
  assert.equal(prepNew.ok, true);
  assert.equal(prepNew.existed, false);

  // 真实权限错误 (13900012) → 中止写入，不清空原配置
  wbHarness.openError = { code: 13900012, message: 'Permission denied' };
  const prepDenied = WbMod.workbuddyService.prepareWrite(uri, [newEntry]);
  assert.equal(prepDenied.ok, false);
  assert.equal(prepDenied.code, 'NO_PERMISSION');
  wbHarness.openError = null;
});

// ============================================================================
// 4. ModelStore.ets (HAP-13, HAP-18, HAP-19)
// ============================================================================

const msHarness = {
  files: new Map(),
  dirs: new Set(),
  failWritePaths: new Set(),
  shortReadLimit: 5
};
globalThis.__msHarness = msHarness;

const msFsMockUrl = makeMockUrl(`
  let fdSeq = 1;
  const openMap = new Map();
  export const fileIo = {
    OpenMode: { READ_ONLY: 1, WRITE_ONLY: 2, READ_WRITE: 4, CREATE: 8, TRUNC: 16 },
    accessSync(p) { return globalThis.__msHarness.files.has(p) || globalThis.__msHarness.dirs.has(p); },
    statSync(p) {
      if (globalThis.__msHarness.dirs.has(p)) return { isDirectory() { return true; }, size: 0 };
      if (!globalThis.__msHarness.files.has(p)) throw new Error('ENOENT ' + p);
      return { isDirectory() { return false; }, size: globalThis.__msHarness.files.get(p).length };
    },
    readTextSync(p) {
      if (!globalThis.__msHarness.files.has(p)) throw new Error('ENOENT ' + p);
      return globalThis.__msHarness.files.get(p).toString('utf8');
    },
    listFileSync(dir) {
      const prefix = dir.endsWith('/') ? dir : dir + '/';
      const names = new Set();
      for (const k of [...globalThis.__msHarness.files.keys(), ...globalThis.__msHarness.dirs.values()]) {
        if (k.startsWith(prefix)) {
          const rest = k.slice(prefix.length);
          const first = rest.split('/')[0];
          if (first) names.add(first);
        }
      }
      return [...names];
    },
    openSync(p, flags) {
      const isWrite = (flags & 2) || (flags & 4) || (flags & 8);
      if (isWrite && globalThis.__msHarness.failWritePaths.has(p)) {
        throw new Error('ENOSPC');
      }
      const fd = fdSeq++;
      if (isWrite) {
        globalThis.__msHarness.files.set(p, Buffer.alloc(0));
        openMap.set(fd, { path: p, mode: 'w' });
      } else {
        if (!globalThis.__msHarness.files.has(p)) throw new Error('ENOENT ' + p);
        openMap.set(fd, { path: p, mode: 'r' });
      }
      return { fd };
    },
    readSync(fd, buf, opts) {
      const rec = openMap.get(fd);
      const data = globalThis.__msHarness.files.get(rec.path);
      const offset = opts && opts.offset ? opts.offset : 0;
      if (offset >= data.length) return 0;
      const n = Math.min(globalThis.__msHarness.shortReadLimit, data.length - offset, buf.byteLength);
      new Uint8Array(buf, 0, n).set(data.subarray(offset, offset + n));
      return n;
    },
    writeSync(fd, data) {
      const rec = openMap.get(fd);
      const prev = globalThis.__msHarness.files.get(rec.path) || Buffer.alloc(0);
      const chunk = typeof data === 'string' ? Buffer.from(data, 'utf8') : Buffer.from(new Uint8Array(data));
      globalThis.__msHarness.files.set(rec.path, Buffer.concat([prev, chunk]));
      return chunk.length;
    },
    closeSync(fd) { openMap.delete(fd); },
    renameSync(src, dst) {
      const data = globalThis.__msHarness.files.get(src);
      globalThis.__msHarness.files.set(dst, data);
      globalThis.__msHarness.files.delete(src);
    },
    unlinkSync(p) { globalThis.__msHarness.files.delete(p); },
    mkdirSync(p) { globalThis.__msHarness.dirs.add(p); }
  };
`);
const msCoreMockUrl = makeMockUrl(`
  export default {
    omcCompat() { return JSON.stringify({ ok: true, compatible: true }); }
  };
`);
const msSrc = readEts('service/ModelStore.ets')
  .replace(/from '@kit\.CoreFileKit'/g, `from '${msFsMockUrl}'`)
  .replace(/from '@kit\.AbilityKit'/g, `from '${makeMockUrl('export const common = undefined;')}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from 'libcannlmcore\.so'/g, `from '${msCoreMockUrl}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`)
  .replace(/from '\.\.\/model\/Constants'/g, `from '${constantsUrl}'`)
  .replace(/from '\.\.\/model\/ModelLayout'/g, `from '${modelLayoutUrl}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`)
  .replace(/from '\.\/Platform'/g, `from '${makeMockUrl('export function matchesPlatform(){return true;}')}'`)
  // Export internal helpers concatFiles & normalizeSectionMetaPaths for direct unit testing
  .replace('function concatFiles(', 'export function concatFiles(')
  .replace('function normalizeSectionMetaPaths(', 'export function normalizeSectionMetaPaths(');
const MsMod = await import(toDataUrl(stripEts(msSrc)));

await test('HAP-13 & HAP-18：ModelStore 保留 special_tokens、写盘失败保留原 metaJson、扁平目录不硬编码 hasModelDefaults', () => {
  const pkg = '/models/qwen4-flat';
  msHarness.dirs.add(pkg);
  msHarness.dirs.add(`${pkg}/weight`);
  msHarness.files.set(`${pkg}/prefill.omc`, Buffer.from('omc1'));
  msHarness.files.set(`${pkg}/verify_s4.omc`, Buffer.from('omc2'));
  msHarness.files.set(`${pkg}/tokenizer.json`, Buffer.from('{}'));
  const origMeta = {
    model_config: { model_type: 'qwen4', hidden_size: 2048 },
    embedding_config: { embedding_weights: 'embeddings.bin', custom_emb_field: 'keep-me' },
    tokenizer_config: {
      tokenizer_file: 'tokenizer.json',
      bos_token_id: 1,
      eos_token_id: 2,
      special_tokens: { think_open: 248068, think_close: 248069 }
    }
  };
  msHarness.files.set(`${pkg}/model.json`, Buffer.from(JSON.stringify(origMeta)));

  MsMod.modelStore.root = '/models';
  const entry = MsMod.modelStore.buildEntry({
    id: 'q4-flat', name: 'Qwen4-35B-A3B', enName: 'Qwen4-35B-A3B',
    source: Types.ModelSource.LOCAL, license: '', organization: 'Qwen', description: '',
    dir: pkg, version: '1.0'
  });
  // HAP-18: no api_config.json / testcase.json => hasModelDefaults MUST be false
  assert.equal(entry.hasModelDefaults, false);
  // MTP metadata stays outside the immutable package.
  assert.equal(entry.metaJson, '/models/.engine_meta_q4-flat.json');
  assert.ok(!msHarness.files.has(`${pkg}/engine_meta.json`));
  const written = JSON.parse(msHarness.files.get(entry.metaJson).toString('utf8'));
  assert.deepEqual(written.tokenizer_config.special_tokens, { think_open: 248068, think_close: 248069 });
  assert.equal(written.embedding_config.custom_emb_field, 'keep-me');
  assert.equal(written.embedding_config.embedding_weights, `${pkg}/embeddings.bin`);
  assert.equal(written.tokenizer_config.tokenizer_file, `${pkg}/tokenizer.json`);

  // HAP-13: writeJson fails -> entry.metaJson stays original model.json (both flat-native and normalizeSectionMetaPaths)
  msHarness.failWritePaths.add('/models/.engine_meta_q4-flat2.json');
  msHarness.failWritePaths.add(`${pkg}/engine_meta.json`);
  const entryFail = MsMod.modelStore.buildEntry({
    id: 'q4-flat2', name: 'Qwen4-35B-A3B', enName: 'Qwen4-35B-A3B',
    source: Types.ModelSource.LOCAL, license: '', organization: 'Qwen', description: '',
    dir: pkg, version: '1.0'
  });
  assert.equal(entryFail.metaJson, `${pkg}/model.json`);
  assert.equal(MsMod.normalizeSectionMetaPaths(pkg, `${pkg}/model.json`), `${pkg}/model.json`);
  msHarness.failWritePaths.clear();
  // normalizeSectionMetaPaths succeeds and preserves special_tokens too
  assert.equal(MsMod.normalizeSectionMetaPaths(pkg, `${pkg}/model.json`), `${pkg}/engine_meta.json`);
  const written2 = JSON.parse(msHarness.files.get(`${pkg}/engine_meta.json`).toString('utf8'));
  assert.deepEqual(written2.tokenizer_config.special_tokens, { think_open: 248068, think_close: 248069 });
});

await test('HAP-19：concatFiles 遇短读循环读满并校验总字节数后原子重命名', () => {
  msHarness.shortReadLimit = 5; // forces multiple short reads far below 4 MiB CHUNK
  msHarness.files.set('/tmp/f1.bin', Buffer.from('0123456789ABCDEF'));
  msHarness.files.set('/tmp/f2.bin', Buffer.from('ghijklmnop'));
  const ok = MsMod.concatFiles('/tmp/f1.bin', '/tmp/f2.bin', '/tmp/out.bin');
  assert.equal(ok, true);
  assert.equal(msHarness.files.get('/tmp/out.bin').toString('utf8'), '0123456789ABCDEFghijklmnop');
  assert.equal(msHarness.files.has('/tmp/out.bin.tmp'), false);
});

// ============================================================================
// 5. ChatSession.ets (HAP-14, HAP-16, NAPI-04 ArkTS)
// ============================================================================

const chatHarness = {
  model: makeModelEntry({ id: 'q4-chat', name: 'Qwen4-35B-A3B' }),
  inferCalls: [],
  nextRunner: null
};
globalThis.__chatHarness = chatHarness;

const chatAppMockUrl = makeMockUrl(`
  export const appService = {
    loadedModels() { return globalThis.__chatHarness.model ? [globalThis.__chatHarness.model] : []; },
    getSettings() { return { defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 512, repetitionPenalty: 1.1 } }; }
  };
`);
const chatEngineMockUrl = makeMockUrl(`
  export const engineService = {
    isModelBusy() { return false; },
    supportsVision() { return false; },
    infer(req, handlers) {
      globalThis.__chatHarness.inferCalls.push({ req, handlers });
      if (globalThis.__chatHarness.nextRunner) {
        return globalThis.__chatHarness.nextRunner(req, handlers);
      }
      return Promise.resolve({ text: '', finishReason: 'stop', tokens: 0 });
    },
    cancelRequest() { return true; }
  };
`);
const chatSrc = readEts('service/ChatSession.ets')
  .replace(/from '\.\/AppService'/g, `from '${chatAppMockUrl}'`)
  .replace(/from '\.\.\/model\/Constants'/g, `from '${constantsUrl}'`)
  .replace(/from '\.\/EngineService'/g, `from '${chatEngineMockUrl}'`)
  .replace(/from '\.\/ErrorCatalog'/g, `from '${errorCatalogUrl}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`)
  .replace(/from '\.\/PromptBuilder'/g, `from '${promptBuilderUrl}'`)
  .replace(/from '\.\.\/model\/ThinkParser'/g, `from '${thinkParserUrl}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`);
const ChatMod = await import(toDataUrl(stripEts(chatSrc)));

await test('HAP-16 & NAPI-04：ChatSession 处理 done+canceled 不泄露未闭合 <think>、历史排除占位符并保留 reasoningContent、TPS 公式修正', () => {
  // TPS formula
  assert.equal(ChatMod.computeTps(1, 500, 1), 2);
  assert.equal(ChatMod.computeTps(101, 1500, 1000), 100);
  assert.equal(ChatMod.computeTps(0, 500, 100), 0);

  const cs = ChatMod.chatSession;
  cs.clearAll();
  chatHarness.inferCalls = [];

  // Turn 1: native cancel delivered via onDone(..., 'canceled', ...) while inside unclosed <think>
  chatHarness.nextRunner = (_req, handlers) => {
    handlers.onToken('secret internal thinking without closing tag');
    handlers.onDone('secret internal thinking without closing tag', 'canceled', 5);
    return Promise.resolve({ text: 'secret internal thinking without closing tag', finishReason: 'canceled', tokens: 5 });
  };
  cs.send('Question 1');
  const canceledItem = cs.items[cs.items.length - 1];
  assert.equal(canceledItem.stopped, true);
  assert.equal(canceledItem.content, '（已停止生成）');
  assert.ok(!canceledItem.content.includes('secret internal thinking'));

  // Turn 2: normal completion with reasoning_content; prompt must NOT contain '（已停止生成）'
  chatHarness.nextRunner = (_req, handlers) => {
    handlers.onToken('plan step</think>\nFinal Answer 2');
    handlers.onDone('plan step</think>\nFinal Answer 2', 'stop', 10);
    return Promise.resolve({ text: 'plan step</think>\nFinal Answer 2', finishReason: 'stop', tokens: 10 });
  };
  cs.send('Question 2');
  assert.ok(!chatHarness.inferCalls[1].req.prompt.includes('（已停止生成）'));
  const item2 = cs.items[cs.items.length - 1];
  assert.equal(item2.content, 'Final Answer 2');
  assert.equal(item2.reasoningContent, 'plan step');

  // Turn 3: multi-turn Qwen4 prompt MUST include Turn 2's reasoningContent inside <think>plan step</think>
  chatHarness.nextRunner = (_req, handlers) => {
    handlers.onDone('</think>ok', 'stop', 1);
    return Promise.resolve({ text: '</think>ok', finishReason: 'stop', tokens: 1 });
  };
  cs.send('Question 3');
  assert.ok(chatHarness.inferCalls[2].req.prompt.includes('<think>plan step</think>Final Answer 2'));
});

// ============================================================================
// 6. AppService.ets (HAP-20 restoreLoadedModels)
// ============================================================================

const appHarness = {
  settings: {
    port: 11434, host: '127.0.0.1', allowLan: false, apiKey: 'k', autoStartService: true,
    closeAction: 'minimize', launchAtLogin: false, modelRoot: '/m',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 512, repetitionPenalty: 1.1 },
    logLevel: 'info',
    activeModelIds: ['modelA', 'modelB'],
    defaultModelId: 'modelA',
    activeModelId: 'modelA',
    lastLoadedModelId: 'modelA',
    backend: 'auto'
  },
  storeModels: new Map([
    ['modelA', makeModelEntry({ id: 'modelA', name: 'Model A', size: 1e9 })],
    ['modelB', makeModelEntry({ id: 'modelB', name: 'Model B', size: 1e9 })]
  ]),
  loaded: new Set(),
  transitioning: false,
  onLoadHook: null
};
globalThis.__appHarness = appHarness;

const appSettingsMockUrl = makeMockUrl(`
  export const settingsStore = {
    current() { return globalThis.__appHarness.settings; },
    async patch(mutator) {
      const next = JSON.parse(JSON.stringify(globalThis.__appHarness.settings));
      mutator(next);
      globalThis.__appHarness.settings = next;
      return next;
    }
  };
`);
const appStoreMockUrl = makeMockUrl(`
  export const modelStore = {
    find(id) { return globalThis.__appHarness.storeModels.get(id); },
    list() { return [...globalThis.__appHarness.storeModels.values()]; },
    remove(id) { return globalThis.__appHarness.storeModels.delete(id); }
  };
`);
const appEngineMockUrl = makeMockUrl(`
  export const EngineTransitionInfo = undefined;
  export const engineService = {
    setCacheDir() {},
    isTransitioning() { return globalThis.__appHarness.transitioning; },
    isModelTransitioning() { return false; },
    isModelBusy() { return false; },
    isLoaded(id) { return globalThis.__appHarness.loaded.has(id); },
    loadedModelIds() { return [...globalThis.__appHarness.loaded]; },
    loadedModels() { return [...globalThis.__appHarness.loaded].map(id => globalThis.__appHarness.storeModels.get(id)).filter(Boolean); },
    lastErrorMessage() { return ''; },
    async loadModel(entry) {
      if (globalThis.__appHarness.onLoadHook) {
        await globalThis.__appHarness.onLoadHook(entry);
      }
      globalThis.__appHarness.loaded.add(entry.id);
      return true;
    },
    async unloadModel(id) {
      globalThis.__appHarness.loaded.delete(id);
      return true;
    }
  };
`);
const appSrc = readEts('service/AppService.ets')
  .replace(/from '@kit\.AbilityKit'/g, `from '${makeMockUrl('export const wantAgent = {}; export const common = undefined;')}'`)
  .replace(/from '@kit\.BackgroundTasksKit'/g, `from '${makeMockUrl('export const backgroundTaskManager = {};')}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`)
  .replace(/from '\.\.\/model\/Constants'/g, `from '${constantsUrl}'`)
  .replace(/from '\.\.\/model\/Brand'/g, `from '${brandUrl}'`)
  .replace(/from '\.\.\/model\/ModelPolicy'/g, `from '${modelPolicyUrl}'`)
  .replace(/from '\.\.\/model\/GitCodeDir'/g, `from '${gitCodeDirUrl}'`)
  .replace(/from '\.\/SettingsStore'/g, `from '${appSettingsMockUrl}'`)
  .replace(/from '\.\/ModelStore'/g, `from '${appStoreMockUrl}'`)
  .replace(/from '\.\/EngineService'/g, `from '${appEngineMockUrl}'`)
  .replace(/from '\.\/HttpServer'/g, `from '${makeMockUrl('export const httpServer = { getStatus(){return {running:false};}, setApiKey(){}, async start(){return true;}, async stop(){}, baseUrl(){return "";} };')}'`)
  .replace(/from '\.\/DownloadManager'/g, `from '${makeMockUrl('export const downloadManager = {}; export const InstallHooks = undefined;')}'`)
  .replace(/from '\.\/ApiKeyService'/g, `from '${makeMockUrl('export function generateApiKey(){return "k";}')}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`);
const AppMod = await import(toDataUrl(stripEts(appSrc)));

await test('HAP-20 (AppService)：restoreLoadedModels 不复活恢复期间被用户手动卸载的模型', async () => {
  // 模拟：modelA 恢复完成后，在 modelB 恢复过程中用户手动卸载了 modelA
  appHarness.onLoadHook = async (entry) => {
    if (entry.id === 'modelB') {
      await AppMod.appService.unloadModel(appHarness.storeModels.get('modelA'));
    }
  };
  await AppMod.appService.restoreLoadedModels();
  assert.deepEqual(appHarness.settings.activeModelIds, ['modelB']);
  assert.equal(appHarness.settings.defaultModelId, 'modelB');
});

// ============================================================================
// 7. CMakeLists.txt & scripts/test-*.mjs (HAP-21)
// ============================================================================

await test('HAP-21：CMakeLists.txt 全路径加引号、兼容 OHOS_SDK_NATIVE/HMOS_SDK_NATIVE 且移除旧 v7 硬编码哈希校验', () => {
  const cmake = readFileSync(join(root, 'entry/src/main/cpp/CMakeLists.txt'), 'utf8');
  assert.ok(cmake.includes('set(NATIVERENDER_ROOT_PATH "${CMAKE_CURRENT_SOURCE_DIR}")'));
  assert.ok(cmake.includes('set(ENGINE_LIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../libs/arm64-v8a")'));
  assert.ok(cmake.includes('"${HMOS_SDK_NATIVE}/../../openharmony/native/sysroot/usr/lib/aarch64-linux-ohos"'));
  assert.ok(cmake.includes('"${OHOS_SDK_NATIVE}/../../hms/native/sysroot/usr/lib/aarch64-linux-ohos"'));
  assert.ok(!cmake.match(/[^\"]\$\{HMOS_SDK_NATIVE\}\//), 'Must not have unquoted ${HMOS_SDK_NATIVE}/ path');
  assert.ok(!cmake.match(/[^\"]\$\{ENGINE_LIBS_DIR\}\//), 'Must not have unquoted ${ENGINE_LIBS_DIR}/ path');
  assert.ok(!cmake.includes('Invalid v7 runtime'), 'Source-built engine CMake must not enforce legacy v7 SHA256 gate');
  assert.ok(cmake.includes('add_library(dockvision SHARED vision_opencv.cpp)'));
});

console.log(`\nHAP QA Regression tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
