#!/usr/bin/env node
/*
 * infiniLLM推理器 — Qwen4 多模态视觉端到端单元测试（纯 host Node 22.6+ / Node 24 执行）
 *
 * 覆盖：
 *   1. Qwen4 vision/vision.omc + vision/weight/（及 standalone / vision_weight/）布局与 ModelStore 发现；
 *      同时验证 MiniCPM-V4.7 发现 100% 保持不变；
 *   2. Multimodal.ets Base64 编解码、魔数 MIME 识别、data:image URI 校验、file:// 剥离与路径穿越拦截；
 *   3. EngineService CLI /health {"vision": true, "vision_tokens": ..., "vision_grid": [...]} 动态开启 hasVision
 *      （以及卸载恢复、vision:false 保持关闭）；
 *   4. EngineService 原生 NAPI loadModel 透传 Qwen4 visionOmc / visionWeight，且带 image_token_id 的 Qwen4 不被误判为 V4.7；
 *   5. EngineService dispatchCliSse 多模态 OpenAI content 数组序列化：
 *      - data:image/...;base64,... 直接透传
 *      - 沙箱可读本地图片自动编码为 data:image/png;base64,...
 *      - 沙箱不可读外部路径回退为 file:///...
 *      - 多图交错与预格式化 ChatML prompt 转换时不转发档位
 *      - 纯文本请求保持原有 compact prompt 字段不变
 *   6. HttpServer /v1/chat/completions 多模态 content 数组解析：
 *      - CLI 代理模式直接保留 data:image URI（不落盘临时文件）
 *      - 原生 NAPI 模式解码 data:image URI 到 cacheDir 临时文件，推理完成/报错/断连均自动清理（零泄露）
 *      - file:///... 剥离 scheme，拒绝路径穿越 / 非法 base64 / 非视觉模型传图（HTTP 400）
 *   7. PromptBuilder Qwen4 多模态模板与 ChatSession / ChatPage 视觉能力开关与图片透传。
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

// 1x1 valid PNG magic bytes header + minimal payload
const PNG_BYTES = Uint8Array.from([
  0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
  0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
  0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01
]);
const PNG_B64 = Buffer.from(PNG_BYTES).toString('base64');
const PNG_DATA_URI = `data:image/png;base64,${PNG_B64}`;

const JPEG_BYTES = Uint8Array.from([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46]);
const JPEG_B64 = Buffer.from(JPEG_BYTES).toString('base64');
const JPEG_DATA_URI = `data:image/jpeg;base64,${JPEG_B64}`;

// ── 加载基础纯模块 ──────────────────────────────────────────────────────────

const typesUrl = toDataUrl(stripEts(readEts('model/Types.ets')));
const constantsUrl = toDataUrl(
  stripEts(readEts('model/Constants.ets').replace(/from '\.\/Types'/g, `from '${typesUrl}'`))
);
const brandUrl = toDataUrl(stripEts(readEts('model/Brand.ets')));
const thirdPartyUrl = toDataUrl(
  stripEts(readEts('model/ThirdParty.ets').replace(/from '\.\/Brand'/g, `from '${brandUrl}'`)) // codespell:ignore
);
const modelPolicyUrl = toDataUrl(
  stripEts(readEts('model/ModelPolicy.ets').replace(/from '\.\/Types'/g, `from '${typesUrl}'`))
);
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
const Multimodal = await import(multimodalUrl);
const PromptBuilder = await import(promptBuilderUrl);

const arkTsUtilMockUrl = makeMockUrl(`
  export const util = {
    Base64Helper: class { async encodeToString(bytes) { return Buffer.from(bytes).toString("base64"); } },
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
const logMockUrl = makeMockUrl(`
  export const LogService = { debug() {}, info() {}, warn() {}, error() {} };
`);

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
    console.error(`        ${String(err && err.stack ? err.stack : err).split('\n').slice(0, 4).join('\n        ')}`);
  }
}

console.log('ModelStack Qwen4 Vision & Multimodal Tests');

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
    visionOmc: '',
    visionWeight: '',
    hasVision: false,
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

// ============================================================================
// 1. Multimodal.ets 纯逻辑校验
// ============================================================================

await test('V01：Multimodal Base64 编解码、魔数 MIME 识别、data URI 与 file:// 路径穿越防护', () => {
  assert.equal(Multimodal.encodeBase64(PNG_BYTES), PNG_B64);
  assert.deepEqual(Array.from(Multimodal.decodeBase64(PNG_B64)), Array.from(PNG_BYTES));
  assert.equal(Multimodal.detectImageMime(PNG_BYTES), 'image/png');
  assert.equal(Multimodal.detectImageMime(JPEG_BYTES), 'image/jpeg');
  assert.equal(Multimodal.buildDataImageUri(PNG_BYTES), PNG_DATA_URI);

  const parsed = Multimodal.parseDataImageUri(PNG_DATA_URI);
  assert.equal(parsed.mimeType, 'image/png');
  assert.equal(parsed.ext, '.png');
  assert.deepEqual(Array.from(parsed.bytes), Array.from(PNG_BYTES));

  assert.equal(Multimodal.normalizeImageUrl(PNG_DATA_URI), PNG_DATA_URI);
  assert.equal(Multimodal.normalizeImageUrl('file:///data/local/tmp/pic.png'), '/data/local/tmp/pic.png');
  assert.equal(Multimodal.normalizeImageUrl('file:///data/local/tmp/my%20pic.png'), '/data/local/tmp/my pic.png');
  assert.equal(Multimodal.normalizeImageUrl('/data/storage/a.jpg'), '/data/storage/a.jpg');
  assert.equal(
    Multimodal.normalizeImageUrl('file://docs/storage/Users/currentUser/a.png'),
    'file://docs/storage/Users/currentUser/a.png'
  );

  // 路径穿越与非法 URI 全部拒绝
  assert.throws(() => Multimodal.normalizeImageUrl('file:///data/../etc/passwd'), /path traversal/);
  assert.throws(() => Multimodal.normalizeImageUrl('file:///data/%2e%2e/secret.png'), /path traversal/);
  assert.throws(() => Multimodal.normalizeImageUrl('/data/../secret.png'), /path traversal/);
  assert.throws(() => Multimodal.normalizeImageUrl('data:text/plain;base64,SGVsbG8='), /data:image/);
  assert.throws(() => Multimodal.normalizeImageUrl('data:image/png;base64,!!!invalid!!!'), /base64/);
  assert.throws(() => Multimodal.normalizeImageUrl('javascript:alert(1)'), /unsupported image_url/);
  assert.throws(() => Multimodal.normalizeImageUrl(''), /must not be empty/);
});

// ============================================================================
// 2. ModelStore.ets Qwen4 视觉资产发现 + MiniCPM-V4.7 兼容性保持
// ============================================================================

const vMsHarness = {
  files: new Map(),
  dirs: new Set()
};
globalThis.__vMsHarness = vMsHarness;

const vMsFsMockUrl = makeMockUrl(`
  let fdSeq = 1;
  const openMap = new Map();
  export const fileIo = {
    OpenMode: { READ_ONLY: 1, WRITE_ONLY: 2, READ_WRITE: 4, CREATE: 8, TRUNC: 16 },
    accessSync(p) { return globalThis.__vMsHarness.files.has(p) || globalThis.__vMsHarness.dirs.has(p); },
    statSync(p) {
      if (globalThis.__vMsHarness.dirs.has(p)) return { isDirectory() { return true; }, size: 0 };
      if (!globalThis.__vMsHarness.files.has(p)) throw new Error('ENOENT ' + p);
      return { isDirectory() { return false; }, size: globalThis.__vMsHarness.files.get(p).length };
    },
    readTextSync(p) {
      if (!globalThis.__vMsHarness.files.has(p)) throw new Error('ENOENT ' + p);
      return globalThis.__vMsHarness.files.get(p).toString('utf8');
    },
    listFileSync(dir) {
      const prefix = dir.endsWith('/') ? dir : dir + '/';
      const names = new Set();
      for (const k of [...globalThis.__vMsHarness.files.keys(), ...globalThis.__vMsHarness.dirs.values()]) {
        if (k.startsWith(prefix)) {
          const first = k.slice(prefix.length).split('/')[0];
          if (first) names.add(first);
        }
      }
      return [...names];
    },
    openSync(p, flags) {
      const isWrite = (flags & 2) || (flags & 4) || (flags & 8);
      const fd = fdSeq++;
      if (isWrite) {
        globalThis.__vMsHarness.files.set(p, Buffer.alloc(0));
      }
      openMap.set(fd, p);
      return { fd };
    },
    writeSync(fd, data) {
      const p = openMap.get(fd);
      const prev = globalThis.__vMsHarness.files.get(p) || Buffer.alloc(0);
      const chunk = typeof data === 'string' ? Buffer.from(data, 'utf8') : Buffer.from(new Uint8Array(data));
      globalThis.__vMsHarness.files.set(p, Buffer.concat([prev, chunk]));
      return chunk.length;
    },
    closeSync(fd) { openMap.delete(fd); },
    renameSync(src, dst) {
      globalThis.__vMsHarness.files.set(dst, globalThis.__vMsHarness.files.get(src));
      globalThis.__vMsHarness.files.delete(src);
    },
    unlinkSync(p) { globalThis.__vMsHarness.files.delete(p); },
    mkdirSync(p) { globalThis.__vMsHarness.dirs.add(p); }
  };
`);
const vMsSrc = readEts('service/ModelStore.ets')
  .replace(/from '@kit\.CoreFileKit'/g, `from '${vMsFsMockUrl}'`)
  .replace(/from '@kit\.AbilityKit'/g, `from '${makeMockUrl('export const common = undefined;')}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from 'libcannlmcore\.so'/g, `from '${makeMockUrl('export default { omcCompat() { return JSON.stringify({ ok: true, compatible: true }); } };')}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`)
  .replace(/from '\.\.\/model\/Constants'/g, `from '${constantsUrl}'`)
  .replace(/from '\.\.\/model\/ModelLayout'/g, `from '${modelLayoutUrl}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`)
  .replace(/from '\.\/Platform'/g, `from '${makeMockUrl('export function matchesPlatform(){return true;}')}'`);
const VMsMod = await import(toDataUrl(stripEts(vMsSrc)));

function addVirtualFiles(fileMap) {
  for (const [p, content] of Object.entries(fileMap)) {
    const buf = Buffer.isBuffer(content) ? content : Buffer.from(content, 'utf8');
    vMsHarness.files.set(p, buf);
    let d = p.substring(0, p.lastIndexOf('/'));
    while (d.length > 0) {
      vMsHarness.dirs.add(d);
      const idx = d.lastIndexOf('/');
      d = idx > 0 ? d.substring(0, idx) : '';
    }
  }
}

await test('V02：ModelStore 识别 Qwen4 vision/vision.omc + vision/weight/ 与 MiniCPM-V4.7 不退化', () => {
  const qwenDir = '/models/qwen4-35b-vision';
  const qwenMeta = JSON.stringify({
    model_config: { model_type: 'qwen4', hidden_size: 2048, image_token_id: 248056 },
    embedding_config: { embedding_weights: 'embeddings.lut12.bin' },
    tokenizer_config: { tokenizer_file: 'tokenizer.json', bos_token_id: 1, eos_token_id: 2 }
  });
  addVirtualFiles({
    [`${qwenDir}/prefill.omc`]: 'omc-prefill',
    [`${qwenDir}/verify_s4.omc`]: 'omc-verify',
    [`${qwenDir}/model.json`]: qwenMeta,
    [`${qwenDir}/tokenizer.json`]: '{"pre_tokenizer":{"type":"ByteLevel"}}',
    [`${qwenDir}/weight/weight_0.weight`]: 'llm-weight',
    [`${qwenDir}/vision/vision.omc`]: 'omc-vision',
    [`${qwenDir}/vision/weight/weight_0.weight`]: 'vit-weight'
  });

  const qwenEntry = VMsMod.modelStore.buildEntry({
    id: 'qwen4-vis', name: 'Qwen4-35B-A3B', enName: 'Qwen4-35B-A3B',
    source: Types.ModelSource.LOCAL, license: '', organization: 'Qwen', description: '',
    dir: qwenDir, version: '20261220'
  });
  assert.equal(qwenEntry.hasVision, true);
  assert.equal(qwenEntry.visionOmc, `${qwenDir}/vision/vision.omc`);
  assert.equal(qwenEntry.visionWeight, `${qwenDir}/vision/weight`);
  assert.equal(qwenEntry.prefillWeight, `${qwenDir}/weight`);

  // MiniCPM-V4.7 仍保持 vision.omc + vision-weight/ 完整发现
  const v47Dir = '/models/minicpm-v47';
  const v47Meta = JSON.stringify({
    model_config: { model_type: 'minicpmv', hidden_size: 1024, image_token_id: 248056 },
    embedding_config: { embedding_weights: 'minicpm_v4_7.embedding_weights' },
    tokenizer_config: { tokenizer_file: 'tokenizer.json' }
  });
  addVirtualFiles({
    [`${v47Dir}/prefill.omc`]: 'p',
    [`${v47Dir}/decode.omc`]: 'd',
    [`${v47Dir}/vision.omc`]: 'v',
    [`${v47Dir}/minicpm_v4_7.json`]: v47Meta,
    [`${v47Dir}/minicpm_v4_7.embedding_weights`]: 'emb',
    [`${v47Dir}/language-weight/weight_0.weight`]: 'lw',
    [`${v47Dir}/vision-weight/SubGraph_0.weight`]: 'vw',
    [`${v47Dir}/tokenizer.json`]: '{}'
  });
  const v47Entry = VMsMod.modelStore.buildEntry({
    id: 'v47-id', name: 'MiniCPM-V-4.7-1B', enName: 'MiniCPM-V-4.7-1B',
    source: Types.ModelSource.LOCAL, license: '', organization: 'OpenBMB', description: '',
    dir: v47Dir, version: '1.0'
  });
  assert.equal(v47Entry.hasVision, true);
  assert.equal(v47Entry.visionOmc, `${v47Dir}/vision.omc`);
  assert.equal(v47Entry.visionWeight, `${v47Dir}/vision-weight`);
  assert.equal(v47Entry.prefillWeight, `${v47Dir}/language-weight`);
});

// ============================================================================
// 3. EngineService.ets：CLI /health vision:true、原生 Qwen4 NAPI 加载、CLI SSE 多模态序列化
// ============================================================================

const vEngHarness = {
  files: new Map(),
  dirs: new Set(),
  healthBody: JSON.stringify({
    status: 'ok',
    model: 'Qwen4-35B-A3B-256K-MTP3',
    model_dir: '/data/local/tmp/qwen4',
    vision: true,
    vision_tokens: 144,
    vision_grid: [24, 24]
  }),
  healthStatusCode: 200,
  nativeLoadCalls: [],
  nativeGenerateCalls: [],
  lastStreamBody: null,
  nextStreamSse: null
};
globalThis.__vEngHarness = vEngHarness;

const vEngFsMockUrl = makeMockUrl(`
  let fdSeq = 1;
  const openMap = new Map();
  export const fileIo = {
    OpenMode: { READ_ONLY: 1, WRITE_ONLY: 2, READ_WRITE: 4, CREATE: 8, TRUNC: 16 },
    accessSync(p) { return globalThis.__vEngHarness.files.has(p) || globalThis.__vEngHarness.dirs.has(p); },
    statSync(p) {
      if (globalThis.__vEngHarness.dirs.has(p)) return { isDirectory() { return true; }, size: 0 };
      if (!globalThis.__vEngHarness.files.has(p)) throw new Error('ENOENT ' + p);
      return { isDirectory() { return false; }, size: globalThis.__vEngHarness.files.get(p).length };
    },
    readTextSync(p) {
      if (!globalThis.__vEngHarness.files.has(p)) throw new Error('ENOENT ' + p);
      return globalThis.__vEngHarness.files.get(p).toString('utf8');
    },
    async open(p, flags) { return this.openSync(p, flags); },
    async stat(fd) { return this.statSync(openMap.get(fd)); },
    async read(fd, buf) { return this.readSync(fd, buf); },
    async close(file) { this.closeSync(file.fd); },
    openSync(p, flags) {
      const isWrite = (flags & 2) || (flags & 4) || (flags & 8);
      if (!isWrite && !globalThis.__vEngHarness.files.has(p)) throw new Error('ENOENT ' + p);
      const fd = fdSeq++;
      if (isWrite) globalThis.__vEngHarness.files.set(p, Buffer.alloc(0));
      openMap.set(fd, p);
      return { fd };
    },
    readSync(fd, buf, opts) {
      const p = openMap.get(fd);
      const data = globalThis.__vEngHarness.files.get(p);
      const offset = opts && opts.offset ? opts.offset : 0;
      if (!data || offset >= data.length) return 0;
      const n = Math.min(data.length - offset, buf.byteLength);
      new Uint8Array(buf, 0, n).set(data.subarray(offset, offset + n));
      return n;
    },
    writeSync(fd, data) {
      const p = openMap.get(fd);
      const prev = globalThis.__vEngHarness.files.get(p) || Buffer.alloc(0);
      const chunk = typeof data === 'string' ? Buffer.from(data, 'utf8') : Buffer.from(new Uint8Array(data));
      globalThis.__vEngHarness.files.set(p, Buffer.concat([prev, chunk]));
      return chunk.length;
    },
    closeSync(fd) { openMap.delete(fd); },
    unlinkSync(p) { globalThis.__vEngHarness.files.delete(p); }
  };
`);
const vEngCoreMockUrl = makeMockUrl(`
  export default {
    ping() { return JSON.stringify({ ok: true, engineLoaded: true }); },
    status() { return JSON.stringify({ phase: 'idle' }); },
    async loadModelAsync(cfg) {
      globalThis.__vEngHarness.nativeLoadCalls.push(JSON.parse(cfg));
      return JSON.stringify({ ok: true, loadMs: 42 });
    },
    async unloadModelAsync() { return JSON.stringify({ ok: true, unloadMs: 1 }); },
    probeNn() { return '{"ok":true}'; },
    prefetchVision(id, paths) { globalThis.__vEngHarness.warmed = [id, JSON.parse(paths)]; },
    generate(payloadStr, onEvent) {
      const parsed = JSON.parse(payloadStr);
      globalThis.__vEngHarness.nativeGenerateCalls.push(parsed);
      setTimeout(() => {
        onEvent(JSON.stringify({ type: 'token', requestId: 99, text: 'RED' }));
        onEvent(JSON.stringify({ type: 'done', requestId: 99, text: 'RED', finishReason: 'stop', tokens: 1 }));
      }, 2);
      return JSON.stringify({ ok: true, requestId: 99 });
    },
    cancel() { return JSON.stringify({ ok: true }); }
  };
`);
const vEngNetMockUrl = makeMockUrl(`
  export const http = {
    RequestMethod: { GET: 'GET', POST: 'POST' },
    HttpDataType: { STRING: 0 },
    HttpProtocol: { HTTP1_1: 0 },
    createHttp() {
      const listeners = {};
      return {
        on(ev, fn) { listeners[ev] = fn; },
        destroy() {},
        async request(url, opts) {
          if (url.endsWith('/v1/vision/prefetch')) {
            globalThis.__vEngHarness.prefetch = JSON.parse(opts.extraData);
            return { responseCode: 202, result: '{}' };
          }
          return { responseCode: globalThis.__vEngHarness.healthStatusCode, result: globalThis.__vEngHarness.healthBody };
        },
        requestInStream(_url, opts, cb) {
          globalThis.__vEngHarness.lastStreamBody = JSON.parse(new TextDecoder().decode(opts.extraData));
          const sse = globalThis.__vEngHarness.nextStreamSse || (
            'data: {"choices":[{"delta":{"content":"A red apple."},"finish_reason":"stop"}]}\\n\\n' +
            'data: [DONE]\\n\\n'
          );
          globalThis.__vEngHarness.nextStreamSse = null;
          listeners.dataReceive(new TextEncoder().encode(sse).buffer);
          cb({ code: 0, message: '' }, 200);
        }
      };
    }
  };
`);
const vEngSettingsMockUrl = makeMockUrl(`
  export const settingsStore = {
    current() { return { offloadMode: globalThis.__vEngHarness.offloadMode || 'auto' }; }
  };
`);
const vEngSrc = readEts('service/EngineService.ets')
  .replace(/from '\.\/Platform'/g, `from '${makeMockUrl('export function matchesPlatform(){return true;}')}'`)
  .replace(/from '@kit\.CoreFileKit'/g, `from '${vEngFsMockUrl}'`)
  .replace(/from '@kit\.NetworkKit'/g, `from '${vEngNetMockUrl}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from '@kit\.ArkTS'/g, `from '${arkTsUtilMockUrl}'`)
  .replace(/from 'libcannlmcore\.so'/g, `from '${vEngCoreMockUrl}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`)
  .replace(/from '\.\.\/model\/Multimodal'/g, `from '${multimodalUrl}'`)
  .replace(/from '\.\.\/model\/ModelPolicy'/g, `from '${modelPolicyUrl}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`)
  .replace(/from '\.\/SettingsStore'/g, `from '${vEngSettingsMockUrl}'`);
const VEngMod = await import(toDataUrl(stripEts(vEngSrc)));

await test('V03：EngineService CLI /health vision:true 动态暴露 hasVision/visionTokens/visionGrid 并转发多模态 OpenAI content 数组', async () => {
  const svc = new VEngMod.EngineService();
  const q4 = makeModelEntry({ id: 'q4-cli-vis', name: 'Qwen4-35B-A3B', hasVision: false });

  assert.equal(await svc.loadModel(q4), true);
  assert.equal(svc.isCliProxy('q4-cli-vis'), true);
  assert.equal(svc.supportsVision('q4-cli-vis'), true);
  assert.equal(q4.hasVision, true, 'ModelEntry.hasVision must reflect CLI /health vision:true');
  assert.equal(svc.visionTokens('q4-cli-vis'), 144);
  assert.deepEqual(svc.visionGrid('q4-cli-vis'), [24, 24]);

  // 1) 沙箱可读本地 PNG -> 自动读字节转 data:image/png;base64,...；外部不可读路径 -> 回退 file:///...
  vEngHarness.files.set('/app/cache/sandbox_cat.png', Buffer.from(PNG_BYTES));
  await svc.prefetchVision('q4-cli-vis', ['/app/cache/sandbox_cat.png']);
  assert.equal(
    vEngHarness.prefetch.images[0].image_url.url,
    'data:image/png;base64,' + Buffer.from(PNG_BYTES).toString('base64')
  );
  const res1 = await svc.infer({
    modelId: 'q4-cli-vis',
    prompt: '<|im_start|>user\n[[image]] [[image]] Compare<|im_end|>\n',
    images: ['/app/cache/sandbox_cat.png', '/data/local/tmp/external.jpg'],
    messages: [{
      role: 'user',
      content: '[[image]] vs [[image]] Compare',
      images: ['/app/cache/sandbox_cat.png', '/data/local/tmp/external.jpg']
    }],
    reasoningEffort: 'off',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 128, repetitionPenalty: 1.0 },
    stopStrings: ['<|im_end|>']
  }, { onToken() {}, onDone() {}, onError(e) { throw new Error(e); } });

  assert.equal(res1.text, 'A red apple.');
  const sent1 = vEngHarness.lastStreamBody;
  assert.equal(sent1.prompt, undefined, 'multimodal CLI request must use messages instead of raw prompt');
  assert.equal(sent1.reasoning_effort, undefined);
  assert.equal(sent1.enable_thinking, undefined);
  assert.equal(sent1.messages.length, 1);
  assert.equal(sent1.messages[0].role, 'user');
  assert.deepEqual(sent1.messages[0].content, [
    { type: 'image_url', image_url: { url: PNG_DATA_URI } },
    { type: 'text', text: ' vs ' },
    { type: 'image_url', image_url: { url: 'file:///data/local/tmp/external.jpg' } },
    { type: 'text', text: ' Compare' }
  ]);

  // 2) 直接传 data:image URI 与仅带预格式化 ChatML prompt（无 request.messages，如 DockTest / inferWithImages）
  //    同时验证 cann_lm_server 结构化 SSE（delta.reasoning_content + delta.content）正确还原为 reasoning</think>answer
  vEngHarness.nextStreamSse =
    'data: {"choices":[{"delta":{"reasoning_content":"check pixels"}}]}\n\n' +
    'data: {"choices":[{"delta":{"content":"Red."},"finish_reason":"stop"}]}\n\n' +
    'data: [DONE]\n\n';
  const res2 = await svc.inferWithImages({
    modelId: 'q4-cli-vis',
    prompt: '<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWhat color?<|im_end|>\n<|im_start|>assistant\n<think>',
    defaults: { temperature: 0.0, topK: 0, topP: 1.0, maxTokens: 32, repetitionPenalty: 1.0 },
    stopStrings: []
  }, [JPEG_DATA_URI], { onToken() {}, onDone() {}, onError(e) { throw new Error(e); } });

  assert.equal(res2.text, 'check pixels</think>Red.');
  const sent2 = vEngHarness.lastStreamBody;
  assert.equal(sent2.reasoning_effort, undefined);
  assert.deepEqual(sent2.messages, [{
    role: 'user',
    content: [
      { type: 'image_url', image_url: { url: JPEG_DATA_URI } },
      { type: 'text', text: 'What color?' }
    ]
  }]);

  // 3) 卸载 CLI 代理后恢复 ModelEntry 原本的磁盘 hasVision 值
  await svc.unloadModel('q4-cli-vis');
  assert.equal(q4.hasVision, false);
});

await test('V04：EngineService 原生 NAPI 加载 Qwen4 透传 visionOmc/visionWeight 且不被 image_token_id 误判为 V4.7', async () => {
  vEngHarness.healthStatusCode = 503; // 强制走原生 NAPI 路径
  vEngHarness.nativeLoadCalls = [];
  vEngHarness.nativeGenerateCalls = [];

  const qDir = '/data/models/qwen4-native-vis';
  vEngHarness.dirs.add(qDir);
  vEngHarness.dirs.add(`${qDir}/weight`);
  vEngHarness.dirs.add(`${qDir}/vision`);
  vEngHarness.dirs.add(`${qDir}/vision/weight`);
  vEngHarness.files.set(`${qDir}/model.json`, Buffer.from(JSON.stringify({
    model_config: { model_type: 'qwen4', image_token_id: 248056, hidden_size: 2048 }
  })));
  vEngHarness.files.set(`${qDir}/weight/weight_0.weight`, Buffer.from('w'));
  vEngHarness.files.set(`${qDir}/vision/vision.omc`, Buffer.from('vis-omc'));
  vEngHarness.files.set(`${qDir}/vision/weight/weight_0.weight`, Buffer.from('vis-w'));

  const q4Native = makeModelEntry({
    id: 'q4-native',
    name: 'Qwen4-35B-A3B',
    dir: qDir,
    packageRoot: qDir,
    prefillOmc: `${qDir}/prefill.omc`,
    decodeOmc: `${qDir}/verify_s4.omc`,
    prefillWeight: `${qDir}/weight`,
    decodeWeight: `${qDir}/weight`,
    metaJson: `${qDir}/model.json`,
    visionOmc: `${qDir}/vision/vision.omc`,
    visionWeight: `${qDir}/vision/weight`,
    hasVision: true
  });

  const svc = new VEngMod.EngineService();
  svc.setCacheDir('/app/cache');
  assert.equal(await svc.loadModel(q4Native), true);
  assert.equal(svc.isCliProxy('q4-native'), false);
  await svc.prefetchVision('q4-native', ['/app/cache/sandbox_cat.png']);
  assert.deepEqual(vEngHarness.warmed, ['q4-native', ['/app/cache/sandbox_cat.png']]);
  assert.equal(svc.supportsVision('q4-native'), true);
  assert.equal(vEngHarness.nativeLoadCalls.length, 1);
  assert.equal(vEngHarness.nativeLoadCalls[0].modelFamily, 'qwen4');
  assert.equal(vEngHarness.nativeLoadCalls[0].visionOmc, `${qDir}/vision/vision.omc`);
  assert.equal(vEngHarness.nativeLoadCalls[0].visionWeight, `${qDir}/vision/weight`);
  assert.equal(vEngHarness.nativeLoadCalls[0].sharedWeight, true);

  // 原生推理：Qwen4 不得被 normalizePromptForFamily 注入 V4.7 的 <think>\n\n</think>\n\n
  const q4Prompt = PromptBuilder.buildChatPrompt(
    q4Native,
    [{ role: 'user', content: 'What color?', images: ['/tmp/red.png'] }],
    0,
    { reasoningEffort: 'off' }
  );
  const res = await svc.infer({
    modelId: 'q4-native',
    prompt: q4Prompt,
    images: ['file:///tmp/red.png'],
    defaults: { temperature: 0.0, topK: 0, topP: 1.0, maxTokens: 16, repetitionPenalty: 1.0 },
    stopStrings: ['<|im_end|>']
  }, { onToken() {}, onDone() {}, onError(e) { throw new Error(e); } });
  assert.equal(res.text, 'RED');
  assert.equal(vEngHarness.nativeGenerateCalls.length, 1);
  assert.deepEqual(vEngHarness.nativeGenerateCalls[0].imagePaths, ['/tmp/red.png']);
  assert.ok(vEngHarness.nativeGenerateCalls[0].prompt.includes('<|im_start|>user\n[[image]]What color?<|im_end|>'));
  assert.ok(!vEngHarness.nativeGenerateCalls[0].prompt.includes('<think>\n\n</think>\n\n'));
});

// ============================================================================
// 4. HttpServer.ets：OpenAI /v1/chat/completions 多模态解析 + CLI/NAPI 临时文件清理
// ============================================================================

const vHttpHarness = {
  loadedModels: [],
  visionIds: new Set(),
  cliIds: new Set(),
  inferCalls: [],
  inferRunner: null,
  onConnect: null,
  tempFiles: new Map(),
  unlinked: [],
  settings: {
    defaultModelId: '',
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 512, repetitionPenalty: 1.1 }
  }
};
globalThis.__vHttpHarness = vHttpHarness;

const vHttpSocketMockUrl = makeMockUrl(`
  export const socket = {
    constructTCPSocketServerInstance() {
      return {
        on(ev, fn) { if (ev === 'connect') globalThis.__vHttpHarness.onConnect = fn; },
        async listen() {},
        async close() {}
      };
    }
  };
`);
const vHttpFsMockUrl = makeMockUrl(`
  let fdSeq = 1;
  const openMap = new Map();
  export const fileIo = {
    OpenMode: { READ_ONLY: 1, WRITE_ONLY: 2, READ_WRITE: 4, CREATE: 8, TRUNC: 16 },
    openSync(p) {
      const fd = fdSeq++;
      globalThis.__vHttpHarness.tempFiles.set(p, Buffer.alloc(0));
      openMap.set(fd, p);
      return { fd };
    },
    writeSync(fd, buf) {
      const p = openMap.get(fd);
      const prev = globalThis.__vHttpHarness.tempFiles.get(p) || Buffer.alloc(0);
      const chunk = Buffer.from(new Uint8Array(buf));
      globalThis.__vHttpHarness.tempFiles.set(p, Buffer.concat([prev, chunk]));
      return chunk.length;
    },
    closeSync(fd) { openMap.delete(fd); },
    unlinkSync(p) {
      globalThis.__vHttpHarness.unlinked.push(p);
      globalThis.__vHttpHarness.tempFiles.delete(p);
    }
  };
`);
const vHttpEngineMockUrl = makeMockUrl(`
  export const engineService = {
    loadedModels() { return globalThis.__vHttpHarness.loadedModels; },
    supportsVision(id) { return globalThis.__vHttpHarness.visionIds.has(id); },
    isCliProxy(id) { return globalThis.__vHttpHarness.cliIds.has(id); },
    infer(req, handlers) {
      globalThis.__vHttpHarness.inferCalls.push({ req, handlers });
      if (globalThis.__vHttpHarness.inferRunner) {
        return globalThis.__vHttpHarness.inferRunner(req, handlers);
      }
      return Promise.resolve({ text: '', finishReason: 'stop', tokens: 0 });
    },
    cancelRequest() { return true; }
  };
`);
const vHttpSrc = readEts('service/HttpServer.ets')
  .replace(/from '@kit\.NetworkKit'/g, `from '${vHttpSocketMockUrl}'`)
  .replace(/from '@kit\.CoreFileKit'/g, `from '${vHttpFsMockUrl}'`)
  .replace(/from '@kit\.BasicServicesKit'/g, `from '${makeMockUrl('export const BusinessError = undefined;')}'`)
  .replace(/from '@kit\.ArkTS'/g, `from '${arkTsUtilMockUrl}'`)
  .replace(/from '\.\/EngineService'/g, `from '${vHttpEngineMockUrl}'`)
  .replace(/from '\.\/SettingsStore'/g, `from '${makeMockUrl('export const settingsStore = { current() { return globalThis.__vHttpHarness.settings; } };')}'`)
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
const VHttpMod = await import(toDataUrl(stripEts(vHttpSrc)));

let httpClientSeq = 1;
function makeConn() {
  const listeners = {};
  const sent = [];
  let resolveClose;
  const closed = new Promise(r => { resolveClose = r; });
  return {
    clientId: httpClientSeq++,
    on(ev, fn) { listeners[ev] = fn; },
    async send(pkt) { sent.push(pkt.data); },
    async close() { resolveClose(); },
    emitMessage(str) {
      const bytes = new TextEncoder().encode(str);
      listeners.message({ message: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) });
    },
    emitClose() { if (listeners.close) listeners.close(); },
    waitClosed() { return closed; },
    response() { return sent.join(''); }
  };
}

const httpSrv = new VHttpMod.HttpServer();
await httpSrv.start('127.0.0.1', 11434, 'k', '/app/cache');

const cliVisModel = makeModelEntry({ id: 'q4-cli', name: 'Qwen4-CLI', hasVision: true });
const nativeVisModel = makeModelEntry({ id: 'q4-native', name: 'Qwen4-Native', hasVision: true });
const textOnlyModel = makeModelEntry({ id: 'q4-text', name: 'Qwen4-TextOnly', hasVision: false });
vHttpHarness.loadedModels = [cliVisModel, nativeVisModel, textOnlyModel];
vHttpHarness.visionIds.add('q4-cli');
vHttpHarness.visionIds.add('q4-native');
vHttpHarness.cliIds.add('q4-cli');

async function postChat(payloadObj) {
  const body = JSON.stringify(payloadObj);
  const raw = `POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer k\r\nContent-Type: application/json\r\nContent-Length: ${Buffer.byteLength(body)}\r\n\r\n${body}`;
  const conn = makeConn();
  vHttpHarness.onConnect(conn);
  conn.emitMessage(raw);
  await conn.waitClosed();
  return conn.response();
}

await test('V05：HttpServer 多模态 content 数组解析（CLI 保留 data URI、Native 落盘 cacheDir 并 finally 清理、400 校验）', async () => {
  // 1) CLI 模式：data URI 原样保留，不写临时文件，多图与 file:// 正确提取
  vHttpHarness.inferCalls = [];
  vHttpHarness.tempFiles.clear();
  vHttpHarness.unlinked = [];
  vHttpHarness.inferRunner = (_req, handlers) => {
    handlers.onDone('</think>Two images seen.', 'stop', 4);
    return Promise.resolve({ text: '</think>Two images seen.', finishReason: 'stop', tokens: 4 });
  };

  const respCli = await postChat({
    model: 'Qwen4-CLI',
    reasoning_effort: 'off',
    messages: [{
      role: 'user',
      content: [
        { type: 'image_url', image_url: { url: PNG_DATA_URI } },
        { type: 'text', text: ' and ' },
        { type: 'image_url', image_url: { url: 'file:///data/local/tmp/b.jpg' } }
      ]
    }]
  });
  assert.ok(respCli.startsWith('HTTP/1.1 200 OK'));
  assert.equal(vHttpHarness.tempFiles.size, 0, 'CLI mode must not write temp files for data URIs');
  const cliReq = vHttpHarness.inferCalls[0].req;
  assert.deepEqual(cliReq.images, [PNG_DATA_URI, '/data/local/tmp/b.jpg']);
  assert.equal(cliReq.messages.length, 1);
  assert.deepEqual(cliReq.messages[0].images, [PNG_DATA_URI, '/data/local/tmp/b.jpg']);
  assert.ok(cliReq.prompt.includes('[[image]] and [[image]]'));

  // 2) Native NAPI 模式：data URI 解码到 /app/cache/http_mm_*.png，并在 onDone 后自动 unlink 清理
  vHttpHarness.inferCalls = [];
  vHttpHarness.tempFiles.clear();
  vHttpHarness.unlinked = [];
  let tempPathDuringInfer = '';
  let tempBytesDuringInfer = null;
  vHttpHarness.inferRunner = (req, handlers) => {
    tempPathDuringInfer = req.images[0];
    tempBytesDuringInfer = vHttpHarness.tempFiles.get(tempPathDuringInfer);
    handlers.onDone('</think>Native OK', 'stop', 2);
    return Promise.resolve({ text: '</think>Native OK', finishReason: 'stop', tokens: 2 });
  };
  const respNative = await postChat({
    model: 'Qwen4-Native',
    messages: [{
      role: 'user',
      content: [
        { type: 'image_url', image_url: { url: PNG_DATA_URI } },
        { type: 'text', text: 'Describe' }
      ]
    }]
  });
  assert.ok(respNative.startsWith('HTTP/1.1 200 OK'));
  assert.ok(tempPathDuringInfer.startsWith('/app/cache/http_mm_') && tempPathDuringInfer.endsWith('.png'));
  assert.deepEqual(Array.from(tempBytesDuringInfer), Array.from(PNG_BYTES));
  assert.equal(vHttpHarness.tempFiles.size, 0, 'temp file must be deleted after completion');
  assert.ok(vHttpHarness.unlinked.includes(tempPathDuringInfer));

  // 3) Native 推理报错也清理临时文件
  vHttpHarness.tempFiles.clear();
  vHttpHarness.unlinked = [];
  vHttpHarness.inferRunner = (_req, handlers) => {
    handlers.onError('vision decode error');
    return Promise.resolve({ text: '', finishReason: 'error', tokens: 0 });
  };
  const respErr = await postChat({
    model: 'Qwen4-Native',
    messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: JPEG_DATA_URI } }] }]
  });
  assert.ok(respErr.startsWith('HTTP/1.1 500'));
  assert.equal(vHttpHarness.tempFiles.size, 0, 'temp file must be deleted on error');
  assert.equal(vHttpHarness.unlinked.length, 1);

  // 4) 非视觉模型传图、路径穿越、畸形 image_url 一律返回 HTTP 400
  const respNoVis = await postChat({
    model: 'Qwen4-TextOnly',
    messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: PNG_DATA_URI } }] }]
  });
  assert.ok(respNoVis.startsWith('HTTP/1.1 400 Bad Request'));

  const respTraversal = await postChat({
    model: 'Qwen4-CLI',
    messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'file:///data/../etc/passwd' } }] }]
  });
  assert.ok(respTraversal.startsWith('HTTP/1.1 400 Bad Request'));

  const respBadPart = await postChat({
    model: 'Qwen4-CLI',
    messages: [{ role: 'user', content: [{ type: 'image_url', image_url: {} }] }]
  });
  assert.ok(respBadPart.startsWith('HTTP/1.1 400 Bad Request'));
});

// ============================================================================
// 5. ChatSession & ChatPage 视觉启用与多模态透传
// ============================================================================

const vChatHarness = {
  model: makeModelEntry({ id: 'q4-cli-ui', name: 'Qwen4-35B-A3B', hasVision: true }),
  supportsVision: true,
  inferCalls: []
};
globalThis.__vChatHarness = vChatHarness;

const vChatEngineMockUrl = makeMockUrl(`
  export const engineService = {
    isModelBusy() { return false; },
    supportsVision() { return globalThis.__vChatHarness.supportsVision; },
    prefetchVision(id, paths) { globalThis.__vChatHarness.warmed = paths; },
    infer(req, handlers) {
      globalThis.__vChatHarness.inferCalls.push(req);
      handlers.onDone("</think>Nice photo!", "stop", 3);
      return Promise.resolve({ text: "</think>Nice photo!", finishReason: "stop", tokens: 3 });
    },
    cancelRequest() { return true; }
  };
`);
const vChatSrc = readEts('service/ChatSession.ets')
  .replace(/from '\.\/AppService'/g, `from '${makeMockUrl('export const appService = { loadedModels() { return [globalThis.__vChatHarness.model]; }, getSettings() { return { defaults: { temperature: 0.7, topK: 40, topP: 0.9, maxTokens: 512, repetitionPenalty: 1.1 } }; } };')}'`)
  .replace(/from '\.\.\/model\/Constants'/g, `from '${constantsUrl}'`)
  .replace(/from '\.\/EngineService'/g, `from '${vChatEngineMockUrl}'`)
  .replace(/from '\.\/ErrorCatalog'/g, `from '${errorCatalogUrl}'`)
  .replace(/from '\.\/LogService'/g, `from '${logMockUrl}'`)
  .replace(/from '\.\/PromptBuilder'/g, `from '${promptBuilderUrl}'`)
  .replace(/from '\.\.\/model\/ThinkParser'/g, `from '${thinkParserUrl}'`)
  .replace(/from '\.\.\/model\/Types'/g, `from '${typesUrl}'`);
const VChatMod = await import(toDataUrl(stripEts(vChatSrc)));

await test('V06：ChatSession 与 ChatPage 响应 hasVision=true（含 CLI 视觉模型），透传 images 与 messages', () => {
  const cs = VChatMod.chatSession;
  cs.clearAll();
  vChatHarness.inferCalls = [];
  vChatHarness.model.hasVision = true;
  vChatHarness.supportsVision = true;

  assert.equal(cs.currentModelHasVision(), true);
  cs.addPendingImages(['/app/cache/chat_images/img_1.png']);
  assert.deepEqual(cs.pendingImages, ['/app/cache/chat_images/img_1.png']);
  assert.deepEqual(vChatHarness.warmed, cs.pendingImages);
  cs.removePendingImage(0);
  assert.deepEqual(vChatHarness.warmed, []);
  cs.addPendingImages(['/app/cache/chat_images/img_1.png']);

  const code = cs.send('这张图里有什么？');
  assert.equal(code, '');
  assert.deepEqual(cs.pendingImages, []);
  assert.equal(vChatHarness.inferCalls.length, 1);
  const req = vChatHarness.inferCalls[0];
  assert.deepEqual(req.images, ['/app/cache/chat_images/img_1.png']);
  assert.equal(req.messages.length, 1);
  assert.deepEqual(req.messages[0].images, ['/app/cache/chat_images/img_1.png']);
  assert.ok(req.prompt.includes('<|im_start|>user\n[[image]]这张图里有什么？<|im_end|>'));

  // 关闭视觉后拒绝发送带图消息
  vChatHarness.model.hasVision = false;
  vChatHarness.supportsVision = false;
  assert.equal(cs.currentModelHasVision(), false);
  assert.equal(cs.send('test', ['/app/cache/a.png']), VChatMod.CHAT_NO_VISION);

  // 静态验证 ChatPage.ets 图片选择器按钮严格绑定 hasVision（同时覆盖 ModelEntry.hasVision 与 engineService.supportsVision）
  const chatPageSrc = readEts('view/ChatPage.ets');
  assert.ok(chatPageSrc.includes('current.hasVision === true || engineService.supportsVision(current.id)'));
  assert.ok(chatPageSrc.includes('if (this.hasVision)'));
  assert.ok(chatPageSrc.includes('DocumentViewPicker'));
});

await test('V07：聊天页无档位选择，多轮请求使用默认模板', () => {
  const cs = VChatMod.chatSession;
  cs.clearAll();
  vChatHarness.inferCalls = [];
  vChatHarness.model = makeModelEntry({ id: 'q4-effort', name: 'Qwen4-35B-A3B', hasVision: true });
  vChatHarness.supportsVision = true;

  assert.equal(cs.send('第一轮：快速回答', ['/app/cache/chat_images/img_1.png']), '');
  assert.equal(vChatHarness.inferCalls.length, 1);
  const req1 = vChatHarness.inferCalls[0];
  assert.equal(req1.reasoningEffort, undefined);
  assert.equal(req1.enableThinking, undefined);
  assert.ok(req1.prompt.includes('Reasoning effort is set to high.'));
  assert.equal(cs.send('第二轮：深度推理'), '');
  assert.equal(vChatHarness.inferCalls.length, 2);
  const req2 = vChatHarness.inferCalls[1];
  assert.equal(req2.reasoningEffort, undefined);
  assert.equal(req2.enableThinking, undefined);
  assert.equal(req2.prompt.split('Reasoning effort is set to ').length, 2);
  assert.ok(req2.prompt.includes('Reasoning effort is set to high.'));
  vChatHarness.model = makeModelEntry({ id: 'minicpm-chat', name: 'MiniCPM-V-4.7', hasVision: true });
  cs.clearAll();
  assert.equal(cs.send('普通模型消息'), '');
  const miniRequest = vChatHarness.inferCalls[2];
  assert.equal(miniRequest.reasoningEffort, undefined);

  const chatPageSrc = readEts('view/ChatPage.ets');
  assert.doesNotMatch(chatPageSrc, /reasoningEffort|CHAT_REASONING_EFFORTS/i);
});

console.log(`\nVision tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
