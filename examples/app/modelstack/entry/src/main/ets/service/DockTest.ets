/*
 * infiniLLM推理器 — 无界面服务层自测入口（aa start 参数驱动）
 *
 * 用途：不加载 UI，直接调用正式服务层 modelStore / engineService 完成逐包调测。
 * 触发方式：aa start 时通过 --ps 传入 dockTest <suite>（传了 dockTest 即进入无头模式）。
 * 日志：全部通过 hilog 以 %{public}s 输出，行前缀 "MDTEST " 便于过滤。
 *
 * 支持的测试项（<suite> 可逗号组合，all 表示全部）：
 *   scan      模型发现 / 列表 / 布局探测结果（含原始目录清单）
 *   usage     本机 HTTP 非流式与 SSE 计数校验
 *   text      逐包加载 + 文本流式生成
 *   cancel    生成中取消，校验取消结果
 *   retry     取消后再发一次请求（不取消单独跑时为普通复测）
 *   reload    卸载 -> 重新加载 -> 再生成短文本
 *   image     V4.7 图片推理（通过 EngineService.infer + ImageInferenceRequest.imagePaths）
 *   negative  直接异平台负例：扫描范围内异平台目录构建/直接加载均被拦截
 *
 * 参数（每个参数都是独立的一组 `--ps <key> <value>`）：
 *   dockTest <suite|1|true>   触发键（必填，值可同时作为 suite）
 *   suite <suite>             可选测试项，覆盖 dockTest 的值
 *   model <id/name/子串>      可选模型过滤（逗号可多选；缺省全部已识别模型）
 *   prompt <text>             文本测试提示词（缺省英文短问题）
 *   imagePrompt <text>        图片测试提问（缺省英文颜色提问）
 *   image <path>              图片文件路径（应用可读绝对路径或相对 filesDir；缺省查找 red.png 等）
 *   images <a,b,...>          按顺序提交多图，优先于 image
 *   imageExpect <text>        图片回答必须包含的文本（可选，如 RED；缺省只要求有效出字）
 *   negativeDir <path|name>   异平台目录（绝对路径或 models 下目录名；缺省自动找未注册模型目录）
 *   maxTokens <n>             文本测试最大输出 token（缺省 64）
 *   keepLoaded 1              测试完不卸载（缺省每个模型测试后卸载以释放内存）
 *
 * 示例：
 *   aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr --ps dockTest all
 *   aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr --ps dockTest image \
 *     --ps model V4.7 --ps image red.png --ps imageExpect RED
 */

import { common, Want } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { PackageProbe } from '../model/ModelLayout';
import {
  DownloadTask,
  GenerationDefaults,
  InferenceHandlers,
  InferenceRequest,
  InferenceResult,
  MarketModelItem,
  ModelEntry,
  ModelSource,
  ModelState
} from '../model/Types';
import { GitCodeDirVariant, gitCodeDirVariantsForModel, gitCodeVersionedId } from '../model/GitCodeDir';
import { resolveOffloadSlots } from '../model/ModelPolicy';
import { downloadManager } from './DownloadManager';
import { buildChatPrompt, PromptMessage } from './PromptBuilder';
import { engineService, ImageInferenceRequest } from './EngineService';
import { modelStore } from './ModelStore';
import { checkHttpUsage } from './UsageSmoke';

const DOMAIN: number = 0x0C1A;
const TAG: string = 'DockTest';
const DEFAULT_PROMPT: string = 'What is 2+3? Reply with one short sentence. /no_think';
const DEFAULT_IMAGE_PROMPT: string = 'What color fills this image? Answer RED or BLUE only. /no_think';
const DEFAULT_MAX_TOKENS: number = 64;
const CANCEL_MAX_TOKENS: number = 256;
const RELOAD_PROMPT: string = 'Reply with the single word: OK /no_think';
const DEFAULT_IMAGE_NAMES: string[] = [
  'test.png', 'test.jpg', 'test.jpeg', 'red.png', 'blue.png', 'image.png', 'image.jpg', 'image.jpeg'
];
const IMAGE_DIRS: string[] = ['', 'images/', 'models/'];

let running: boolean = false;

// ── 参数与套件 ───────────────────────────────────────────────────────────────

interface TestFlags {
  scan: boolean;
  usage: boolean;
  text: boolean;
  cancel: boolean;
  retry: boolean;
  reload: boolean;
  image: boolean;
  negative: boolean;
  install: boolean;
}

interface DockTestParams {
  suites: string;
  modelFilter: string;
  prompt: string;
  imagePrompt: string;
  imagePaths: string[];
  imageExpect: string;
  negativeDir: string;
  maxTokens: number;
  keepLoaded: boolean;
  offloadSlots: number;
}

interface TestCounters {
  passed: number;
  failed: number;
  skipped: number;
}

interface InferOptions {
  tag: string;
  cancelOnFirstToken: boolean;
}

interface InferOutcome {
  ok: boolean;
  error: string;
  finishReason: string;
  tokens: number;
  text: string;
  tokenEvents: number;
  ttftMs: number;
  durationMs: number;
  canceled: boolean;
  cancelCalled: boolean;
  cancelIssued: boolean;
  cancelAccepted: boolean;
}

function joinPath(dir: string, name: string): string {
  if (dir.length === 0) {
    return name;
  }
  if (dir.endsWith('/')) {
    return dir + name;
  }
  return dir + '/' + name;
}

function baseName(path: string): string {
  const index = path.lastIndexOf('/');
  return index >= 0 ? path.substring(index + 1) : path;
}

function errorText(err: Object): string {
  if (err instanceof Error && err.message.length > 0) {
    return err.message;
  }
  try {
    return JSON.stringify(err);
  } catch (jsonErr) {
    return `${err}`;
  }
}

function normalizeKey(key: string): string {
  const dot = key.lastIndexOf('.');
  const base = dot >= 0 ? key.substring(dot + 1) : key;
  let out = '';
  for (let i = 0; i < base.length; i++) {
    const ch = base.charAt(i).toLowerCase();
    if (ch !== '_' && ch !== '-') {
      out += ch;
    }
  }
  return out;
}

function collectParams(want: Want): Map<string, string> {
  const result: Map<string, string> = new Map<string, string>();
  if (want === undefined || want === null || want.parameters === undefined || want.parameters === null) {
    return result;
  }
  let record: Record<string, Object>;
  try {
    record = want.parameters as Record<string, Object>;
  } catch (err) {
    return result;
  }
  const keys: string[] = Object.keys(record);
  for (const key of keys) {
    let value: Object | undefined = undefined;
    try {
      value = record[key];
    } catch (err) {
      continue;
    }
    if (value === undefined || value === null) {
      continue;
    }
    let text = '';
    if (typeof value === 'string') {
      text = value as string;
    } else if (typeof value === 'number' || typeof value === 'boolean') {
      text = `${value}`;
    } else {
      try {
        text = JSON.stringify(value);
      } catch (jsonErr) {
        text = '';
      }
    }
    if (text.length >= 2 &&
      ((text.startsWith('"') && text.endsWith('"')) || (text.startsWith("'") && text.endsWith("'")))) {
      text = text.substring(1, text.length - 1);
    }
    result.set(key, text);
    const normKey: string = '@' + normalizeKey(key);
    if (!result.has(normKey)) {
      result.set(normKey, text);
    }
  }
  return result;
}

function findParam(map: Map<string, string>, names: string[]): string | undefined {
  for (const name of names) {
    const exact: string | undefined = map.get(name);
    if (exact !== undefined) {
      return exact;
    }
    const normalized: string | undefined = map.get('@' + normalizeKey(name));
    if (normalized !== undefined) {
      return normalized;
    }
  }
  return undefined;
}

function parseBoolText(text: string | undefined): boolean {
  if (text === undefined) {
    return false;
  }
  const lower: string = text.trim().toLowerCase();
  return lower === '1' || lower === 'true' || lower === 'yes' || lower === 'on';
}

function parseParams(want: Want): DockTestParams {
  const map: Map<string, string> = collectParams(want);
  const trigger: string | undefined = findParam(map, ['dockTest', 'dock_test', 'docktest', 'mdtest']);
  const suiteParam: string | undefined = findParam(map, ['suite', 'test', 'action']);
  let suites = 'all';
  if (suiteParam !== undefined && suiteParam.trim().length > 0) {
    suites = suiteParam.trim();
  } else if (trigger !== undefined && trigger.trim().length > 0) {
    const lower: string = trigger.trim().toLowerCase();
    if (lower !== '1' && lower !== 'true' && lower !== 'yes' && lower !== 'on') {
      suites = trigger.trim();
    }
  }
  const modelFilter: string | undefined = findParam(map, ['model', 'modelId', 'models']);
  const promptRaw: string | undefined = findParam(map, ['prompt', 'question']);
  const imagePromptRaw: string | undefined = findParam(map, ['imagePrompt', 'imageQuestion', 'visionPrompt']);
  const imageRaw: string | undefined = findParam(map, ['image', 'imagePath', 'imageFile']);
  const imagesRaw: string | undefined = findParam(map, ['images']);
  const imageExpectRaw: string | undefined = findParam(map, ['imageExpect', 'expect', 'expectText']);
  const negativeRaw: string | undefined = findParam(map, ['negativeDir', 'crossPlatformDir', 'foreignDir']);
  const maxTokensRaw: string | undefined = findParam(map, ['maxTokens', 'max_tokens', 'max']);
  let maxTokens: number = DEFAULT_MAX_TOKENS;
  if (maxTokensRaw !== undefined && maxTokensRaw.trim().length > 0) {
    const parsed: number = parseInt(maxTokensRaw.trim(), 10);
    if (parsed > 0) {
      maxTokens = Math.min(parsed, 2048);
    }
  }
  const keepLoaded: boolean = parseBoolText(findParam(map, ['keepLoaded', 'keep', 'keep_loaded']));
  const offloadModeRaw: string | undefined = findParam(map, ['offloadMode', 'offload_mode', 'offload']);
  const offloadSlotsRaw: string | undefined = findParam(map, ['offloadSlots', 'offload_slots']);
  let offloadSlotsOverride: number | undefined = undefined;
  if (offloadSlotsRaw !== undefined && offloadSlotsRaw.trim().length > 0) {
    const parsedSlots: number = parseInt(offloadSlotsRaw.trim(), 10);
    if (!isNaN(parsedSlots)) {
      offloadSlotsOverride = parsedSlots;
    }
  }
  const offloadSlots: number = resolveOffloadSlots(
    offloadModeRaw !== undefined ? offloadModeRaw : 'auto', offloadSlotsOverride);
  return {
    suites: suites,
    modelFilter: modelFilter !== undefined ? modelFilter.trim() : '',
    prompt: promptRaw !== undefined && promptRaw.length > 0 ? promptRaw : DEFAULT_PROMPT,
    imagePrompt: imagePromptRaw !== undefined && imagePromptRaw.length > 0 ? imagePromptRaw : DEFAULT_IMAGE_PROMPT,
    imagePaths: imagesRaw !== undefined ? imagesRaw.split(',') : (imageRaw ? [imageRaw.trim()] : []),
    imageExpect: imageExpectRaw !== undefined ? imageExpectRaw.trim() : '',
    negativeDir: negativeRaw !== undefined ? negativeRaw.trim() : '',
    maxTokens: maxTokens,
    keepLoaded: keepLoaded,
    offloadSlots: offloadSlots
  };
}

function parseFlags(suites: string, invalid: string[]): TestFlags {
  const flags: TestFlags = {
    scan: false,
    usage: false,
    text: false,
    cancel: false,
    retry: false,
    reload: false,
    image: false,
    negative: false,
    install: false
  };
  const tokens: string[] = suites.split(',');
  for (const raw of tokens) {
    const token: string = raw.trim().toLowerCase();
    if (token.length === 0) {
      continue;
    }
    switch (token) {
      case 'all':
        flags.scan = true;
        flags.text = true;
        flags.cancel = true;
        flags.retry = true;
        flags.reload = true;
        flags.image = true;
        flags.negative = true;
        break;
      case 'scan':
        flags.scan = true;
        break;
      case 'usage':
        flags.usage = true;
        break;
      case 'text':
      case 'stream':
      case 'generate':
        flags.text = true;
        break;
      case 'cancel':
      case 'abort':
        flags.cancel = true;
        break;
      case 'retry':
        flags.retry = true;
        break;
      case 'reload':
      case 'unload':
      case 'unload_reload':
        flags.reload = true;
        break;
      case 'image':
      case 'vision':
      case 'multimodal':
        flags.image = true;
        break;
      case 'negative':
      case 'negative_direct':
      case 'platform':
        flags.negative = true;
        break;
      case 'install':
      case 'download':
        flags.install = true;
        break;
      default:
        invalid.push(token);
        break;
    }
  }
  return flags;
}

/** EntryAbility 判定：只要传入 dockTest 键即进入无头测试，不加载 UI */
export function dockTestRequested(want: Want): boolean {
  if (want === undefined || want === null) {
    return false;
  }
  const map: Map<string, string> = collectParams(want);
  return findParam(map, ['dockTest', 'dock_test', 'docktest', 'mdtest']) !== undefined;
}

// ── hilog 公共日志（结构化单行）────────────────────────────────────────────

function escapeJson(value: string): string {
  let out = '';
  for (let i = 0; i < value.length; i++) {
    const ch: string = value.charAt(i);
    const code: number = value.charCodeAt(i);
    if (ch === '"') {
      out += '\\"';
    } else if (ch === '\\') {
      out += '\\\\';
    } else if (ch === '\n') {
      out += '\\n';
    } else if (ch === '\r') {
      out += '\\r';
    } else if (ch === '\t') {
      out += '\\t';
    } else if (code < 0x20) {
      let hex: string = code.toString(16);
      while (hex.length < 4) {
        hex = '0' + hex;
      }
      out += '\\u' + hex;
    } else {
      out += ch;
    }
  }
  return out;
}

function truncate(value: string, max: number): string {
  if (value.length <= max) {
    return value;
  }
  return value.substring(0, max) + `...(len=${value.length})`;
}

function fStr(key: string, value: string, max: number = 400): string {
  return `"${key}":"${escapeJson(truncate(value, max))}"`;
}

function fNum(key: string, value: number): string {
  const safe: number = isFinite(value) ? value : 0;
  return `"${key}":${safe}`;
}

function fBool(key: string, value: boolean): string {
  return `"${key}":${value ? 'true' : 'false'}`;
}

function logEvent(event: string, fields: string[]): void {
  const body: string = fields.length > 0 ? ',' + fields.join(',') : '';
  const line: string = `MDTEST {"event":"${escapeJson(event)}"${body}}`;
  hilog.warn(DOMAIN, TAG, '%{public}s', line);
}

function logTextChunks(event: string, modelTag: string, text: string): void {
  const CHUNK: number = 400;
  if (text.length === 0) {
    logEvent(event, [fStr('model', modelTag), fNum('index', 0), fNum('total', 0), fStr('text', '', 10)]);
    return;
  }
  const total: number = Math.ceil(text.length / CHUNK);
  let index: number = 0;
  for (let i = 0; i < text.length; i += CHUNK) {
    logEvent(event, [
      fStr('model', modelTag),
      fNum('index', index),
      fNum('total', total),
      fStr('text', text.substring(i, i + CHUNK), 500)
    ]);
    index++;
  }
}

function record(counters: TestCounters, ok: boolean, skip: boolean): void {
  if (skip) {
    counters.skipped++;
  } else if (ok) {
    counters.passed++;
  } else {
    counters.failed++;
  }
}

// ── 扫描与布局 ───────────────────────────────────────────────────────────────

function listRawDirs(root: string): string[] {
  const out: string[] = [];
  let names: string[] = [];
  try {
    names = fs.listFileSync(root);
  } catch (err) {
    return out;
  }
  for (const name of names) {
    if (name === 'downloads' || name === 'index.json' || name.indexOf('.') === 0) {
      continue;
    }
    const full: string = joinPath(root, name);
    try {
      if (fs.statSync(full).isDirectory()) {
        out.push(full);
      }
    } catch (err) {
      // 跳过无法 stat 的条目
    }
  }
  return out;
}

function looksLikeModelDir(dir: string): boolean {
  let names: string[] = [];
  try {
    names = fs.listFileSync(dir);
  } catch (err) {
    return false;
  }
  for (const name of names) {
    const lower: string = name.toLowerCase();
    if (lower.endsWith('.omc') || lower === 'api_config.json' || lower === 'runner.json' ||
      lower === 'language-weight' || lower === 'vision-weight') {
      return true;
    }
    const full: string = joinPath(dir, name);
    try {
      if (!fs.statSync(full).isDirectory()) {
        continue;
      }
      const sub: string[] = fs.listFileSync(full);
      for (const child of sub) {
        if (child.toLowerCase().endsWith('.omc') || child.toLowerCase().endsWith('.weight')) {
          return true;
        }
      }
    } catch (err) {
      // 忽略无权限/不可读子目录
    }
  }
  return false;
}

function logScan(entries: ModelEntry[]): void {
  const root: string = modelStore.modelRoot();
  logEvent('scan', [fStr('root', root), fNum('modelCount', entries.length)]);
  for (const entry of entries) {
    logEvent('model', [
      fStr('id', entry.id),
      fStr('name', entry.name),
      fStr('enName', entry.enName),
      fStr('dir', entry.dir, 240),
      fStr('packageRoot', entry.packageRoot !== undefined ? entry.packageRoot : '', 240),
      fStr('compat', entry.compat),
      fStr('state', entry.state),
      fStr('lastError', entry.lastError, 300),
      fBool('hasModelDefaults', entry.hasModelDefaults === true),
      fNum('size', entry.size !== undefined ? entry.size : 0),
      fNum('chatTemplateLen', entry.chatTemplate !== undefined ? entry.chatTemplate.length : 0)
    ]);
    const pathFields: string[] = [
      fStr('id', entry.id),
      fStr('prefillOmc', entry.prefillOmc, 240),
      fStr('decodeOmc', entry.decodeOmc, 240),
      fStr('prefillWeight', entry.prefillWeight, 240),
      fStr('decodeWeight', entry.decodeWeight, 240),
      fStr('metaJson', entry.metaJson, 240),
      fStr('tokenizerPath', entry.tokenizerPath, 240),
      fStr('tokenizerType', entry.tokenizerType)
    ];
    logEvent('model_paths', pathFields);
    const probeFields: string[] = [fStr('id', entry.id)];
    try {
      const probe: PackageProbe = modelStore.probeLayout(entry);
      probeFields.push(fStr('probeKind', probe.kind));
      probeFields.push(fBool('probeHasVision', probe.hasVision));
      probeFields.push(fStr('probeVisionOmc', probe.visionOmc, 240));
      probeFields.push(fStr('probeVisionWeightDir', probe.visionWeightDir, 240));
      probeFields.push(fStr('probeLanguageWeightDir', probe.languageWeightDir, 240));
      probeFields.push(fStr('probeEmbeddingWeights', probe.embeddingWeights, 240));
      probeFields.push(fStr('probeConstantsDir', probe.constantsDir, 240));
    } catch (err) {
      probeFields.push(fStr('probeError', errorText(err as Object), 200));
    }
    logEvent('model_probe', probeFields);
  }
  const registered: string[] = [];
  for (const entry of entries) {
    registered.push(entry.dir);
    if (entry.packageRoot !== undefined) {
      registered.push(entry.packageRoot);
    }
  }
  const rawDirs: string[] = listRawDirs(root);
  logEvent('raw_dirs', [fNum('count', rawDirs.length)]);
  for (const dir of rawDirs) {
    logEvent('raw_dir', [
      fStr('name', baseName(dir)),
      fStr('path', dir),
      fBool('registered', registered.indexOf(dir) >= 0),
      fBool('modelLike', looksLikeModelDir(dir))
    ]);
  }
}

function selectEntries(filter: string): ModelEntry[] {
  const all: ModelEntry[] = modelStore.list().slice();
  if (filter.length === 0 || filter.toLowerCase() === 'all') {
    return all;
  }
  const tokens: string[] = filter.split(',');
  const out: ModelEntry[] = [];
  for (const entry of all) {
    const hay: string = `${entry.id} ${entry.name} ${entry.enName} ${entry.dir} ` +
      `${entry.packageRoot !== undefined ? entry.packageRoot : ''}`.toLowerCase();
    let matched: boolean = false;
    for (const raw of tokens) {
      const key: string = raw.trim().toLowerCase();
      if (key.length > 0 && hay.indexOf(key) >= 0) {
        matched = true;
        break;
      }
    }
    if (matched) {
      out.push(entry);
    }
  }
  return out;
}

// ── 推理执行 ────────────────────────────────────────────────────────────────

function makeRequest(entry: ModelEntry, userText: string, maxTokens: number): InferenceRequest {
  const messages: PromptMessage[] = [{ role: 'user', content: userText }];
  const prompt: string = buildChatPrompt(entry, messages);
  const defaults: GenerationDefaults = {
    temperature: entry.temperature !== undefined ? entry.temperature : 0.8,
    topK: entry.topK !== undefined ? entry.topK : 40,
    topP: entry.topP !== undefined ? entry.topP : 0.9,
    maxTokens: maxTokens,
    repetitionPenalty: entry.repetitionPenalty !== undefined ? entry.repetitionPenalty : 1.1
  };
  const stopStrings: string[] = entry.stopStrings !== undefined ? entry.stopStrings.slice() : [];
  return {
    modelId: entry.id,
    prompt: prompt,
    defaults: defaults,
    stopStrings: stopStrings
  };
}

function makeImageRequest(entry: ModelEntry, imagePaths: string[], userText: string,
  maxTokens: number): ImageInferenceRequest {
  const base: InferenceRequest = makeRequest(entry, userText, maxTokens);
  return {
    modelId: base.modelId,
    prompt: base.prompt,
    defaults: { temperature: 0, topK: 1, topP: 1, maxTokens: maxTokens, repetitionPenalty: 1 },
    stopStrings: base.stopStrings,
    imagePaths: imagePaths
  };
}

async function inferOnce(entry: ModelEntry, request: InferenceRequest, options: InferOptions): Promise<InferOutcome> {
  const startedAt: number = Date.now();
  let firstTokenMs: number = 0;
  let tokenEvents: number = 0;
  let doneText: string = '';
  let doneReason: string = '';
  let doneTokens: number = 0;
  let errorMessage: string = '';
  let cancelCalled: boolean = false;
  let cancelIssued: boolean = false;
  let cancelAccepted: boolean = false;

  const handlers: InferenceHandlers = {
    onToken: (piece: string) => {
      tokenEvents++;
      if (firstTokenMs === 0 && piece.length > 0) {
        firstTokenMs = Date.now();
      }
      logEvent('token', [
        fStr('model', entry.id),
        fStr('tag', options.tag),
        fNum('index', tokenEvents),
        fStr('text', piece, 300)
      ]);
      if (options.cancelOnFirstToken && !cancelCalled) {
        cancelCalled = true;
        cancelIssued = true;
        cancelAccepted = engineService.cancelActive(entry.id);
        logEvent('cancel_call', [
          fStr('model', entry.id),
          fStr('tag', options.tag),
          fBool('accepted', cancelAccepted)
        ]);
      }
    },
    onDone: (full: string, finishReason: string, tokens: number) => {
      doneText = full;
      doneReason = finishReason;
      doneTokens = tokens;
    },
    onError: (message: string) => {
      errorMessage = message;
    }
  };

  let result: InferenceResult | null = null;
  let thrown: string = '';
  try {
    result = await engineService.infer(request, handlers);
  } catch (err) {
    thrown = errorText(err as Object);
  }
  const durationMs: number = Date.now() - startedAt;
  const ttftMs: number = firstTokenMs > 0 ? firstTokenMs - startedAt : 0;

  let finishReason: string = doneReason;
  let tokens: number = doneTokens;
  let finalText: string = doneText;
  if (result !== null) {
    finishReason = result.finishReason;
    if (result.tokens > 0) {
      tokens = result.tokens;
    }
    if (result.text.length > 0) {
      finalText = result.text;
    }
  }
  if (errorMessage.length === 0 && thrown.length > 0) {
    errorMessage = thrown;
  }
  const lowerReason: string = finishReason.toLowerCase();
  const lowerError: string = errorMessage.toLowerCase();
  const canceled: boolean = lowerReason.indexOf('cancel') >= 0 || lowerError.indexOf('cancel') >= 0 ||
    lowerError.indexOf('status=5') >= 0;
  const ok: boolean = errorMessage.length === 0 && thrown.length === 0 && !canceled &&
    lowerReason !== 'error' && tokenEvents > 0 && finalText.trim().length > 0;

  logEvent('infer_done', [
    fStr('model', entry.id),
    fStr('tag', options.tag),
    fBool('ok', ok),
    fStr('finishReason', finishReason),
    fNum('tokens', tokens),
    fNum('tokenEvents', tokenEvents),
    fNum('ttftMs', ttftMs),
    fNum('durationMs', durationMs),
    fBool('canceled', canceled),
    fBool('cancelIssued', cancelIssued),
    fBool('cancelAccepted', cancelAccepted),
    fStr('error', errorMessage, 300),
    fNum('textLen', finalText.length)
  ]);
  logTextChunks('final_text', `${entry.id}/${options.tag}`, finalText);
  return {
    ok: ok,
    error: errorMessage,
    finishReason: finishReason,
    tokens: tokens,
    text: finalText,
    tokenEvents: tokenEvents,
    ttftMs: ttftMs,
    durationMs: durationMs,
    canceled: canceled,
    cancelCalled: cancelCalled,
    cancelIssued: cancelIssued,
    cancelAccepted: cancelAccepted
  };
}

// ── 图片测试 ────────────────────────────────────────────────────────────────

function findDefaultImage(filesDir: string): string {
  for (const dir of IMAGE_DIRS) {
    for (const name of DEFAULT_IMAGE_NAMES) {
      const candidate: string = dir.length === 0 ? joinPath(filesDir, name) : joinPath(joinPath(filesDir, dir), name);
      try {
        if (fs.accessSync(candidate)) {
          return candidate;
        }
      } catch (err) {
        // 文件不存在
      }
    }
  }
  return '';
}

function imageFileSize(path: string): number {
  try {
    return fs.statSync(path).size;
  } catch (err) {
    return -1;
  }
}

async function runImageCase(entry: ModelEntry, params: DockTestParams, counters: TestCounters): Promise<void> {
  let probe: PackageProbe | null = null;
  try {
    probe = modelStore.probeLayout(entry);
  } catch (err) {
    probe = null;
  }
  const hasVision: boolean = probe !== null && probe.hasVision;
  let engineVision: boolean = false;
  try {
    engineVision = engineService.supportsVision(entry.id);
  } catch (err) {
    engineVision = false;
  }
  logEvent('image_assets', [
    fStr('model', entry.id),
    fStr('family', probe !== null ? probe.kind : ''),
    fBool('hasVision', hasVision),
    fBool('engineSupportsVision', engineVision),
    fStr('visionOmc', probe !== null ? probe.visionOmc : ''),
    fStr('visionWeightDir', probe !== null ? probe.visionWeightDir : ''),
    fStr('imagePath', params.imagePaths.join(',')),
    fNum('imageCount', params.imagePaths.length),
    fNum('imageBytes', params.imagePaths.length > 0 ? imageFileSize(params.imagePaths[0]) : -1),
    fStr('imageExpect', params.imageExpect)
  ]);
  if (!hasVision) {
    logEvent('image', [
      fStr('model', entry.id),
      fBool('pass', false),
      fBool('skipped', true),
      fStr('reason', '模型包不含 vision.omc / vision-weight，跳过图片用例')
    ]);
    record(counters, false, true);
    return;
  }
  if (params.imagePaths.length === 0 || params.imagePaths.some((path: string) => imageFileSize(path) <= 0)) {
    logEvent('image', [
      fStr('model', entry.id),
      fBool('pass', false),
      fNum('imageBytes', params.imagePaths.length > 0 ? imageFileSize(params.imagePaths[0]) : -1),
      fStr('reason', '缺少可读图片文件：请通过 --ps image <应用可读路径> 传入')
    ]);
    record(counters, false, false);
    return;
  }
  if (!engineVision) {
    logEvent('image', [
      fStr('model', entry.id),
      fBool('pass', false),
      fStr('reason', '服务层未将该模型识别为支持视觉（EngineService.supportsVision=false）')
    ]);
    record(counters, false, false);
    return;
  }

  // 图片走正式服务层 EngineService：请求携带 imagePaths，占位符由服务层统一注入。
  const request: ImageInferenceRequest = makeImageRequest(entry, params.imagePaths, params.imagePrompt,
    Math.min(params.maxTokens, 128));
  const outcome: InferOutcome = await inferOnce(entry, request, { tag: 'image', cancelOnFirstToken: false });
  let expectMatched: boolean = true;
  if (params.imageExpect.length > 0) {
    expectMatched = outcome.text.toUpperCase().indexOf(params.imageExpect.toUpperCase()) >= 0;
  }
  const pass: boolean = outcome.ok && expectMatched;
  logEvent('image', [
    fStr('model', entry.id),
    fBool('pass', pass),
    fBool('textOk', outcome.ok),
    fBool('expectMatched', expectMatched),
    fStr('expect', params.imageExpect),
    fStr('finishReason', outcome.finishReason),
    fNum('tokens', outcome.tokens),
    fNum('chars', outcome.text.trim().length),
    fStr('answer', outcome.text.trim(), 300),
    fStr('error', outcome.error, 300)
  ]);
  record(counters, pass, false);
}

// ── 逐包测试 ────────────────────────────────────────────────────────────────

async function runOneModel(entry: ModelEntry, flags: TestFlags, params: DockTestParams,
  counters: TestCounters): Promise<void> {
  logEvent('model_begin', [fStr('id', entry.id), fStr('name', entry.name)]);
  const offloadOverride: number | undefined = params.offloadSlots > 0 ? params.offloadSlots : undefined;
  let loadOk: boolean = false;
  let loadThrown: string = '';
  try {
    loadOk = await engineService.loadModel(entry, offloadOverride);
  } catch (err) {
    loadThrown = errorText(err as Object);
  }
  const loadError: string = loadOk ? '' : (entry.lastError.length > 0 ? entry.lastError
    : (loadThrown.length > 0 ? loadThrown : engineService.lastErrorMessage()));
  logEvent('load', [
    fStr('id', entry.id),
    fBool('ok', loadOk),
    fNum('loadMs', engineService.loadDurationMs(entry.id)),
    fNum('offloadSlots', params.offloadSlots),
    fStr('error', loadError, 300)
  ]);
  record(counters, loadOk, false);
  if (!loadOk) {
    logEvent('model_skip_rest', [fStr('id', entry.id), fStr('reason', 'load failed')]);
    return;
  }

  if (flags.usage) {
    for (const stream of [false, true]) {
      try {
        const usage = await checkHttpUsage(entry.id, stream);
        logEvent('usage', [fStr('id', entry.id), fBool('stream', stream), fBool('pass', true),
          fStr('response', JSON.stringify(usage))]);
        record(counters, true, false);
      } catch (err) {
        logEvent('usage', [fStr('id', entry.id), fBool('stream', stream), fBool('pass', false),
          fStr('error', errorText(err as Object), 300)]);
        record(counters, false, false);
      }
    }
  }

  if (flags.text) {
    const outcome: InferOutcome = await inferOnce(entry,
      makeRequest(entry, params.prompt, params.maxTokens), { tag: 'text', cancelOnFirstToken: false });
    logEvent('text', [
      fStr('id', entry.id),
      fBool('pass', outcome.ok),
      fStr('finishReason', outcome.finishReason),
      fNum('tokens', outcome.tokens),
      fNum('chars', outcome.text.trim().length),
      fStr('error', outcome.error, 300)
    ]);
    record(counters, outcome.ok, false);
  }

  if (flags.cancel) {
    const longPrompt: string =
      'Write a detailed multi-paragraph story about a small robot exploring a large library. /no_think';
    const limit: number = Math.max(params.maxTokens, CANCEL_MAX_TOKENS);
    const outcome: InferOutcome = await inferOnce(entry, makeRequest(entry, longPrompt, limit),
      { tag: 'cancel', cancelOnFirstToken: true });
    const pass: boolean = outcome.cancelIssued && outcome.cancelAccepted && outcome.canceled;
    logEvent('cancel', [
      fStr('id', entry.id),
      fBool('pass', pass),
      fBool('issued', outcome.cancelIssued),
      fBool('accepted', outcome.cancelAccepted),
      fBool('canceled', outcome.canceled),
      fStr('finishReason', outcome.finishReason),
      fNum('tokens', outcome.tokens),
      fStr('error', outcome.error, 300)
    ]);
    record(counters, pass, false);
  }

  if (flags.retry) {
    const limit: number = Math.min(params.maxTokens, 32);
    const outcome: InferOutcome = await inferOnce(entry, makeRequest(entry, params.prompt, limit),
      { tag: 'retry', cancelOnFirstToken: false });
    logEvent('retry', [
      fStr('id', entry.id),
      fBool('pass', outcome.ok),
      fStr('finishReason', outcome.finishReason),
      fNum('tokens', outcome.tokens),
      fStr('error', outcome.error, 300)
    ]);
    record(counters, outcome.ok, false);
  }

  if (flags.reload) {
    let unloadOk: boolean = false;
    let unloadThrown: string = '';
    try {
      unloadOk = await engineService.unloadModel(entry.id);
    } catch (err) {
      unloadThrown = errorText(err as Object);
    }
    const unloadedState: boolean = !engineService.isLoaded(entry.id);
    logEvent('unload', [
      fStr('id', entry.id),
      fBool('ok', unloadOk && unloadedState),
      fBool('unloaded', unloadedState),
      fStr('error', unloadOk ? '' : (unloadThrown.length > 0 ? unloadThrown : engineService.lastErrorMessage()), 300)
    ]);
    if (!unloadOk || !unloadedState) {
      logEvent('reload', [fStr('id', entry.id), fBool('pass', false), fStr('reason', 'unload failed')]);
      record(counters, false, false);
    } else {
      let reloadOk: boolean = false;
      let reloadThrown: string = '';
      try {
        reloadOk = await engineService.loadModel(entry, offloadOverride);
      } catch (err) {
        reloadThrown = errorText(err as Object);
      }
      const loadedState: boolean = engineService.isLoaded(entry.id);
      let afterTextOk: boolean = false;
      let afterTextErr: string = '';
      if (reloadOk && loadedState) {
        const outcome: InferOutcome = await inferOnce(entry,
          makeRequest(entry, RELOAD_PROMPT, 8), { tag: 'reload_text', cancelOnFirstToken: false });
        afterTextOk = outcome.ok;
        afterTextErr = outcome.error;
      }
      const pass: boolean = reloadOk && loadedState && afterTextOk;
      const errText: string = reloadThrown.length > 0 ? reloadThrown : afterTextErr;
      logEvent('reload', [
        fStr('id', entry.id),
        fBool('pass', pass),
        fBool('loaded', reloadOk),
        fBool('stateLoaded', loadedState),
        fBool('textOk', afterTextOk),
        fStr('error', errText, 300)
      ]);
      record(counters, pass, false);
    }
  }

  if (flags.image) {
    await runImageCase(entry, params, counters);
  }

  if (!params.keepLoaded && engineService.isLoaded(entry.id)) {
    let unloadOk: boolean = false;
    let unloadThrown: string = '';
    try {
      unloadOk = await engineService.unloadModel(entry.id);
    } catch (err) {
      unloadThrown = errorText(err as Object);
    }
    const unloadedState: boolean = !engineService.isLoaded(entry.id);
    logEvent('cleanup', [
      fStr('id', entry.id),
      fBool('ok', unloadOk && unloadedState),
      fStr('error', unloadThrown, 200)
    ]);
    record(counters, unloadOk && unloadedState, false);
  }
  logEvent('model_done', [fStr('id', entry.id)]);
}

// ── 直接异平台负例 ──────────────────────────────────────────────────────────

async function runNegative(params: DockTestParams, counters: TestCounters): Promise<void> {
  const root: string = modelStore.modelRoot();
  const entries: ModelEntry[] = modelStore.list();
  const registered: string[] = [];
  for (const entry of entries) {
    registered.push(entry.dir);
    if (entry.packageRoot !== undefined) {
      registered.push(entry.packageRoot);
    }
  }
  const candidates: string[] = [];
  if (params.negativeDir.length > 0) {
    candidates.push(params.negativeDir.startsWith('/') ? params.negativeDir : joinPath(root, params.negativeDir));
  } else {
    for (const dir of listRawDirs(root)) {
      if (registered.indexOf(dir) >= 0) {
        continue;
      }
      if (looksLikeModelDir(dir)) {
        candidates.push(dir);
      }
    }
  }
  logEvent('negative_candidates', [
    fStr('root', root),
    fNum('count', candidates.length),
    fStr('dirs', candidates.join(','), 500)
  ]);
  if (candidates.length === 0) {
    const reason: string = params.negativeDir.length > 0
      ? '指定的异平台目录未参与扫描或不可读' : '扫描范围内未发现未注册的模型目录（请先放入异平台包或传 negativeDir）';
    logEvent('negative', [fBool('pass', false), fBool('skipped', params.negativeDir.length === 0), fStr('reason', reason)]);
    record(counters, false, params.negativeDir.length === 0);
    return;
  }
  let allOk: boolean = true;
  for (let i = 0; i < candidates.length; i++) {
    const dir: string = candidates[i];
    let exists: boolean = false;
    try {
      exists = fs.accessSync(dir);
    } catch (err) {
      exists = false;
    }
    if (!exists) {
      logEvent('negative', [
        fStr('dir', dir),
        fBool('pass', false),
        fStr('reason', '目录不存在')
      ]);
      allOk = false;
      continue;
    }
    const name: string = baseName(dir);
    let entry: ModelEntry | null = null;
    let buildErr: string = '';
    try {
      entry = modelStore.buildEntry({
        id: 'docktest-negative-' + i,
        name: name,
        enName: name,
        source: ModelSource.LOCAL,
        license: '',
        organization: 'docktest',
        description: 'direct cross-platform negative',
        dir: dir,
        version: 'local'
      });
    } catch (err) {
      entry = null;
      buildErr = errorText(err as Object);
    }
    if (entry === null) {
      logEvent('negative_build', [
        fStr('dir', dir),
        fBool('built', false),
        fStr('error', buildErr, 300),
        fBool('blocked', true)
      ]);
      allOk = false;
      continue;
    }
    const built: ModelEntry = entry;
    const buildBlocked: boolean = built.state === ModelState.ERROR || built.prefillOmc.length === 0 ||
      built.lastError.length > 0;
    logEvent('negative_build', [
      fStr('dir', dir),
      fBool('built', true),
      fStr('id', built.id),
      fStr('name', built.name),
      fStr('prefillOmc', built.prefillOmc),
      fStr('decodeOmc', built.decodeOmc),
      fStr('metaJson', built.metaJson),
      fStr('state', built.state),
      fStr('lastError', built.lastError, 300),
      fStr('compat', built.compat),
      fBool('blocked', buildBlocked)
    ]);
    const foundById: boolean = modelStore.find(built.id) !== undefined;
    const foundByLocalId: boolean = modelStore.find('local-' + built.name) !== undefined;
    const foundByName: boolean = modelStore.findByName(built.name) !== undefined;
    let loadOk: boolean = false;
    let loadThrown: string = '';
    try {
      loadOk = await engineService.loadModel(built);
    } catch (err) {
      loadThrown = errorText(err as Object);
    }
    const loadedAfter: boolean = engineService.isLoaded(built.id);
    if (loadOk || loadedAfter) {
      try {
        await engineService.unloadModel(built.id);
      } catch (err) {
        // 清理失败仅记录
      }
    }
    const errorBlob: string = `${built.lastError} ${engineService.lastErrorMessage()} ${loadThrown}`.toLowerCase();
    const platformRejected: boolean = errorBlob.indexOf('平台') >= 0 || errorBlob.indexOf('platform') >= 0 ||
      errorBlob.indexOf('不匹配') >= 0 || errorBlob.indexOf('证据') >= 0 || errorBlob.indexOf('soc') >= 0 ||
      errorBlob.indexOf('checkplatform') >= 0;
    const loadBlocked: boolean = !loadOk && !loadedAfter;
    const pass: boolean = loadBlocked && platformRejected && buildBlocked && !foundById && !foundByLocalId &&
      !foundByName;
    logEvent('negative_load', [
      fStr('dir', dir),
      fBool('pass', pass),
      fBool('buildBlocked', buildBlocked),
      fBool('foundById', foundById),
      fBool('foundByLocalId', foundByLocalId),
      fBool('foundByName', foundByName),
      fBool('loadOk', loadOk),
      fBool('loadedAfter', loadedAfter),
      fBool('loadBlocked', loadBlocked),
      fBool('platformRejected', platformRejected),
      fStr('entryLastError', built.lastError, 300),
      fStr('engineLastError', `${engineService.lastErrorMessage()} ${loadThrown}`.trim(), 300)
    ]);
    if (!pass) {
      allOk = false;
    }
  }
  logEvent('negative', [fBool('pass', allOk), fNum('attempted', candidates.length)]);
  record(counters, allOk, false);
}

// ── 安装套件（GitCode 目录增量通道）─────────────────────────────────────────

const INSTALL_EN_NAME: string = 'Qwen4-35B-A3B';
const INSTALL_MODEL_ID: string = '6b28f4604c68e63de5493efd';

async function runInstallSuite(params: DockTestParams, counters: TestCounters): Promise<void> {
  const variants: GitCodeDirVariant[] = gitCodeDirVariantsForModel(INSTALL_EN_NAME);
  let chosen: GitCodeDirVariant | undefined = undefined;
  const filter: string = params.modelFilter.trim().toLowerCase();
  if (filter.length > 0) {
    for (const variant of variants) {
      if (variant.dirVersion.toLowerCase() === filter) {
        chosen = variant;
        break;
      }
    }
  }
  if (chosen === undefined) {
    for (const variant of variants) {
      if (filter.length === 0 || variant.dirVersion.toLowerCase().indexOf(filter) >= 0) {
        chosen = variant;
        break;
      }
    }
  }
  if (chosen === undefined) {
    logEvent('install', [fBool('pass', false), fStr('error', '未找到匹配的 GitCode 目录版本')]);
    record(counters, false, false);
    return;
  }
  const rowId: string = gitCodeVersionedId(INSTALL_MODEL_ID, chosen.dirVersion);
  const item: MarketModelItem = {
    id: rowId,
    name: INSTALL_EN_NAME,
    enName: INSTALL_EN_NAME,
    description: '',
    license: '',
    downloads: 0,
    favors: 0,
    views: 0,
    updateTime: '',
    organization: '',
    categories: [],
    repository: 'https://gitcode.com/openharmony-models/' + INSTALL_EN_NAME,
    files: [],
    filesLoading: false,
    filesLoaded: false
  };
  logEvent('install_begin', [
    fStr('version', chosen.dirVersion),
    fStr('url', chosen.dirUrl),
    fStr('id', rowId)
  ]);
  let lastPct: number = -10;
  const listener = (task: DownloadTask): void => {
    if (task.id !== rowId) {
      return;
    }
    const pct: number = task.totalBytes > 0 ? Math.floor(task.downloadedBytes * 100 / task.totalBytes) : 0;
    if (pct >= lastPct + 5 || task.state !== 'running') {
      lastPct = pct;
      logEvent('install_progress', [
        fNum('percent', pct),
        fNum('downloaded', task.downloadedBytes),
        fNum('total', task.totalBytes),
        fStr('state', task.state),
        fStr('file', task.fileName, 200)
      ]);
    }
  };
  downloadManager.subscribe(listener);
  try {
    const entry: ModelEntry = await downloadManager.installFromDir(item, chosen.dirUrl, chosen.dirVersion, null, null);
    logEvent('install', [
      fBool('pass', true),
      fStr('id', entry.id),
      fStr('name', entry.name),
      fStr('dir', entry.dir),
      fStr('prefill', entry.prefillOmc),
      fStr('decode', entry.decodeOmc),
      fStr('meta', entry.metaJson),
      fNum('size', entry.size)
    ]);
    record(counters, true, false);
  } catch (err) {
    logEvent('install', [fBool('pass', false), fStr('error', errorText(err as Object), 500)]);
    record(counters, false, false);
  } finally {
    downloadManager.unsubscribe(listener);
  }
}

// ── 入口 ────────────────────────────────────────────────────────────────────

/** EntryAbility 使用的门面（与项目其他 service 单例风格一致） */
export class DockTest {
  static requested(want: Want): boolean {
    return dockTestRequested(want);
  }

  static run(context: common.Context, want: Want): Promise<void> {
    return runDockTest(context, want);
  }
}

export async function runDockTest(context: common.Context, want: Want): Promise<void> {
  if (running) {
    logEvent('busy', [fStr('reason', '已有无头测试进行中')]);
    return;
  }
  running = true;
  const counters: TestCounters = { passed: 0, failed: 0, skipped: 0 };
  const params: DockTestParams = parseParams(want);
  const invalidSuites: string[] = [];
  const flags: TestFlags = parseFlags(params.suites, invalidSuites);
  try {
    logEvent('begin', [
      fStr('suite', params.suites),
      fStr('model', params.modelFilter),
      fNum('maxTokens', params.maxTokens),
      fBool('keepLoaded', params.keepLoaded),
      fBool('image', params.imagePaths.length > 0),
      fStr('negativeDir', params.negativeDir)
    ]);
    if (invalidSuites.length > 0) {
      logEvent('suite_invalid', [fStr('items', invalidSuites.join(','))]);
      record(counters, false, false);
    }
    try {
      await modelStore.init(context);
    } catch (err) {
      logEvent('init', [fBool('ok', false), fStr('error', errorText(err as Object), 400)]);
      record(counters, false, false);
      logEvent('done', [
        fBool('ok', false),
        fNum('passed', counters.passed),
        fNum('failed', counters.failed),
        fNum('skipped', counters.skipped)
      ]);
      return;
    }
    if (flags.install) {
      await runInstallSuite(params, counters);
      try {
        await modelStore.init(context);
      } catch (err) {
        logEvent('init', [fBool('ok', false), fStr('error', errorText(err as Object), 400)]);
      }
    }
    const allEntries: ModelEntry[] = modelStore.list().slice();
    logScan(allEntries);
    if (flags.scan) {
      logEvent('scan_result', [fBool('pass', true), fNum('modelCount', allEntries.length)]);
      record(counters, true, false);
    }
    if (params.imagePaths.length === 0) {
      const found: string = findDefaultImage(context.filesDir);
      if (found.length > 0) {
        params.imagePaths.push(found);
      }
    } else {
      params.imagePaths = params.imagePaths.map((raw: string): string => {
        const path = raw.trim();
        return path.length === 0 || path.startsWith('/') ? path : joinPath(context.filesDir, path);
      });
    }
    const selected: ModelEntry[] = selectEntries(params.modelFilter);
    const needModels: boolean = flags.usage || flags.text || flags.cancel || flags.retry || flags.reload || flags.image;
    logEvent('selected', [fNum('count', selected.length), fStr('filter', params.modelFilter)]);
    if (needModels && selected.length === 0) {
      logEvent('select', [fBool('pass', false), fStr('reason', '没有匹配的已识别模型')]);
      record(counters, false, false);
    }
    if (needModels) {
      for (const entry of selected) {
        await runOneModel(entry, flags, params, counters);
      }
    }
    if (flags.negative) {
      await runNegative(params, counters);
    }
    const ok: boolean = counters.failed === 0;
    logEvent('done', [
      fBool('ok', ok),
      fNum('passed', counters.passed),
      fNum('failed', counters.failed),
      fNum('skipped', counters.skipped)
    ]);
  } catch (err) {
    counters.failed++;
    logEvent('fatal', [fStr('error', errorText(err as Object), 500)]);
    logEvent('done', [
      fBool('ok', false),
      fNum('passed', counters.passed),
      fNum('failed', counters.failed),
      fNum('skipped', counters.skipped)
    ]);
  } finally {
    running = false;
  }
}
