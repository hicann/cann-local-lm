import { matchesPlatform } from './Platform';
/*
 * infiniLLM推理器 — 推理服务门面（cann-local-lm 单后端，多模型）
 *
 * 职责：
 *   - 封装 native 模块 libcannlmcore.so（JSON 契约，按 modelId 区分多个模型），不向 UI 暴露 C ABI；
 *   - 支持同时加载多个模型：每个模型独立的 Executor / 推理队列 / 过渡态记录；
 *   - 装载/卸载在 native 专用引擎线程异步执行（native 侧仍串行执行 load/unload 操作），
 *     JS 线程只等 Promise，UI 轮询过渡阶段；
 *   - 按模型串行推理队列：同一模型同一时刻仅一个 active 请求，不同模型可并发；
 *     HTTP 与对话共用队列，按 request.modelId 路由；
 *   - 取消：生成中调用 native cancel；取消最终以 error 事件（status=5）返回；
 *   - 过渡期（全局同一时刻仅一个 load/unload）拒绝第二次装载/卸载；
 *     推理进行中只拒绝卸载/更新当前有请求的模型，不影响其他模型。
 */

import { fileIo as fs } from '@kit.CoreFileKit';
import { http } from '@kit.NetworkKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { util } from '@kit.ArkTS';
import cannlmcore from 'libcannlmcore.so';
import {
  EngineLoadConfig,
  EngineStreamEvent,
  InferenceHandlers,
  InferenceUsage,
  PromptTokenDetails,
  InferenceMessage,
  InferenceRequest,
  InferenceResult,
  ModelEntry,
  ModelState,
  NativeResult
} from '../model/Types';
import {
  buildDataImageUri,
  detectImageMime,
  IMAGE_PLACEHOLDER,
  isDataImageUri,
  parseDataImageUri,
  ParsedDataUri
} from '../model/Multimodal';
import { resolveOffloadSlots } from '../model/ModelPolicy';
import { LogService } from './LogService';
import { settingsStore } from './SettingsStore';

const TAG: string = 'EngineService';

/** 引擎过渡态：装载/卸载进行中（全局同一时刻仅一个，避免 native 操作竞态） */
export enum EngineTransition {
  IDLE = 'idle',
  LOADING = 'loading',
  UNLOADING = 'unloading'
}

export interface EngineTransitionInfo {
  active: boolean;
  kind: EngineTransition;
  /** 正在装载/卸载的模型 id */
  modelId: string;
  modelName: string;
  phase: string;
  elapsedMs: number;
  text: string;
}

/** native 的 phase 字段 → 中文 */
function phaseLabel(phase: string): string {
  switch (phase) {
    case 'scan':
      return '校验模型产物';
    case 'map':
      return '映射图文件';
    case 'executor':
      return '创建执行器（NPU 构图）';
    case 'context':
      return '初始化会话';
    case 'release':
      return '释放执行器';
    case 'idle':
      return '准备中';
    default:
      return '处理中';
  }
}

function secondsText(ms: number): string {
  return `${(ms / 1000).toFixed(1)}s`;
}

interface EngineStatusPhase {
  phase?: string;
  elapsedMs?: number;
}

interface PendingTask {
  request: InferenceRequest;
  handlers: InferenceHandlers;
  resolve: (result: InferenceResult) => void;
  reject: (message: string) => void;
  imagePaths: string[];
  stopTokenIds: number[];
}

interface ActiveRequest {
  requestId: number;
  handlers: InferenceHandlers;
  resolve: (result: InferenceResult) => void;
  reject: (message: string) => void;
  text: string;
  httpReq?: http.HttpRequest;
  canceled?: boolean;
  cancel?: () => void;
  tempFiles?: string[];
}

/** 一个已加载模型的运行态（按 modelId 隔离队列与 active 请求） */
interface ModelRuntime {
  entry: ModelEntry;
  loadMs: number;
  queue: PendingTask[];
  active: ActiveRequest | null;
  pumping: boolean;
  family: string;
  stopTokenIds: number[];
  hasVision: boolean;
  visionTokens?: number;
  visionGrid?: number[];
  savedDiskHasVision?: boolean;
  platformVerified: boolean;
  cliProxy?: boolean;
}

const CLI_SERVER_BASE: string = 'http://127.0.0.1:11437';
const CLI_HEALTH_TIMEOUT_MS: number = 800;
const CLI_STREAM_READ_TIMEOUT_MS: number = 600000;
const PROBE_NN_MAX_OMC_BYTES: number = 64 * 1024 * 1024;
/** CLI base64 编码单图原始字节上限（10 MiB 编码后约 13.3 MiB，低于 cann_lm_server 16 MiB 上限） */
const MAX_CLI_IMAGE_BYTES: number = 10 * 1024 * 1024;

export interface CliHealthBody {
  status?: string;
  model?: string;
  model_dir?: string;
  modelDir?: string;
  model_id?: string;
  modelId?: string;
  vision?: boolean;
  vision_ephemeral?: boolean;
  vision_tokens?: number;
  vision_grid?: number[];
}

export interface CliImageUrlPayload {
  url: string;
}

export interface CliContentPart {
  type: string;
  text?: string;
  image_url?: CliImageUrlPayload;
}

interface VisionWarmupBody {
  images: CliContentPart[];
}

export interface CliChatMessage {
  role: string;
  content: string | CliContentPart[];
  reasoning_content?: string;
}

interface CliStreamOptions {
  include_usage: boolean;
}

export interface CliCompletionRequest {
  stream_options: CliStreamOptions;
  model: string;
  prompt?: string;
  messages?: CliChatMessage[];
  stream: boolean;
  max_tokens: number;
  temperature: number;
  top_p: number;
  top_k: number;
  repetition_penalty: number;
  stop?: string[];
  stop_token_ids?: number[];
  seed?: number;
  preserve_thinking?: boolean;
}

interface CliSseDelta {
  content?: string;
  reasoning_content?: string;
}

interface CliSseChoice {
  index?: number;
  delta?: CliSseDelta;
  finish_reason?: string | null;
}

function makeUsage(completion: number, prompt?: number, cached?: number): InferenceUsage {
  const usage: InferenceUsage = { completion_tokens: completion };
  if (prompt !== undefined && Number.isSafeInteger(prompt) && prompt >= 0 &&
    Number.isSafeInteger(prompt + completion)) {
    usage.prompt_tokens = prompt;
    usage.total_tokens = prompt + completion;
    if (cached !== undefined && Number.isSafeInteger(cached) && cached >= 0 && cached <= prompt) {
      const details: PromptTokenDetails = { cached_tokens: cached };
      usage.prompt_tokens_details = details;
    }
  }
  return usage;
}

interface CliErrorDetail {
  message?: string;
}

interface CliSseChunk {
  choices?: CliSseChoice[];
  usage?: InferenceUsage | null;
  error?: CliErrorDetail;
}

interface CliErrorBody {
  error?: CliErrorDetail;
}

function normalizeDirPath(path: string): string {
  let out: string = path.trim().replace(/\\/g, '/');
  while (out.indexOf('//') >= 0) {
    out = out.split('//').join('/');
  }
  while (out.length > 1 && out.endsWith('/')) {
    out = out.substring(0, out.length - 1);
  }
  return out;
}

function canonicalizeModelTokens(raw: string): string[] {
  const parts: string[] = raw.toLowerCase().split(/[^a-z0-9]+/);
  const filtered: string[] = [];
  for (const p of parts) {
    if (p.length > 0) {
      filtered.push(p);
    }
  }
  const out: string[] = [];
  let i: number = 0;
  while (i < filtered.length) {
    const cur: string = filtered[i];
    if (i + 1 < filtered.length && /^[a-z]+$/.test(cur) && /^[0-9]$/.test(filtered[i + 1])) {
      out.push(cur + filtered[i + 1]);
      i += 2;
    } else {
      out.push(cur);
      i += 1;
    }
  }
  return out;
}

function findSizeToken(tokens: string[]): string {
  for (let i = 1; i < tokens.length; i++) {
    if (/^e?\d+b$/.test(tokens[i])) {
      return tokens[i];
    }
  }
  return '';
}

function modelIdentifierMatches(serverModel: string, candidate: string): boolean {
  const s: string = serverModel.trim().toLowerCase();
  const c: string = candidate.trim().toLowerCase();
  if (s.length === 0 || c.length === 0) {
    return false;
  }
  if (s === c) {
    return true;
  }
  const sTokens: string[] = canonicalizeModelTokens(s);
  const cTokens: string[] = canonicalizeModelTokens(c);
  if (sTokens.length === 0 || cTokens.length === 0) {
    return false;
  }
  if (sTokens[0] !== cTokens[0]) {
    return false;
  }
  const sSize: string = findSizeToken(sTokens);
  const cSize: string = findSizeToken(cTokens);
  if (sSize.length > 0 && cSize.length > 0) {
    return sSize === cSize;
  }
  if (!/\d/.test(sTokens[0])) {
    return false;
  }
  const shorter: string[] = cTokens.length <= sTokens.length ? cTokens : sTokens;
  const longer: string[] = cTokens.length <= sTokens.length ? sTokens : cTokens;
  for (let i = 1; i < shorter.length; i++) {
    if (longer.indexOf(shorter[i]) < 0) {
      return false;
    }
  }
  return true;
}

/** 校验 CLI 服务 /health 响应是否真正匹配目标 ModelEntry（防止误劫持其他模型） */
export function cliServerMatchesEntry(health: CliHealthBody | null, entry: ModelEntry): boolean {
  if (health === null || health.status !== 'ok') {
    return false;
  }
  const serverDir: string = health.model_dir !== undefined && health.model_dir.length > 0
    ? health.model_dir
    : (health.modelDir !== undefined ? health.modelDir : '');
  const serverModel: string = health.model !== undefined && health.model.length > 0
    ? health.model
    : (health.model_id !== undefined && health.model_id.length > 0
      ? health.model_id
      : (health.modelId !== undefined ? health.modelId : ''));
  if (serverDir.length === 0 && serverModel.length === 0) {
    return false;
  }
  if (serverDir.length > 0) {
    const normServerDir: string = normalizeDirPath(serverDir);
    const normEntryDir: string = normalizeDirPath(entry.dir);
    const normPkgDir: string = entry.packageRoot !== undefined && entry.packageRoot.length > 0
      ? normalizeDirPath(entry.packageRoot) : '';
    if (normServerDir.length > 0 &&
      (normServerDir === normEntryDir || (normPkgDir.length > 0 && normServerDir === normPkgDir))) {
      return true;
    }
  }
  if (serverModel.length > 0) {
    if (modelIdentifierMatches(serverModel, entry.name) ||
      modelIdentifierMatches(serverModel, entry.enName) ||
      modelIdentifierMatches(serverModel, entry.id)) {
      return true;
    }
  }
  return false;
}

/** CLI 服务 /health 是否声明支持视觉多模态 */
export function cliHealthHasVision(health: CliHealthBody | null): boolean {
  return health !== null && health.status === 'ok' && health.vision === true;
}

function encodeUtf8(text: string): Uint8Array {
  return new util.TextEncoder().encodeInto(text);
}

function extractCliErrorMessage(raw: string, code: number): string {
  const parsed = safeParse<CliErrorBody>(raw.trim());
  if (parsed !== null && parsed.error !== undefined && parsed.error.message !== undefined &&
    parsed.error.message.length > 0) {
    return parsed.error.message;
  }
  return `CLI 代理返回 HTTP ${code}`;
}

function safeParse<T>(text: string): T | null {
  try {
    return JSON.parse(text) as T;
  } catch (err) {
    return null;
  }
}

/** 单模型独占加载阈值（16 GiB）：超大模型（如 Qwen4 256K）防止与其它模型同驻触发 32 GB UMA OOM */
const LARGE_MODEL_EXCLUSIVE_BYTES: number = 16 * 1024 * 1024 * 1024;

/** 共享权值产物判定：优先探测 weight_0.weight，其次匹配 qwen4 / gemma4 系列名称 */
function enableShareWeight(entry: ModelEntry): boolean {
  if ((entry.prefillWeight.length > 0 && pathExists(joinPath(entry.prefillWeight, 'weight_0.weight'))) ||
    (entry.decodeWeight.length > 0 && pathExists(joinPath(entry.decodeWeight, 'weight_0.weight')))) {
    return true;
  }
  const name: string = entry.name.toLowerCase();
  return name.indexOf('qwen4') >= 0 || name.indexOf('qwen-4') >= 0 ||
    name.indexOf('gemma4') >= 0 || name.indexOf('gemma-4') >= 0;
}

function isLargeExclusiveModel(entry: ModelEntry): boolean {
  if (entry.size >= LARGE_MODEL_EXCLUSIVE_BYTES) {
    return true;
  }
  const name: string = entry.name.toLowerCase();
  return name.indexOf('qwen4-35b') >= 0 || name.indexOf('qwen4_35b') >= 0;
}

/** 图文请求占位符：native 端按图像几何展开为 <image_id>/<image>/<|image_pad|>/<slice> 或 Qwen4 vision 序列 */
const IMAGE_SENTINEL: string = IMAGE_PLACEHOLDER;

/** 请求可选携带图片路径与额外停止 token（不强制修改 Types.InferenceRequest 定义） */
export interface ImageInferenceRequest extends InferenceRequest {
  imagePaths?: string[];
  stopTokenIds?: number[];
}

interface MetaModelConfig {
  model_type?: string;
  image_token_id?: number;
}

interface MetaEmbeddingConfig {
  embedding_weights?: string;
}

interface MetaTokenizerConfig {
  eos_token_id?: number;
}

interface EngineMetaFile {
  model_config?: MetaModelConfig;
  embedding_config?: MetaEmbeddingConfig;
  tokenizer_config?: MetaTokenizerConfig;
}

interface ResolvedModelAssets {
  family: string;
  prefillOmc: string;
  decodeOmc: string;
  prefillWeight: string;
  decodeWeight: string;
  metaJson: string;
  tokenizerPath: string;
  tokenizerType: string;
  visionOmc: string;
  visionWeight: string;
  sharedWeight: boolean;
  stopTokenIds: number[];
  hasVision: boolean;
  defaultChunkSize: number;
  maxBatchSizeOverride: number;
}

interface EngineLoadPayload extends EngineLoadConfig {
  modelFamily?: string;
  visionOmc?: string;
  visionWeight?: string;
  defaultChunkSize?: number;
  maxBatchSizeOverride?: number;
}

interface EngineGeneratePayload {
  modelId: string;
  prompt: string;
  temperature: number;
  topK: number;
  topP: number;
  seed: number;
  repetitionPenalty: number;
  maxTokens: number;
  stopStrings: string[];
  stopTokenIds: number[];
  imagePaths?: string[];
}

function joinPath(dir: string, name: string): string {
  if (dir.length === 0) {
    return name;
  }
  return dir.endsWith('/') ? (dir + name) : (dir + '/' + name);
}

function baseNameOf(path: string): string {
  const index = path.lastIndexOf('/');
  return index >= 0 ? path.substring(index + 1) : path;
}

function pathExists(path: string): boolean {
  if (path.length === 0) {
    return false;
  }
  try {
    return fs.accessSync(path);
  } catch (err) {
    return false;
  }
}

function isDirectory(path: string): boolean {
  if (path.length === 0) {
    return false;
  }
  try {
    return fs.statSync(path).isDirectory();
  } catch (err) {
    return false;
  }
}

function readMetaFile(path: string): EngineMetaFile | null {
  if (!pathExists(path)) {
    return null;
  }
  try {
    return JSON.parse(fs.readTextSync(path)) as EngineMetaFile;
  } catch (err) {
    return null;
  }
}

function isQwen4Entry(entry: ModelEntry): boolean {
  const lowerName: string = `${entry.name} ${entry.enName}`.toLowerCase();
  return lowerName.indexOf('qwen4') >= 0 || lowerName.indexOf('qwen-4') >= 0 || lowerName.indexOf('qwen_4') >= 0;
}

function detectFamily(meta: EngineMetaFile | null, entry?: ModelEntry): string {
  if (meta !== null && meta.model_config !== undefined) {
    const modelType: string = meta.model_config.model_type !== undefined
      ? meta.model_config.model_type.toLowerCase() : '';
    if (modelType.indexOf('qwen4') >= 0 || modelType.indexOf('qwen3_5') >= 0 ||
      modelType.indexOf('qwen3.5') >= 0) {
      return 'qwen4';
    }
    if (modelType.indexOf('minicpmv') >= 0) {
      return 'v47';
    }
    if (modelType.indexOf('minicpm5') >= 0 || modelType === 'minicpm') {
      return 'minicpm5';
    }
    if (entry !== undefined && isQwen4Entry(entry) &&
      baseNameOf(entry.metaJson).toLowerCase() !== 'minicpm_v4_7.json') {
      return 'qwen4';
    }
    if (meta.model_config.image_token_id !== undefined) {
      return 'v47';
    }
  }
  if (entry !== undefined && isQwen4Entry(entry) &&
    baseNameOf(entry.metaJson).toLowerCase() !== 'minicpm_v4_7.json') {
    return 'qwen4';
  }
  return '';
}

function pickMetaJson(root: string, entry: ModelEntry): string {
  // Legacy 自描述入口优先，避免把旧包的扁平 meta 误当成 v7 六包配置
  const legacyMarkers: string[] = ['api_config.json', 'runner.json', 'model.json'];
  for (const marker of legacyMarkers) {
    if (pathExists(joinPath(root, marker))) {
      return pathExists(entry.metaJson) ? entry.metaJson : '';
    }
  }
  const candidates: string[] = [
    joinPath(root, 'meta.json'),
    joinPath(root, 'minicpm5_1b.json'),
    joinPath(root, 'minicpm5_2b.json'),
    joinPath(root, 'minicpm_v4_7.json')
  ];
  for (const candidate of candidates) {
    if (pathExists(candidate)) {
      return candidate;
    }
  }
  if (pathExists(entry.metaJson)) {
    return entry.metaJson;
  }
  return '';
}

function familyStopTokenIds(family: string): number[] {
  if (family === 'v47') {
    return [248044, 248046];
  }
  if (family === 'minicpm5') {
    return [1, 130073];
  }
  return [];
}

/** 解析模型产物路径：优先按 v7 六包实际布局探测，旧包回落到 ModelEntry 字段 */
function resolveModelAssets(entry: ModelEntry): ResolvedModelAssets {
  const root: string = entry.packageRoot !== undefined && entry.packageRoot.length > 0
    ? entry.packageRoot : entry.dir;
  const metaJson: string = pickMetaJson(root, entry);
  const meta: EngineMetaFile | null = metaJson.length > 0 ? readMetaFile(metaJson) : null;
  const family: string = detectFamily(meta, entry);
  const sixPack: boolean = family === 'minicpm5' || family === 'v47';
  let prefillOmc: string = entry.prefillOmc;
  let decodeOmc: string = entry.decodeOmc;
  let prefillWeight: string = entry.prefillWeight;
  let decodeWeight: string = entry.decodeWeight;
  // Large MTP weights can exceed the single DMA allocation limit of the private reader.
  // Opt in per package only, after provisioning and verifying a HiAI shared copy.
  const sharedConfig = root + '.shared-weights';
  if (!sixPack && decodeOmc.endsWith('/verify_s4.omc') && pathExists(sharedConfig)) {
    const configStat = fs.lstatSync(sharedConfig);
    if (!configStat.isFile() || configStat.size > 257) {
      throw new Error('Invalid shared weight configuration');
    }
    const folder = fs.readTextSync(sharedConfig, { length: 257 }).trim();
    if (!/^[a-zA-Z0-9_-]{1,255}$/.test(folder)) {
      throw new Error('Invalid shared weight directory');
    }
    const sharedDir = '/data/service/el1/public/for-all-app/aimodels/' + folder + '/weight';
    // HiAI owns the shared directory. The sandbox cannot stat its files directly.
    prefillWeight = sharedDir;
    decodeWeight = sharedDir;
  }
  let tokenizerPath: string = entry.tokenizerPath;
  let tokenizerType: string = entry.tokenizerType;
  if (sixPack) {
    const rootPrefill = joinPath(root, 'prefill.omc');
    const rootDecode = joinPath(root, 'decode.omc');
    if (pathExists(rootPrefill) && pathExists(rootDecode)) {
      prefillOmc = rootPrefill;
      decodeOmc = rootDecode;
    }
    const languageWeight = joinPath(root, 'language-weight');
    const flatWeight = joinPath(root, 'weight');
    if (isDirectory(languageWeight)) {
      prefillWeight = languageWeight;
      decodeWeight = languageWeight;
    } else if (isDirectory(flatWeight)) {
      prefillWeight = flatWeight;
      decodeWeight = flatWeight;
    }
    const rootTokenizer = joinPath(root, 'tokenizer.json');
    if (pathExists(rootTokenizer)) {
      tokenizerPath = rootTokenizer;
    }
    tokenizerType = family === 'v47' ? 'Qwen' : 'MiniCPM';
  }
  let visionOmc: string = '';
  let visionWeight: string = '';
  let hasVision: boolean = false;
  if (sixPack) {
    const candidateOmc = joinPath(root, 'vision.omc');
    if (pathExists(candidateOmc)) {
      visionOmc = candidateOmc;
      const candidateWeight = joinPath(root, 'vision-weight');
      if (isDirectory(candidateWeight)) {
        visionWeight = candidateWeight;
      }
    }
    hasVision = visionOmc.length > 0 && visionWeight.length > 0;
  } else {
    const subOmc = joinPath(root, 'vision/vision.omc');
    const rootOmc = joinPath(root, 'vision.omc');
    if (entry.visionOmc !== undefined && entry.visionOmc.length > 0 && pathExists(entry.visionOmc)) {
      visionOmc = entry.visionOmc;
      if (entry.visionWeight !== undefined && entry.visionWeight.length > 0 && isDirectory(entry.visionWeight)) {
        visionWeight = entry.visionWeight;
      } else {
        const subWeight = joinPath(root, 'vision/weight');
        const underscoreWeight = joinPath(root, 'vision_weight');
        const dashWeight = joinPath(root, 'vision-weight');
        if (isDirectory(subWeight)) {
          visionWeight = subWeight;
        } else if (isDirectory(underscoreWeight)) {
          visionWeight = underscoreWeight;
        } else if (isDirectory(dashWeight)) {
          visionWeight = dashWeight;
        }
      }
      hasVision = visionOmc.endsWith('/vision/vision.omc') || visionWeight.length > 0 || entry.hasVision === true;
    } else if (pathExists(subOmc)) {
      visionOmc = subOmc;
      const subWeight = joinPath(root, 'vision/weight');
      if (isDirectory(subWeight)) {
        visionWeight = subWeight;
      }
      hasVision = true;
    } else if (pathExists(rootOmc)) {
      const underscoreWeight = joinPath(root, 'vision_weight');
      const dashWeight = joinPath(root, 'vision-weight');
      if (isDirectory(underscoreWeight)) {
        visionOmc = rootOmc;
        visionWeight = underscoreWeight;
        hasVision = true;
      } else if (isDirectory(dashWeight)) {
        visionOmc = rootOmc;
        visionWeight = dashWeight;
        hasVision = true;
      }
    }
  }
  let sharedWeight: boolean = enableShareWeight(entry);
  if (metaJson.length > 0 && baseNameOf(metaJson).toLowerCase() === 'meta.json') {
    sharedWeight = true;
  }
  if (family === 'minicpm5' && meta !== null && meta.embedding_config === undefined) {
    sharedWeight = true;
  }
  const stopTokenIds: number[] = familyStopTokenIds(family);
  return {
    family: family,
    prefillOmc: prefillOmc,
    decodeOmc: decodeOmc,
    prefillWeight: prefillWeight,
    decodeWeight: decodeWeight,
    metaJson: metaJson,
    tokenizerPath: tokenizerPath,
    tokenizerType: tokenizerType,
    visionOmc: visionOmc,
    visionWeight: visionWeight,
    sharedWeight: sharedWeight,
    stopTokenIds: stopTokenIds,
    hasVision: hasVision,
    defaultChunkSize: family === 'minicpm5' ? 1024 : 0,
    maxBatchSizeOverride: family === 'minicpm5' ? 1 : 0
  };
}

function countOccurrences(text: string, needle: string): number {
  if (needle.length === 0) {
    return 0;
  }
  let count: number = 0;
  let cursor: number = 0;
  let found: number = text.indexOf(needle, cursor);
  while (found >= 0) {
    count++;
    cursor = found + needle.length;
    found = text.indexOf(needle, cursor);
  }
  return count;
}

/** 图文请求：在末条 user 消息内容开头插入 [[image]] 占位符（一图一个） */
function ensureImagePlaceholders(prompt: string, imageCount: number): string {
  if (imageCount <= 0) {
    return prompt;
  }
  let markers: string = '';
  for (let i = 0; i < imageCount; i++) {
    markers += IMAGE_SENTINEL;
  }
  const userAnchor: string = '<|im_start|>user\n';
  const anchorIndex: number = prompt.lastIndexOf(userAnchor);
  if (anchorIndex >= 0) {
    const position: number = anchorIndex + userAnchor.length;
    return prompt.substring(0, position) + markers + prompt.substring(position);
  }
  return markers + prompt;
}

/** 清理残留的图片占位符（发往 CLI OpenAI messages 时由 image_url 数组表达图片位置） */
function stripImagePlaceholders(text: string): string {
  return text.split(IMAGE_SENTINEL).join('').split('<image>').join('');
}

function readLocalFileBytes(rawPath: string): Uint8Array | null {
  const candidates: string[] = [];
  if (rawPath.startsWith('file:///')) {
    candidates.push(rawPath.substring(7));
    candidates.push(rawPath);
  } else {
    candidates.push(rawPath);
  }
  for (const candidate of candidates) {
    let fd: number = -1;
    try {
      const opened = fs.openSync(candidate, fs.OpenMode.READ_ONLY);
      fd = opened.fd;
      const chunks: Uint8Array[] = [];
      let total: number = 0;
      const bufSize: number = 64 * 1024;
      const buffer = new ArrayBuffer(bufSize);
      let offset: number = 0;
      while (true) {
        const readLen: number = fs.readSync(fd, buffer, { offset: offset });
        if (readLen <= 0) {
          break;
        }
        if (total + readLen > MAX_CLI_IMAGE_BYTES) {
          LogService.warn(TAG, `图片超过 CLI 代理上限（${MAX_CLI_IMAGE_BYTES} 字节），回退 file:// 路径`);
          return null;
        }
        const slice = new Uint8Array(readLen);
        slice.set(new Uint8Array(buffer, 0, readLen));
        chunks.push(slice);
        total += readLen;
        offset += readLen;
      }
      if (total === 0) {
        continue;
      }
      const out = new Uint8Array(total);
      let pos: number = 0;
      for (const chunk of chunks) {
        out.set(chunk, pos);
        pos += chunk.length;
      }
      return out;
    } catch (err) {
      // 不可读（如外部 CLI 路径 /data/local/tmp/... 或非沙箱路径），尝试下一候选或回退 file://
    } finally {
      if (fd >= 0) {
        try {
          fs.closeSync(fd);
        } catch (closeErr) {
          // ignore
        }
      }
    }
  }
  return null;
}

/**
 * 将本地路径 / file:// URI / data:image URI 解析为 cann_lm_server 可解码的 image_url：
 *   1. 已是 data:image/...;base64,... → 原样透传；
 *   2. 应用可读的本地文件（含沙箱 / picker 授权 URI）→ 读入字节并编码为 data:image/<mime>;base64,...，
 *      不受 SELinux / 沙箱权限隔离影响；
 *   3. 应用不可读的设备绝对路径（如 /data/local/tmp/...）→ 回退 file:///... 由外部 CLI 进程直接读取。
 */
export function resolveCliImageUrl(raw: string): string {
  const trimmed: string = raw.trim();
  if (trimmed.length === 0) {
    return trimmed;
  }
  if (isDataImageUri(trimmed)) {
    return trimmed;
  }
  const lower: string = trimmed.toLowerCase();
  if (lower.startsWith('http://') || lower.startsWith('https://')) {
    return trimmed;
  }
  const bytes: Uint8Array | null = readLocalFileBytes(trimmed);
  if (bytes !== null && bytes.length > 0) {
    return buildDataImageUri(bytes, trimmed);
  }
  if (lower.startsWith('file://')) {
    return trimmed;
  }
  if (trimmed.startsWith('/')) {
    return 'file://' + trimmed;
  }
  return trimmed;
}

function buildCliMultimodalParts(
  text: string,
  images: string[],
  resolveUrl: (raw: string) => string
): CliContentPart[] {
  const parts: CliContentPart[] = [];
  let splitMarker: string = '';
  if (countOccurrences(text, IMAGE_SENTINEL) === images.length) {
    splitMarker = IMAGE_SENTINEL;
  } else if (countOccurrences(text, '<image>') === images.length) {
    splitMarker = '<image>';
  }
  if (splitMarker.length > 0) {
    const segments: string[] = text.split(splitMarker);
    for (let i = 0; i < segments.length; i++) {
      if (segments[i].length > 0) {
        const textPart: CliContentPart = { type: 'text', text: segments[i] };
        parts.push(textPart);
      }
      if (i < images.length) {
        const urlObj: CliImageUrlPayload = { url: resolveUrl(images[i]) };
        const imgPart: CliContentPart = { type: 'image_url', image_url: urlObj };
        parts.push(imgPart);
      }
    }
    return parts;
  }
  for (const img of images) {
    const urlObj: CliImageUrlPayload = { url: resolveUrl(img) };
    const imgPart: CliContentPart = { type: 'image_url', image_url: urlObj };
    parts.push(imgPart);
  }
  const cleanedText: string = stripImagePlaceholders(text);
  if (cleanedText.length > 0) {
    const textPart: CliContentPart = { type: 'text', text: cleanedText };
    parts.push(textPart);
  }
  return parts;
}

function parseChatMlPrompt(prompt: string): InferenceMessage[] {
  const messages: InferenceMessage[] = [];
  const startTag: string = '<|im_start|>';
  const endTag: string = '<|im_end|>';
  let cursor: number = 0;
  while (true) {
    const startIdx: number = prompt.indexOf(startTag, cursor);
    if (startIdx < 0) {
      break;
    }
    const headerStart: number = startIdx + startTag.length;
    const nlIdx: number = prompt.indexOf('\n', headerStart);
    if (nlIdx < 0) {
      break;
    }
    const role: string = prompt.substring(headerStart, nlIdx).trim();
    const contentStart: number = nlIdx + 1;
    const endIdx: number = prompt.indexOf(endTag, contentStart);
    if (endIdx < 0) {
      break;
    }
    const body: string = prompt.substring(contentStart, endIdx);
    cursor = endIdx + endTag.length;

    if (role === 'system' && messages.length === 0) {
      const effortPrefix: string = 'Reasoning effort is set to ';
      if (body.startsWith(effortPrefix) && body.endsWith('.')) {
        const candidate: string = body.substring(effortPrefix.length, body.length - 1).trim();
        if (candidate === 'xhigh' || candidate === 'high' || candidate === 'low' || candidate === 'off') {
          continue;
        }
      }
    }
    if (role === 'assistant') {
      const trimmed: string = body.trimStart();
      if (trimmed.startsWith('<think>')) {
        const closeIdx: number = trimmed.indexOf('</think>', 7);
        if (closeIdx >= 0) {
          const reasoning: string = trimmed.substring(7, closeIdx).trim();
          const answer: string = trimmed.substring(closeIdx + 8).trim();
          const msg: InferenceMessage = { role: 'assistant', content: answer };
          if (reasoning.length > 0) {
            msg.reasoningContent = reasoning;
          }
          messages.push(msg);
          continue;
        }
      }
    }
    const plainMsg: InferenceMessage = { role: role, content: body };
    messages.push(plainMsg);
  }
  return messages;
}

/**
 * 构造发往 CLI 服务（cann_lm_server /v1/chat/completions）的请求体：
 *   - 纯文本请求：维持既有 compact `prompt` 字段；
 *   - 多模态请求（imagePaths 非空）：序列化为 OpenAI `messages` + `content` 数组（image_url + text）。
 */
export function buildCliRequestBody(
  modelName: string,
  family: string,
  request: InferenceRequest,
  imagePaths: string[],
  stopTokenIds: number[],
  resolveUrl: (raw: string) => string = resolveCliImageUrl
): CliCompletionRequest {
  const reqBodyObj: CliCompletionRequest = {
    model: modelName,
    stream: true,
    stream_options: { include_usage: true },
    max_tokens: request.defaults.maxTokens,
    temperature: request.defaults.temperature,
    top_p: request.defaults.topP,
    top_k: request.defaults.topK,
    repetition_penalty: request.defaults.repetitionPenalty
  };
  if (request.stopStrings.length > 0) {
    reqBodyObj.stop = request.stopStrings;
  }
  if (stopTokenIds.length > 0) {
    reqBodyObj.stop_token_ids = stopTokenIds;
  }
  if (request.seed !== undefined) {
    reqBodyObj.seed = request.seed;
  }

  if (imagePaths.length === 0) {
    reqBodyObj.prompt = normalizePromptForFamily(family, request.prompt);
    return reqBodyObj;
  }

  const cliMessages: CliChatMessage[] = [];

  if (request.messages !== undefined && request.messages.length > 0) {
    let anyPerMsgImages: boolean = false;
    let lastUserIdx: number = -1;
    for (let i = 0; i < request.messages.length; i++) {
      const m: InferenceMessage = request.messages[i];
      if (m.role === 'user') {
        lastUserIdx = i;
      }
      if (m.images !== undefined && m.images.length > 0) {
        anyPerMsgImages = true;
      }
    }
    for (let i = 0; i < request.messages.length; i++) {
      const m: InferenceMessage = request.messages[i];
      let msgImages: string[] = m.images !== undefined ? m.images : [];
      if (!anyPerMsgImages && i === lastUserIdx) {
        msgImages = imagePaths;
      }
      const cliMsg: CliChatMessage = {
        role: m.role,
        content: msgImages.length > 0
          ? buildCliMultimodalParts(m.content, msgImages, resolveUrl)
          : m.content
      };
      if (m.reasoningContent !== undefined && m.reasoningContent.length > 0) {
        cliMsg.reasoning_content = m.reasoningContent;
      }
      cliMessages.push(cliMsg);
    }
    if (!anyPerMsgImages && lastUserIdx < 0) {
      const fallbackUserMsg: CliChatMessage = {
        role: 'user',
        content: buildCliMultimodalParts('', imagePaths, resolveUrl)
      };
      cliMessages.push(fallbackUserMsg);
    }
  } else {
    const parsed = parseChatMlPrompt(request.prompt);
    if (parsed.length > 0) {
      let lastUserIdx: number = -1;
      let totalPlaceholders: number = 0;
      for (let i = 0; i < parsed.length; i++) {
        if (parsed[i].role === 'user') {
          lastUserIdx = i;
          totalPlaceholders += countOccurrences(parsed[i].content, IMAGE_SENTINEL) +
            countOccurrences(parsed[i].content, '<image>');
        }
      }
      let imgCursor: number = 0;
      for (let i = 0; i < parsed.length; i++) {
        const m: InferenceMessage = parsed[i];
        let msgImgs: string[] = [];
        if (m.role === 'user') {
          if (totalPlaceholders === imagePaths.length) {
            const count: number = countOccurrences(m.content, IMAGE_SENTINEL) +
              countOccurrences(m.content, '<image>');
            if (count > 0) {
              msgImgs = imagePaths.slice(imgCursor, imgCursor + count);
              imgCursor += count;
            }
          } else if (i === lastUserIdx) {
            msgImgs = imagePaths;
          }
        }
        const cliMsg: CliChatMessage = {
          role: m.role,
          content: msgImgs.length > 0
            ? buildCliMultimodalParts(m.content, msgImgs, resolveUrl)
            : m.content
        };
        if (m.reasoningContent !== undefined && m.reasoningContent.length > 0) {
          cliMsg.reasoning_content = m.reasoningContent;
        }
        cliMessages.push(cliMsg);
      }
      if (lastUserIdx < 0) {
        const fallbackUserMsg: CliChatMessage = {
          role: 'user',
          content: buildCliMultimodalParts('', imagePaths, resolveUrl)
        };
        cliMessages.push(fallbackUserMsg);
      }
    } else {
      const singleUserMsg: CliChatMessage = {
        role: 'user',
        content: buildCliMultimodalParts(request.prompt, imagePaths, resolveUrl)
      };
      cliMessages.push(singleUserMsg);
    }
  }

  reqBodyObj.messages = cliMessages;
  if (request.preserveThinking !== undefined) {
    reqBodyObj.preserve_thinking = request.preserveThinking;
  }
  return reqBodyObj;
}

/** 按 MiniCPM5 / V4.7 模板要求补齐 BOS 与非思考引导段 */
function normalizePromptForFamily(family: string, prompt: string): string {
  if (family !== 'minicpm5' && family !== 'v47') {
    return prompt;
  }
  let out: string = prompt;
  if (family === 'minicpm5' && out.startsWith('<|im_start|>') && !out.startsWith('<s>')) {
    out = '<s>' + out;
  }
  if (out.endsWith('<|im_start|>assistant\n')) {
    out += '<think>\n\n</think>\n\n';
  }
  return out;
}

function mergeStopTokens(primary: number[], extra: number[]): number[] {
  const out: number[] = [];
  for (const id of primary) {
    if (id >= 0 && out.indexOf(id) < 0) {
      out.push(id);
    }
  }
  for (const id of extra) {
    if (id >= 0 && out.indexOf(id) < 0) {
      out.push(id);
    }
  }
  return out;
}

export class EngineService {
  /** 已加载模型：modelId → 运行态；order 记录装载顺序（UI/API 默认排序由上层决定） */
  private models: Map<string, ModelRuntime> = new Map<string, ModelRuntime>();
  private order: string[] = [];
  private lastError: string = '';

  private transitionState: EngineTransition = EngineTransition.IDLE;
  private transitionStartedAt: number = 0;
  private transitionModelId: string = '';
  private transitionModel: string = '';
  private lastLoadMs: number = 0;
  private lastUnloadMs: number = 0;
  private cacheDir: string = '';
  private tempImgSeq: number = 0;

  setCacheDir(dir: string): void {
    this.cacheDir = dir;
  }

  ping(): boolean {
    try {
      const result = safeParse<NativeResult>(cannlmcore.ping());
      return result !== null && result.engineLoaded === true;
    } catch (err) {
      LogService.error(TAG, `ping 失败：${JSON.stringify(err)}`);
      return false;
    }
  }

  statusText(): string {
    try {
      return cannlmcore.status();
    } catch (err) {
      return '{"loaded":false,"activeRequests":0,"lastError":"native unavailable"}';
    }
  }

  /** 不传 modelId：是否有任一模型已加载；传 modelId：该模型是否已加载 */
  isLoaded(modelId: string = ''): boolean {
    if (modelId.length > 0) {
      return this.models.has(modelId);
    }
    return this.models.size > 0;
  }

  loadedModels(): ModelEntry[] {
    const out: ModelEntry[] = [];
    for (const id of this.order) {
      const runtime: ModelRuntime | undefined = this.models.get(id);
      if (runtime !== undefined) {
        out.push(runtime.entry);
      }
    }
    return out;
  }

  loadedModelIds(): string[] {
    const out: string[] = [];
    for (const id of this.order) {
      if (this.models.has(id)) {
        out.push(id);
      }
    }
    return out;
  }

  loadedCount(): number {
    return this.models.size;
  }

  /** 任一模型有进行中或排队中的推理请求（用于全局提示；按模型操作请用 isModelBusy） */
  isBusy(): boolean {
    for (const id of this.order) {
      const runtime: ModelRuntime | undefined = this.models.get(id);
      if (runtime !== undefined && (runtime.active !== null || runtime.queue.length > 0)) {
        return true;
      }
    }
    return false;
  }

  /** 指定模型是否有进行中或排队中的请求 */
  isModelBusy(modelId: string): boolean {
    const runtime: ModelRuntime | undefined = this.models.get(modelId);
    if (runtime === undefined) {
      return false;
    }
    return runtime.active !== null || runtime.queue.length > 0;
  }

  lastErrorMessage(): string {
    return this.lastError;
  }

  isTransitioning(): boolean {
    return this.transitionState !== EngineTransition.IDLE;
  }

  /** 指定模型是否正在装载/卸载 */
  isModelTransitioning(modelId: string): boolean {
    return this.transitionState !== EngineTransition.IDLE && this.transitionModelId === modelId;
  }

  lastLoadDurationMs(): number {
    return this.lastLoadMs;
  }

  /** 指定模型最近一次成功装载耗时（毫秒）；未加载返回 0 */
  loadDurationMs(modelId: string): number {
    const runtime: ModelRuntime | undefined = this.models.get(modelId);
    return runtime !== undefined ? runtime.loadMs : 0;
  }

  lastUnloadDurationMs(): number {
    return this.lastUnloadMs;
  }

  transitionInfo(): EngineTransitionInfo {
    const active: boolean = this.isTransitioning();
    const elapsedMs: number = active && this.transitionStartedAt > 0 ? Date.now() - this.transitionStartedAt : 0;
    const phase: string = active ? this.currentPhase() : '';
    const prefix: string = this.transitionState === EngineTransition.UNLOADING ? '正在停止' : '正在加载';
    return {
      active: active,
      kind: this.transitionState,
      modelId: active ? this.transitionModelId : '',
      modelName: active ? this.transitionModel : '',
      phase: phase,
      elapsedMs: elapsedMs,
      text: active ? `${prefix} · ${phase} · ${secondsText(elapsedMs)}` : ''
    };
  }

  private currentPhase(): string {
    try {
      const status = safeParse<EngineStatusPhase>(cannlmcore.status());
      if (status !== null && status.phase !== undefined) {
        return phaseLabel(status.phase);
      }
    } catch (err) {
      // status 仅用于展示，失败时退回通用文案
    }
    return '处理中';
  }

  // ── 装载 / 卸载（按模型）────────────────────────────────────────────────

  private hasCliProxyBound(excludeModelId: string = ''): boolean {
    let bound: boolean = false;
    this.models.forEach((rt: ModelRuntime, id: string) => {
      if (rt.cliProxy === true && id !== excludeModelId) {
        bound = true;
      }
    });
    return bound;
  }

  async loadModel(entry: ModelEntry, offloadSlotsOverride?: number): Promise<boolean> {
    if (this.models.has(entry.id)) {
      entry.state = ModelState.LOADED;
      entry.lastError = '';
      return true;
    }
    if (this.transitionState !== EngineTransition.IDLE) {
      this.lastError = '引擎正在装载/卸载中，请稍候';
      LogService.warn(TAG, this.lastError);
      return false;
    }
    if (!matchesPlatform(entry)) {
      this.lastError = '模型目标平台不匹配或无法验证';
      entry.lastError = this.lastError;
      return false;
    }
    if (this.models.size > 0) {
      const loadedList: ModelEntry[] = this.loadedModels();
      let conflictLoaded: boolean = isLargeExclusiveModel(entry);
      const loadedNames: string[] = [];
      for (const item of loadedList) {
        loadedNames.push(item.name);
        if (isLargeExclusiveModel(item)) {
          conflictLoaded = true;
        }
      }
      if (conflictLoaded) {
        const msg: string = `设备内存不足（统一内存受限）：「${entry.name}」与已加载模型「${loadedNames.join('、')}」不能同时驻留，请先停止其他模型后再加载`;
        entry.state = ModelState.ERROR;
        entry.lastError = msg;
        this.lastError = msg;
        LogService.warn(TAG, msg);
        return false;
      }
    }

    // 在首个 await 之前原子置位 LOADING，杜绝跨 await probeCliServer 的重入竞态
    const startedAt: number = Date.now();
    this.transitionState = EngineTransition.LOADING;
    this.transitionStartedAt = startedAt;
    this.transitionModelId = entry.id;
    this.transitionModel = entry.name;
    entry.state = ModelState.LOADING;
    entry.lastError = '';

    let assets: ResolvedModelAssets | null = null;
    let result: NativeResult | null = null;
    try {
      const resolved: ResolvedModelAssets = resolveModelAssets(entry);
      assets = resolved;
      if (!this.hasCliProxyBound(entry.id)) {
        const cliStartedAt: number = Date.now();
        const cliHealth: CliHealthBody | null = await this.probeCliServer();
        if (cliServerMatchesEntry(cliHealth, entry) && !this.hasCliProxyBound(entry.id)) {
          const cliElapsedMs: number = Date.now() - cliStartedAt;
          this.lastLoadMs = cliElapsedMs;
          const cliHasVision: boolean = cliHealthHasVision(cliHealth);
          const cliVisionTokens: number = cliHealth !== null && cliHealth.vision_tokens !== undefined
            ? cliHealth.vision_tokens : 0;
          const cliVisionGrid: number[] = cliHealth !== null && cliHealth.vision_grid !== undefined
            ? cliHealth.vision_grid.slice() : [];
          const prevDiskHasVision: boolean = entry.hasVision === true;
          const runtime: ModelRuntime = {
            entry: entry,
            loadMs: cliElapsedMs,
            queue: [],
            active: null,
            pumping: false,
            family: resolved.family,
            stopTokenIds: resolved.stopTokenIds,
            hasVision: cliHasVision,
            visionTokens: cliVisionTokens,
            visionGrid: cliVisionGrid,
            savedDiskHasVision: prevDiskHasVision,
            platformVerified: true,
            cliProxy: true
          };
          this.models.set(entry.id, runtime);
          if (this.order.indexOf(entry.id) < 0) {
            this.order.push(entry.id);
          }
          entry.hasVision = cliHasVision;
          entry.state = ModelState.LOADED;
          entry.lastError = '';
          LogService.info(TAG, `模型已通过 CLI 代理加载：${entry.name}（${CLI_SERVER_BASE}，${cliElapsedMs}ms，vision=${cliHasVision}）`);
          return true;
        }
      }

      const offloadSlots: number = resolveOffloadSlots(settingsStore.current().offloadMode, offloadSlotsOverride);
      const config: EngineLoadPayload = {
        modelId: entry.id,
        prefillOmc: resolved.prefillOmc,
        decodeOmc: resolved.decodeOmc,
        prefillWeight: resolved.prefillWeight,
        decodeWeight: resolved.decodeWeight,
        metaJson: resolved.metaJson,
        tokenizerType: resolved.tokenizerType,
        tokenizerPath: resolved.tokenizerPath,
        sharedWeight: resolved.sharedWeight,
        modelFamily: resolved.family,
        visionOmc: resolved.visionOmc,
        visionWeight: resolved.visionWeight,
        defaultChunkSize: resolved.defaultChunkSize,
        maxBatchSizeOverride: resolved.maxBatchSizeOverride,
        specVerifyOmc: entry.specVerifyOmc !== undefined ? entry.specVerifyOmc : '',
        specVerifyWeight: entry.specVerifyWeight !== undefined ? entry.specVerifyWeight : '',
        specDraftOmc: entry.specDraftOmc !== undefined ? entry.specDraftOmc : '',
        specDraftWeight: entry.specDraftWeight !== undefined ? entry.specDraftWeight : '',
        specContextOmc: entry.specContextOmc !== undefined ? entry.specContextOmc : '',
        specContextWeight: entry.specContextWeight !== undefined ? entry.specContextWeight : '',
        specContextPrefillOmc: entry.specContextPrefillOmc !== undefined ? entry.specContextPrefillOmc : '',
        specMarkovW1: entry.specMarkovW1 !== undefined ? entry.specMarkovW1 : '',
        specMarkovW2: entry.specMarkovW2 !== undefined ? entry.specMarkovW2 : '',
        specConfigJson: entry.specConfigJson !== undefined ? entry.specConfigJson : '',
        specVerifyLen: entry.specVerifyLen !== undefined ? entry.specVerifyLen : 0,
        offloadSlots: offloadSlots
      };

      LogService.info(TAG, `开始加载：${entry.name}（${entry.id}，offloadSlots=${offloadSlots}）`);
      try {
        const raw: string = await cannlmcore.loadModelAsync(JSON.stringify(config));
        result = safeParse<NativeResult>(raw);
      } catch (err) {
        result = null;
        LogService.error(TAG, `加载调用异常：${JSON.stringify(err)}`);
      }
    } finally {
      if (this.transitionModelId === entry.id) {
        this.transitionState = EngineTransition.IDLE;
        this.transitionStartedAt = 0;
        this.transitionModelId = '';
        this.transitionModel = '';
      }
    }

    const elapsedMs: number = Date.now() - startedAt;
    if (result === null || !result.ok || assets === null) {
      const message: string = result !== null && result.message !== undefined
        ? result.message : '加载失败（引擎未返回原因）';
      entry.state = ModelState.ERROR;
      entry.lastError = message;
      this.lastError = message;
      LogService.error(TAG, `模型加载失败（${secondsText(elapsedMs)}）：${message}`);
      const prefillOmcPath: string = assets !== null ? assets.prefillOmc : '';
      const lowerMsg: string = message.toLowerCase();
      const isOom: boolean = lowerMsg.indexOf('oom') >= 0 ||
        lowerMsg.indexOf('out of memory') >= 0 ||
        lowerMsg.indexOf('内存不足') >= 0 ||
        lowerMsg.indexOf('bad_alloc') >= 0;
      let omcTooLarge: boolean = false;
      try {
        if (prefillOmcPath.length > 0 && fs.statSync(prefillOmcPath).size > PROBE_NN_MAX_OMC_BYTES) {
          omcTooLarge = true;
        }
      } catch (statErr) {
        // ignore stat errors
      }
      if (!isOom && !omcTooLarge && prefillOmcPath.length > 0) {
        try {
          const probe: string = cannlmcore.probeNn(prefillOmcPath);
          LogService.error(TAG, `加载诊断：${probe}`);
        } catch (probeErr) {
          LogService.warn(TAG, '加载诊断执行失败');
        }
      } else {
        LogService.warn(TAG, `跳过同步加载诊断（isOom=${isOom}, omcTooLarge=${omcTooLarge}）`);
      }
      return false;
    }

    this.lastLoadMs = result.loadMs !== undefined ? result.loadMs : elapsedMs;
    const runtime: ModelRuntime = {
      entry: entry,
      loadMs: this.lastLoadMs,
      queue: [],
      active: null,
      pumping: false,
      family: assets.family,
      stopTokenIds: assets.stopTokenIds,
      hasVision: assets.hasVision,
      platformVerified: true
    };
    this.models.set(entry.id, runtime);
    if (this.order.indexOf(entry.id) < 0) {
      this.order.push(entry.id);
    }
    entry.state = ModelState.LOADED;
    entry.lastError = '';
    entry.hasVision = assets.hasVision;
    if (assets.visionOmc.length > 0) {
      entry.visionOmc = assets.visionOmc;
    }
    if (assets.visionWeight.length > 0) {
      entry.visionWeight = assets.visionWeight;
    }
    const detail: string = [
      `总 ${this.lastLoadMs}ms`,
      `预检 ${result.scanMs !== undefined ? result.scanMs : 0}ms`,
      `映射 ${result.mapMs !== undefined ? result.mapMs : 0}ms`,
      `构图 ${result.executorMs !== undefined ? result.executorMs : 0}ms`,
      `会话 ${result.contextMs !== undefined ? result.contextMs : 0}ms`
    ].join(' / ');
    LogService.info(TAG, `模型已加载：${entry.name}（${entry.id}，${detail}，` +
      `family=${assets.family} sharedWeight=${assets.sharedWeight} vision=${assets.hasVision}）`);
    return true;
  }

  private visionSelection: number = 0;

  // Image selection never awaits inference. Older servers can ignore this optional request.
  async prefetchVision(modelId: string, paths: string[]): Promise<void> {
    const generation: number = ++this.visionSelection;
    try {
      if (!this.supportsVision(modelId)) {
        return;
      }
      if (!this.isCliProxy(modelId)) {
        cannlmcore.prefetchVision(modelId, JSON.stringify(paths));
        return;
      }
      const images: CliContentPart[] = [];
      const encoder = new util.Base64Helper();
      let total: number = 0;
      for (const path of paths) {
        const file = await fs.open(path, fs.OpenMode.READ_ONLY);
        try {
          const size: number = (await fs.stat(file.fd)).size;
          if (size <= 0 || size + total > MAX_CLI_IMAGE_BYTES) {
            continue;
          }
          const buffer = new ArrayBuffer(size);
          if (await fs.read(file.fd, buffer) !== size) {
            continue;
          }
          const bytes = new Uint8Array(buffer);
          const encoded: string = await encoder.encodeToString(bytes);
          const payload: CliImageUrlPayload = { url: `data:${detectImageMime(bytes, path)};base64,${encoded}` };
          images.push({ type: 'image_url', image_url: payload });
          total += size;
        } finally {
          await fs.close(file);
        }
        if (generation !== this.visionSelection) {
          return;
        }
      }
      if (images.length === 0 || generation !== this.visionSelection || !this.isCliProxy(modelId)) {
        return;
      }
      const body: VisionWarmupBody = { images: images };
      const req = http.createHttp();
      try {
        const opts: http.HttpRequestOptions = {
          method: http.RequestMethod.POST,
          header: { 'Content-Type': 'application/json' },
          extraData: JSON.stringify(body), usingCache: false, connectTimeout: 1000, readTimeout: 3000
        };
        await req.request(`${CLI_SERVER_BASE}/v1/vision/prefetch`, opts);
      } finally {
        req.destroy();
      }
    } catch (err) {
      // The normal multimodal request still carries the image on every cache miss.
    }
  }

  /** 指定已加载模型是否具备视觉塔（含原生 V4.7 / Qwen4 与 CLI 代理 vision:true） */
  supportsVision(modelId: string): boolean {
    const runtime: ModelRuntime | undefined = this.models.get(modelId);
    return runtime !== undefined && runtime.hasVision;
  }

  /** 指定已加载模型是否通过外部 CLI 代理运行 */
  isCliProxy(modelId: string): boolean {
    const runtime: ModelRuntime | undefined = this.models.get(modelId);
    return runtime !== undefined && runtime.cliProxy === true;
  }

  /** CLI 视觉服务报告的每图 token 数（不可用时返回 0） */
  visionTokens(modelId: string): number {
    const runtime: ModelRuntime | undefined = this.models.get(modelId);
    return runtime !== undefined && runtime.visionTokens !== undefined ? runtime.visionTokens : 0;
  }

  /** CLI 视觉服务报告的静态网格尺寸 [grid_h, grid_w]（不可用时返回空数组） */
  visionGrid(modelId: string): number[] {
    const runtime: ModelRuntime | undefined = this.models.get(modelId);
    return runtime !== undefined && runtime.visionGrid !== undefined ? runtime.visionGrid.slice() : [];
  }

  async unloadModel(modelId: string): Promise<boolean> {
    if (this.transitionState !== EngineTransition.IDLE) {
      this.lastError = '引擎正在装载/卸载中，请稍候';
      LogService.warn(TAG, this.lastError);
      return false;
    }

    const runtime: ModelRuntime | undefined = this.models.get(modelId);
    if (runtime === undefined) {
      // 幂等：模型已不在运行（重复停止/状态已同步）
      return true;
    }
    if (runtime.active !== null || runtime.queue.length > 0) {
      this.lastError = '模型正在处理请求，无法停止模型';
      return false;
    }

    const previous: ModelEntry = runtime.entry;
    if (runtime.cliProxy === true) {
      this.lastUnloadMs = 0;
      this.models.delete(modelId);
      this.order = this.order.filter((id: string) => id !== modelId);
      previous.hasVision = runtime.savedDiskHasVision === true;
      previous.state = ModelState.NOT_LOADED;
      previous.lastError = '';
      LogService.info(TAG, `已断开 CLI 代理模型：${previous.name}（${previous.id}）`);
      return true;
    }
    previous.state = ModelState.UNLOADING;
    const startedAt: number = Date.now();
    this.transitionState = EngineTransition.UNLOADING;
    this.transitionStartedAt = startedAt;
    this.transitionModelId = previous.id;
    this.transitionModel = previous.name;

    let result: NativeResult | null = null;
    try {
      const raw: string = await cannlmcore.unloadModelAsync(modelId);
      result = safeParse<NativeResult>(raw);
    } catch (err) {
      result = null;
      LogService.error(TAG, `停止调用异常：${JSON.stringify(err)}`);
    } finally {
      this.transitionState = EngineTransition.IDLE;
      this.transitionStartedAt = 0;
      this.transitionModelId = '';
      this.transitionModel = '';
    }

    const elapsedMs: number = Date.now() - startedAt;
    if (result === null || !result.ok) {
      const message: string = result !== null && result.message !== undefined ? result.message : '停止失败';
      this.lastError = message;
      previous.state = ModelState.LOADED;
      LogService.error(TAG, `模型停止失败（${previous.name}，${secondsText(elapsedMs)}）：${message}`);
      return false;
    }

    this.lastUnloadMs = result.unloadMs !== undefined ? result.unloadMs : elapsedMs;
    this.models.delete(modelId);
    this.order = this.order.filter((id: string) => id !== modelId);
    previous.state = ModelState.NOT_LOADED;
    previous.lastError = '';
    LogService.info(TAG, `模型已停止：${previous.name}（${previous.id}，总 ${this.lastUnloadMs}ms）`);
    return true;
  }

  // ── 推理（按模型路由，模型间可并发、同模型串行）────────────────────────────

  infer(request: InferenceRequest, handlers: InferenceHandlers): Promise<InferenceResult> {
    const extra: ImageInferenceRequest = request as ImageInferenceRequest;
    const imagePaths: string[] = [];
    if (request.images !== undefined && request.images.length > 0) {
      for (const img of request.images) {
        imagePaths.push(img);
      }
    } else if (extra.imagePaths !== undefined && extra.imagePaths.length > 0) {
      for (const img of extra.imagePaths) {
        imagePaths.push(img);
      }
    } else if (request.messages !== undefined) {
      for (const msg of request.messages) {
        if (msg.images !== undefined) {
          for (const img of msg.images) {
            imagePaths.push(img);
          }
        }
      }
    }
    const stopTokenIds: number[] = extra.stopTokenIds !== undefined ? extra.stopTokenIds : [];
    return this.enqueue(request, imagePaths, stopTokenIds, handlers);
  }

  /** 图文推理：imagePaths 为设备可读的本地图片绝对路径，按 prompt 中 [[image]] 顺序对应 */
  inferWithImages(request: InferenceRequest, imagePaths: string[],
    handlers: InferenceHandlers): Promise<InferenceResult> {
    const extra: ImageInferenceRequest = request as ImageInferenceRequest;
    const stopTokenIds: number[] = extra.stopTokenIds !== undefined ? extra.stopTokenIds : [];
    return this.enqueue(request, imagePaths, stopTokenIds, handlers);
  }

  private enqueue(request: InferenceRequest, imagePaths: string[], stopTokenIds: number[],
    handlers: InferenceHandlers): Promise<InferenceResult> {
    return new Promise<InferenceResult>((resolve: (r: InferenceResult) => void,
      reject: (m: string) => void) => {
      const runtime: ModelRuntime | undefined = this.models.get(request.modelId);
      if (runtime === undefined) {
        reject('未加载模型');
        return;
      }
      if (runtime.cliProxy !== true && !runtime.platformVerified) {
        if (!matchesPlatform(runtime.entry)) {
          reject('模型目标平台不匹配或无法验证');
          return;
        }
        runtime.platformVerified = true;
      }
      runtime.queue.push({
        request: request,
        handlers: handlers,
        resolve: resolve,
        reject: reject,
        imagePaths: imagePaths,
        stopTokenIds: stopTokenIds
      });
      this.pump(runtime);
    });
  }

  /**
   * 取消指定模型的 active 请求；不传 modelId 时取消所有模型的 active 请求。
   * 对话/HTTP 的定向取消请用 cancelRequest(handlers)。
   */
  cancelActive(modelId: string = ''): boolean {
    let canceled: boolean = false;
    if (modelId.length > 0) {
      const runtime: ModelRuntime | undefined = this.models.get(modelId);
      return runtime !== undefined ? this.cancelRuntimeActive(runtime) : false;
    }
    for (const id of this.order) {
      const runtime: ModelRuntime | undefined = this.models.get(id);
      if (runtime !== undefined && runtime.active !== null) {
        if (this.cancelRuntimeActive(runtime)) {
          canceled = true;
        }
      }
    }
    return canceled;
  }

  private cancelRuntimeActive(runtime: ModelRuntime): boolean {
    if (runtime.active === null) {
      return false;
    }
    if (runtime.cliProxy === true) {
      runtime.active.canceled = true;
      if (runtime.active.cancel !== undefined) {
        runtime.active.cancel();
        return true;
      }
      if (runtime.active.httpReq !== undefined) {
        try {
          runtime.active.httpReq.destroy();
        } catch (err) {
          // ignore
        }
        return true;
      }
      return false;
    }
    try {
      const result = safeParse<NativeResult>(cannlmcore.cancel(runtime.active.requestId));
      return result !== null && result.ok;
    } catch (err) {
      LogService.warn(TAG, `取消请求失败：${JSON.stringify(err)}`);
      return false;
    }
  }

  /**
   * 只取消属于指定调用方的请求（对话停止/清空）：
   *   - 该请求是某模型的当前 active → 走 native cancel，由 error 事件收尾；
   *   - 该请求仍在排队（例如前面有 WorkBuddy 请求在跑）→ 从队列移除并立即回调 canceled，
   *     不会误取消其他模型/其他调用方的请求。
   */
  cancelRequest(handlers: InferenceHandlers): boolean {
    for (const id of this.order) {
      const runtime: ModelRuntime | undefined = this.models.get(id);
      if (runtime === undefined) {
        continue;
      }
      if (runtime.active !== null && runtime.active.handlers === handlers) {
        return this.cancelRuntimeActive(runtime);
      }
      for (let i = 0; i < runtime.queue.length; i++) {
        if (runtime.queue[i].handlers === handlers) {
          const task: PendingTask = runtime.queue[i];
          runtime.queue.splice(i, 1);
          task.handlers.onError('canceled');
          task.resolve({ text: '', finishReason: 'canceled', tokens: 0 });
          return true;
        }
      }
    }
    return false;
  }

  private pump(runtime: ModelRuntime): void {
    if (runtime.pumping || runtime.active !== null) {
      return;
    }
    runtime.pumping = true;
    try {
      const task: PendingTask | undefined = runtime.queue.shift();
      if (task === undefined) {
        return;
      }
      if (runtime.cliProxy === true) {
        this.dispatchCliSse(runtime, task);
      } else {
        this.dispatchCann(runtime, task);
      }
    } finally {
      runtime.pumping = false;
    }
    // 启动失败（generate 未进入 active）时继续处理队列中后续请求，避免队列卡住
    if (runtime.active === null && runtime.queue.length > 0) {
      this.pump(runtime);
    }
  }

  private cleanupTempFiles(paths: string[] | undefined): void {
    if (paths === undefined || paths.length === 0) {
      return;
    }
    for (const p of paths) {
      try {
        fs.unlinkSync(p);
      } catch (err) {
        // ignore cleanup errors
      }
    }
  }

  private materializeNativeImagePath(raw: string, tempFiles: string[]): string {
    const trimmed: string = raw.trim();
    if (trimmed.startsWith('file:///')) {
      return trimmed.substring(7);
    }
    if (!isDataImageUri(trimmed)) {
      return trimmed;
    }
    const baseDir: string = this.cacheDir.length > 0 ? this.cacheDir : '/tmp';
    const parsed: ParsedDataUri = parseDataImageUri(trimmed);
    const outPath: string = joinPath(baseDir, `engine_mm_${Date.now()}_${++this.tempImgSeq}${parsed.ext}`);
    let fd: number = -1;
    try {
      const file = fs.openSync(outPath, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
      fd = file.fd;
      const buf: ArrayBuffer = parsed.bytes.buffer.slice(
        parsed.bytes.byteOffset,
        parsed.bytes.byteOffset + parsed.bytes.byteLength
      );
      fs.writeSync(fd, buf);
    } catch (err) {
      const msg: string = err instanceof Error ? err.message : String(err);
      throw new Error(`write temp image failed: ${msg}`);
    } finally {
      if (fd >= 0) {
        try {
          fs.closeSync(fd);
        } catch (closeErr) {
          // ignore
        }
      }
    }
    tempFiles.push(outPath);
    return outPath;
  }

  private dispatchCann(runtime: ModelRuntime, task: PendingTask): void {
    const rawImages: string[] = task.imagePaths;
    if (rawImages.length > 0 && !runtime.hasVision) {
      const message: string = '当前模型不支持图片输入';
      this.lastError = message;
      task.reject(message);
      return;
    }
    const tempFiles: string[] = [];
    const imagePaths: string[] = [];
    try {
      for (const rawImg of rawImages) {
        imagePaths.push(this.materializeNativeImagePath(rawImg, tempFiles));
      }
    } catch (err) {
      this.cleanupTempFiles(tempFiles);
      const message: string = err instanceof Error ? err.message : `图片解码失败：${JSON.stringify(err)}`;
      this.lastError = message;
      task.reject(message);
      return;
    }
    let prompt: string = task.request.prompt;
    if (imagePaths.length > 0) {
      const existing: number = countOccurrences(prompt, IMAGE_SENTINEL);
      if (existing > 0 && existing !== imagePaths.length) {
        this.cleanupTempFiles(tempFiles);
        const message: string = `图片占位符数量不匹配：prompt=${existing} images=${imagePaths.length}`;
        this.lastError = message;
        task.reject(message);
        return;
      }
      if (existing === 0) {
        prompt = ensureImagePlaceholders(prompt, imagePaths.length);
      }
    }
    prompt = normalizePromptForFamily(runtime.family, prompt);
    const stopTokenIds: number[] = mergeStopTokens(runtime.stopTokenIds, task.stopTokenIds);
    const payload: EngineGeneratePayload = {
      modelId: runtime.entry.id,
      prompt: prompt,
      temperature: task.request.defaults.temperature,
      topK: task.request.defaults.topK,
      topP: task.request.defaults.topP,
      seed: task.request.seed !== undefined ? task.request.seed : 0,
      repetitionPenalty: task.request.defaults.repetitionPenalty,
      maxTokens: task.request.defaults.maxTokens,
      stopStrings: task.request.stopStrings,
      stopTokenIds: stopTokenIds
    };
    if (imagePaths.length > 0) {
      payload.imagePaths = imagePaths;
    }

    const onEvent = (eventText: string): void => {
      const event = safeParse<EngineStreamEvent>(eventText);
      const active: ActiveRequest | null = runtime.active;
      if (event === null || active === null) {
        return;
      }
      if (event.requestId !== undefined && event.requestId !== active.requestId) {
        return;
      }
      if (event.type === 'token') {
        const piece: string = event.text !== undefined ? event.text : '';
        active.text += piece;
        active.handlers.onToken(piece);
      } else if (event.type === 'done') {
        let full: string = event.text !== undefined ? event.text : active.text;
        if (runtime.family === 'minicpm5' && full.endsWith('<|im_end|>')) {
          full = full.substring(0, full.length - '<|im_end|>'.length);
        }
        const finish: string = event.finishReason !== undefined ? event.finishReason : 'stop';
        const count: number = event.tokens !== undefined ? event.tokens : 0;
        runtime.active = null;
        this.cleanupTempFiles(active.tempFiles);
        const usage = finish === 'canceled' || event.tokens === undefined
          ? undefined : makeUsage(count, event.promptTokens, event.cachedTokens);
        active.handlers.onDone(full, finish, count, usage);
        active.resolve({ text: full, finishReason: finish, tokens: count, usage: usage });
        this.pump(runtime);
      } else if (event.type === 'error') {
        const message: string = event.message !== undefined ? event.message : '推理失败';
        runtime.active = null;
        this.cleanupTempFiles(active.tempFiles);
        this.lastError = message;
        active.handlers.onError(message);
        active.resolve({ text: active.text, finishReason: 'error', tokens: 0 });
        this.pump(runtime);
      }
    };

    let raw = '';
    try {
      raw = cannlmcore.generate(JSON.stringify(payload), onEvent);
    } catch (err) {
      this.cleanupTempFiles(tempFiles);
      const message: string = `native generate 异常：${JSON.stringify(err)}`;
      this.lastError = message;
      task.reject(message);
      return;
    }
    const result = safeParse<NativeResult>(raw);
    if (result === null || !result.ok || result.requestId === undefined) {
      this.cleanupTempFiles(tempFiles);
      const message: string = result !== null && result.message !== undefined ? result.message : '推理启动失败';
      this.lastError = message;
      task.reject(message);
      return;
    }
    runtime.active = {
      requestId: result.requestId,
      handlers: task.handlers,
      resolve: task.resolve,
      reject: task.reject,
      text: '',
      tempFiles: tempFiles
    };
  }

  private async probeCliServer(): Promise<CliHealthBody | null> {
    const req = http.createHttp();
    try {
      const opts: http.HttpRequestOptions = {
        method: http.RequestMethod.GET,
        connectTimeout: CLI_HEALTH_TIMEOUT_MS,
        readTimeout: CLI_HEALTH_TIMEOUT_MS,
        expectDataType: http.HttpDataType.STRING,
        usingCache: false
      };
      const resp = await req.request(`${CLI_SERVER_BASE}/health`, opts);
      if (resp.responseCode !== 200 || typeof resp.result !== 'string') {
        return null;
      }
      return safeParse<CliHealthBody>(resp.result);
    } catch (err) {
      return null;
    } finally {
      try {
        req.destroy();
      } catch (err) {
        // ignore
      }
    }
  }

  private dispatchCliSse(runtime: ModelRuntime, task: PendingTask): void {
    if (task.imagePaths.length > 0 && !runtime.hasVision) {
      const message: string = '当前模型不支持图片输入';
      this.lastError = message;
      task.reject(message);
      return;
    }
    const req = http.createHttp();
    const active: ActiveRequest = {
      requestId: Date.now(),
      handlers: task.handlers,
      resolve: task.resolve,
      reject: task.reject,
      text: '',
      httpReq: req,
      canceled: false
    };
    runtime.active = active;

    const stopTokenIds: number[] = mergeStopTokens(runtime.stopTokenIds, task.stopTokenIds);
    const reqBodyObj: CliCompletionRequest = buildCliRequestBody(
      runtime.entry.name,
      runtime.family,
      task.request,
      task.imagePaths,
      stopTokenIds
    );

    const decoder = util.TextDecoder.create('utf-8');
    let lineBuf: string = '';
    let errorBody: string = '';
    let finishReason: string = 'stop';
    let tokenCount: number = 0;
    let upstreamUsage: InferenceUsage | undefined = undefined;
    let sawDone: boolean = false;
    let sawFinishReason: boolean = false;
    let finished: boolean = false;
    let stallTimer: number = -1;

    const clearWatchdog = (): void => {
      if (stallTimer >= 0) {
        clearTimeout(stallTimer);
        stallTimer = -1;
      }
    };

    const complete = (isError: boolean, errorMsg: string): void => {
      if (finished) {
        return;
      }
      finished = true;
      clearWatchdog();
      if (runtime.active === active) {
        runtime.active = null;
      }
      try {
        req.destroy();
      } catch (err) {
        // ignore
      }
      if (active.canceled === true) {
        active.handlers.onError('canceled');
        active.resolve({ text: active.text, finishReason: 'canceled', tokens: tokenCount });
      } else if (isError) {
        this.lastError = errorMsg;
        active.handlers.onError(errorMsg);
        active.resolve({ text: active.text, finishReason: 'error', tokens: 0 });
      } else {
        active.handlers.onDone(active.text, finishReason, tokenCount, upstreamUsage);
        active.resolve({ text: active.text, finishReason: finishReason, tokens: tokenCount, usage: upstreamUsage });
      }
      this.pump(runtime);
    };

    const resetWatchdog = (): void => {
      clearWatchdog();
      if (finished) {
        return;
      }
      stallTimer = setTimeout(() => {
        complete(true, 'CLI 代理响应超时');
      }, CLI_STREAM_READ_TIMEOUT_MS);
    };

    // 取消时直接幂等触发 complete，即使 HttpRequest.destroy() 抑制回调也不会永久死锁
    active.cancel = (): void => {
      active.canceled = true;
      complete(true, 'canceled');
    };

    const isStructuredCliChat: boolean = reqBodyObj.prompt === undefined;
    const prefilledThink: boolean =
      task.request.prompt.endsWith('<think>') || task.request.prompt.endsWith('<think>\n');
    let sawReasoning: boolean = false;
    let thinkClosed: boolean = false;

    const emitPiece = (piece: string, countToken: boolean): void => {
      if (piece.length === 0) {
        return;
      }
      active.text += piece;
      if (countToken && upstreamUsage === undefined) {
        tokenCount += 1;
      }
      active.handlers.onToken(piece);
    };

    const processLine = (rawLine: string): void => {
      const line: string = rawLine.trim();
      if (!line.startsWith('data:')) {
        if (errorBody.length < 2048 && line.length > 0) {
          errorBody += line;
        }
        return;
      }
      const dataStr: string = line.substring(5).trim();
      if (dataStr === '[DONE]') {
        sawDone = true;
        return;
      }
      const chunk = safeParse<CliSseChunk>(dataStr);
      if (chunk === null) {
        return;
      }
      if (chunk.error !== undefined && chunk.error.message !== undefined && chunk.error.message.length > 0) {
        complete(true, chunk.error.message);
        return;
      }
      const counts = chunk.usage;
      if (counts !== undefined && counts !== null && Number.isSafeInteger(counts.completion_tokens) &&
        counts.completion_tokens >= 0) {
        tokenCount = counts.completion_tokens;
        upstreamUsage = makeUsage(tokenCount, counts.prompt_tokens, counts.prompt_tokens_details?.cached_tokens);
      }
      if (chunk.choices !== undefined && chunk.choices.length > 0) {
        const choice: CliSseChoice = chunk.choices[0];
        if (choice.finish_reason !== undefined && choice.finish_reason !== null && choice.finish_reason.length > 0) {
          finishReason = choice.finish_reason;
          sawFinishReason = true;
        }
        if (choice.delta !== undefined) {
          const rPiece: string | undefined = choice.delta.reasoning_content;
          if (rPiece !== undefined && rPiece.length > 0) {
            if (!prefilledThink && !sawReasoning) {
              emitPiece('<think>', false);
            }
            sawReasoning = true;
            emitPiece(rPiece, true);
          }
          const cPiece: string | undefined = choice.delta.content;
          if (cPiece !== undefined && cPiece.length > 0) {
            if (isStructuredCliChat && !thinkClosed && (prefilledThink || sawReasoning)) {
              thinkClosed = true;
              if (!cPiece.startsWith('</think>')) {
                emitPiece('</think>', false);
              }
            }
            emitPiece(cPiece, true);
          }
        }
      }
    };

    req.on('dataReceive', (chunk: ArrayBuffer) => {
      if (finished || active.canceled === true) {
        return;
      }
      resetWatchdog();
      const textChunk: string = decoder.decodeToString(new Uint8Array(chunk), { stream: true });
      lineBuf += textChunk;
      while (true) {
        const nlIdx: number = lineBuf.indexOf('\n');
        if (nlIdx < 0) {
          break;
        }
        const oneLine: string = lineBuf.substring(0, nlIdx);
        lineBuf = lineBuf.substring(nlIdx + 1);
        processLine(oneLine);
        if (finished) {
          return;
        }
      }
    });

    const headers: Record<string, string> = {};
    headers['Content-Type'] = 'application/json';
    const bodyBytes: Uint8Array = encodeUtf8(JSON.stringify(reqBodyObj));
    const bodyBuffer: ArrayBuffer =
      bodyBytes.buffer.slice(bodyBytes.byteOffset, bodyBytes.byteOffset + bodyBytes.byteLength);
    const opts: http.HttpRequestOptions = {
      method: http.RequestMethod.POST,
      header: headers,
      extraData: bodyBuffer,
      usingProtocol: http.HttpProtocol.HTTP1_1,
      connectTimeout: 5000,
      readTimeout: CLI_STREAM_READ_TIMEOUT_MS,
      usingCache: false
    };

    resetWatchdog();
    try {
      req.requestInStream(`${CLI_SERVER_BASE}/v1/chat/completions`, opts, (err: BusinessError, code: number) => {
        if (finished) {
          return;
        }
        const tail: string = decoder.decodeToString(new Uint8Array(0), { stream: false });
        lineBuf += tail;
        if (lineBuf.length > 0) {
          processLine(lineBuf);
          lineBuf = '';
        }
        if (finished) {
          return;
        }
        if (active.canceled === true) {
          complete(true, 'canceled');
          return;
        }
        if (err !== undefined && err !== null && err.code !== 0) {
          complete(true, `CLI 代理请求失败：${err.message}`);
          return;
        }
        if (code < 200 || code >= 300) {
          complete(true, extractCliErrorMessage(errorBody, code));
          return;
        }
        if (!sawDone && !sawFinishReason) {
          complete(true, 'CLI 代理流提前中断（未收到结束标记）');
          return;
        }
        if (finishReason === 'canceled') {
          active.canceled = true;
          complete(true, 'canceled');
          return;
        }
        if (finishReason === 'error') {
          complete(true, 'CLI 代理推理返回错误');
          return;
        }
        complete(false, '');
      });
    } catch (syncErr) {
      const msg: string = syncErr instanceof Error ? syncErr.message : JSON.stringify(syncErr);
      complete(true, `CLI 代理发起请求失败：${msg}`);
    }
  }
}

export const engineService: EngineService = new EngineService();
