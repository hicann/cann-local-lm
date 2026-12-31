/*
 * infiniLLM推理器 — 本地 HTTP 推理服务（OpenAI 兼容）
 *
 * 在 ArkTS 侧用 TCP Server 实现最小 HTTP/1.1：
 *   GET  /health
 *   GET  /v1/models
 *   POST /v1/chat/completions   （stream / 非 stream）
 *   POST /v1/completions
 *   POST /api/generate          （类 Ollama 简化接口）
 *
 * 鉴权：Authorization: Bearer <apiKey>；默认仅监听 127.0.0.1。
 */

import { socket } from '@kit.NetworkKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { util } from '@kit.ArkTS';
import { engineService } from './EngineService';
import { settingsStore } from './SettingsStore';
import { LogService } from './LogService';
import {
  buildChatPrompt,
  ExtractedContent,
  extractMultimodalContent,
  hasPrefilledThink,
  normalizeMessageContent,
  PromptMessage,
  ThinkingOptions
} from './PromptBuilder';
import {
  isDataImageUri,
  normalizeImageUrl,
  parseDataImageUri,
  ParsedDataUri
} from '../model/Multimodal';
import {
  GenerationDefaults,
  InferenceHandlers,
  InferenceUsage,
  InferenceMessage,
  InferenceRequest,
  ModelEntry,
  ServiceStatus
} from '../model/Types';
import { APP_VERSION, DEFAULT_HOST, DEFAULT_PORT, MIN_MAX_TOKENS } from '../model/Constants';
import { orderLoadedIds, pickDefaultModelId } from '../model/ModelPolicy';
import { parseThinkStream, ThinkView } from '../model/ThinkParser';
import { extractToolParamTypes, ParsedToolCall, parseToolCalls, ToolCallView } from '../model/ToolCallParser';
import { WORKBUDDY_ENTRY_ID } from '../model/ThirdParty';
import { workbuddyEntryIdFor } from '../model/WorkbuddyConfig';

const TAG: string = 'HttpServer';
const MAX_HEADER_BYTES: number = 64 * 1024;
const MAX_BODY_BYTES: number = 16 * 1024 * 1024;

/** 把引擎原生结束原因归一化为 OpenAI 客户端约定的 finish_reason */
function normalizeFinishReason(reason: string): string {
  const r: string = reason.toLowerCase();
  if (r.includes('length') || r.includes('max')) {
    return 'length';
  }
  if (r.includes('stop') || r.includes('eos') || r.includes('end')) {
    return 'stop';
  }
  return reason.length > 0 ? reason : 'stop';
}

// ── HTTP 基础结构 ─────────────────────────────────────────────────────────

interface ClientState {
  conn: socket.TCPSocketConnection;
  chunks: Uint8Array[];
  totalBytes: number;
  headerEnd: number;
  headerParsed: boolean;
  method: string;
  target: string;
  headers: Map<string, string>;
  contentLength: number;
  isChunked: boolean;
  continueSent: boolean;
  dispatched: boolean;
  closed: boolean;
  responded: boolean;
  activeHandlers: InferenceHandlers | null;
  origin: string;
  tempFiles: string[];
}

interface HttpRequest {
  method: string;
  path: string;
  query: string;
  headers: Map<string, string>;
  body: string;
}

export interface ChunkedParseResult {
  status: string;
  body: Uint8Array;
}

// ── 请求体 ────────────────────────────────────────────────────────────────

interface ChatMessage {
  role?: Object | null;
  content?: Object | null;
  reasoning_content?: Object | null;
  reasoning?: Object | null;
  tool_calls?: Object[] | null;
  tool_call_id?: Object | null;
  name?: Object | null;
}

interface ChatTemplateKwargs {
  preserve_thinking?: boolean | null;
}

interface ChatRequestBody {
  model?: Object | null;
  messages?: Object | null;
  temperature?: Object | null;
  top_p?: Object | null;
  top_k?: Object | null;
  max_tokens?: Object | null;
  repetition_penalty?: Object | null;
  seed?: Object | null;
  stream?: Object | null;
  stream_options?: Object | null;
  stop?: Object | null;
  preserve_thinking?: boolean | null;
  chat_template_kwargs?: ChatTemplateKwargs | null;
  tools?: Object | null;
  tool_choice?: Object | null;
}

interface CompletionRequestBody {
  model?: Object | null;
  prompt?: Object | null;
  temperature?: Object | null;
  top_p?: Object | null;
  top_k?: Object | null;
  max_tokens?: Object | null;
  repetition_penalty?: Object | null;
  seed?: Object | null;
  stream?: Object | null;
  stream_options?: Object | null;
  stop?: Object | null;
}

// ── 响应体（ArkTS 要求对象字面量必须有显式类型）────────────────────────────

interface ErrorInfo {
  message: string;
  type: string;
}

interface ErrorBody {
  error: ErrorInfo;
}

interface HealthBody {
  status: string;
  version: string;
  /** 默认模型名（兼容旧字段；无已加载模型为空串） */
  model: string;
  /** 全部已加载模型名（默认模型在前） */
  models: string[];
  uptime: number;
}

interface ModelObject {
  id: string;
  object: string;
  created: number;
  owned_by: string;
}

interface ModelListBody {
  object: string;
  data: ModelObject[];
}

interface ChatMessageBody {
  role: string;
  content: string | null;
  reasoning_content?: string;
  tool_calls?: ParsedToolCall[];
}

interface ChatChoice {
  index: number;
  message: ChatMessageBody;
  finish_reason: string;
}

interface StreamOptions {
  include_usage?: boolean;
}

function includeUsage(body: CompletionRequestBody | ChatRequestBody): boolean {
  const options = body.stream_options;
  if (options === undefined || options === null) {
    return false;
  }
  if (body.stream !== true || typeof options !== 'object' || Array.isArray(options)) {
    throw new Error('stream_options requires an object and stream=true');
  }
  const include = (options as StreamOptions).include_usage;
  if (include !== undefined && typeof include !== 'boolean') {
    throw new Error('stream_options.include_usage must be boolean');
  }
  return include === true;
}

interface ChatResponseBody {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: ChatChoice[];
  usage?: InferenceUsage;
}

interface CompletionChoice {
  index: number;
  text: string;
  finish_reason: string;
}

interface CompletionResponseBody {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: CompletionChoice[];
  usage?: InferenceUsage;
}

interface DeltaBody {
  content?: string;
  reasoning_content?: string;
  tool_calls?: ParsedToolCall[];
}

interface ChatChunkChoice {
  index: number;
  delta: DeltaBody;
  finish_reason: string | null;
}

interface ChatChunkBody {
  usage?: InferenceUsage | null;
  id: string;
  object: string;
  created: number;
  model: string;
  choices: ChatChunkChoice[];
}

interface CompletionChunkChoice {
  index: number;
  text: string;
  finish_reason: string | null;
}

interface CompletionChunkBody {
  usage?: InferenceUsage | null;
  id: string;
  object: string;
  created: number;
  model: string;
  choices: CompletionChunkChoice[];
}

// ── 内部运行参数 ─────────────────────────────────────────────────────────

interface RunOptions {
  temperature: number;
  topP: number;
  topK: number;
  maxTokens: number;
  repetitionPenalty: number;
  seed?: number;
  stop: string[];
  stream: boolean;
  includeUsage?: boolean;
  chat: boolean;
  prefilledThink: boolean;
  toolParamTypes?: Map<string, Map<string, string>>;
  /** 诊断：本次请求携带的工具数量，用于观测 prefix cache 前缀稳定性 */
  toolCount?: number;
  id: string;
  images?: string[];
  messages?: InferenceMessage[];
  preserveThinking?: boolean;
}

function statusText(code: number): string {
  switch (code) {
    case 200:
      return 'OK';
    case 204:
      return 'No Content';
    case 400:
      return 'Bad Request';
    case 401:
      return 'Unauthorized';
    case 404:
      return 'Not Found';
    case 405:
      return 'Method Not Allowed';
    case 411:
      return 'Length Required';
    case 413:
      return 'Payload Too Large';
    case 431:
      return 'Request Header Fields Too Large';
    case 500:
      return 'Internal Server Error';
    case 501:
      return 'Not Implemented';
    default:
      return 'OK';
  }
}

function decodeUtf8(bytes: Uint8Array): string {
  try {
    const decoder = util.TextDecoder.create('utf-8');
    return decoder.decodeToString(bytes);
  } catch (err) {
    let out = '';
    for (let i = 0; i < bytes.length; i++) {
      out += String.fromCharCode(bytes[i]);
    }
    return out;
  }
}

function decodeAscii(bytes: Uint8Array, start: number, end: number): string {
  let out: string = '';
  for (let i = start; i < end; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

/** 在分块缓冲中 O(N) 扫描首个 \r\n\r\n 起点，不做 O(N^2) 全量拼接 */
export function findHeaderEndInChunks(chunks: Uint8Array[], maxScan: number): number {
  let globalPos: number = 0;
  let matched: number = 0;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      if (globalPos >= maxScan) {
        return -1;
      }
      const b: number = chunk[i];
      if (matched === 0) {
        if (b === 13) {
          matched = 1;
        }
      } else if (matched === 1) {
        if (b === 10) {
          matched = 2;
        } else if (b === 13) {
          matched = 1;
        } else {
          matched = 0;
        }
      } else if (matched === 2) {
        if (b === 13) {
          matched = 3;
        } else {
          matched = 0;
        }
      } else if (matched === 3) {
        if (b === 10) {
          return globalPos - 3;
        } else if (b === 13) {
          matched = 1;
        } else {
          matched = 0;
        }
      }
      globalPos++;
    }
  }
  return -1;
}

/** 从分块列表中一次性提取 [start, end) 字节切片 */
export function sliceChunks(chunks: Uint8Array[], start: number, end: number): Uint8Array {
  const len: number = end - start;
  if (len <= 0) {
    return new Uint8Array(0);
  }
  const out = new Uint8Array(len);
  let outOffset: number = 0;
  let chunkStart: number = 0;
  for (const chunk of chunks) {
    const chunkEnd: number = chunkStart + chunk.length;
    if (chunkEnd > start && chunkStart < end) {
      const copyFrom: number = start > chunkStart ? start - chunkStart : 0;
      const copyTo: number = end < chunkEnd ? end - chunkStart : chunk.length;
      out.set(chunk.subarray(copyFrom, copyTo), outOffset);
      outOffset += (copyTo - copyFrom);
    }
    chunkStart = chunkEnd;
    if (chunkStart >= end) {
      break;
    }
  }
  return out;
}

function concatBytes(chunks: Uint8Array[]): Uint8Array {
  let total = 0;
  for (const chunk of chunks) {
    total += chunk.length;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

function findCrlf(bytes: Uint8Array, start: number): number {
  for (let i = start; i + 1 < bytes.length; i++) {
    if (bytes[i] === 13 && bytes[i + 1] === 10) {
      return i;
    }
  }
  return -1;
}

/** 严格解析 Content-Length（仅接受纯十进制非负安全整数；非法返回 -1） */
export function parseContentLengthHeader(raw: string): number {
  const trimmed: string = raw.trim();
  if (!/^\d+$/.test(trimmed)) {
    return -1;
  }
  const parsed: number = parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed) || parsed < 0) {
    return -1;
  }
  return parsed;
}

/** 解析 HTTP/1.1 Transfer-Encoding: chunked 包体 */
export function parseChunkedBody(bytes: Uint8Array, maxBytes: number): ChunkedParseResult {
  const parts: Uint8Array[] = [];
  let pos: number = 0;
  let totalDecoded: number = 0;
  while (true) {
    const lineEnd: number = findCrlf(bytes, pos);
    if (lineEnd < 0) {
      return { status: 'incomplete', body: new Uint8Array(0) };
    }
    const sizeLine: string = decodeAscii(bytes, pos, lineEnd);
    const semiIdx: number = sizeLine.indexOf(';');
    const sizeHex: string = (semiIdx >= 0 ? sizeLine.substring(0, semiIdx) : sizeLine).trim();
    if (!/^[0-9a-fA-F]+$/.test(sizeHex)) {
      return { status: 'invalid', body: new Uint8Array(0) };
    }
    const chunkSize: number = parseInt(sizeHex, 16);
    if (!Number.isSafeInteger(chunkSize) || chunkSize < 0) {
      return { status: 'invalid', body: new Uint8Array(0) };
    }
    pos = lineEnd + 2;
    if (chunkSize === 0) {
      if (pos + 2 <= bytes.length && bytes[pos] === 13 && bytes[pos + 1] === 10) {
        return { status: 'complete', body: concatBytes(parts) };
      }
      // 可选 trailer headers：必须以 \r\n\r\n 结束
      let trailerEnd: number = -1;
      for (let i = pos; i + 3 < bytes.length; i++) {
        if (bytes[i] === 13 && bytes[i + 1] === 10 && bytes[i + 2] === 13 && bytes[i + 3] === 10) {
          trailerEnd = i;
          break;
        }
      }
      if (trailerEnd >= 0) {
        return { status: 'complete', body: concatBytes(parts) };
      }
      return { status: 'incomplete', body: new Uint8Array(0) };
    }
    if (totalDecoded + chunkSize > maxBytes) {
      return { status: 'too_large', body: new Uint8Array(0) };
    }
    if (pos + chunkSize + 2 > bytes.length) {
      return { status: 'incomplete', body: new Uint8Array(0) };
    }
    if (bytes[pos + chunkSize] !== 13 || bytes[pos + chunkSize + 1] !== 10) {
      return { status: 'invalid', body: new Uint8Array(0) };
    }
    parts.push(bytes.subarray(pos, pos + chunkSize));
    totalDecoded += chunkSize;
    pos += chunkSize + 2;
  }
}

/** O(1) 检查分块末尾 4 字节是否为 \r\n\r\n */
function chunksEndWithCrlfCrlf(chunks: Uint8Array[], totalBytes: number): boolean {
  if (totalBytes < 4) {
    return false;
  }
  const tail: Uint8Array = sliceChunks(chunks, totalBytes - 4, totalBytes);
  return tail.length === 4 && tail[0] === 13 && tail[1] === 10 && tail[2] === 13 && tail[3] === 10;
}

/** 检查最新到达的分块（带 4 字节跨包重叠）是否可能包含 chunked 终止符 0\r\n */
function lastChunkMayContainZeroTerminator(chunks: Uint8Array[], bodyStart: number, totalBytes: number): boolean {
  if (chunks.length === 0) {
    return false;
  }
  const lastLen: number = chunks[chunks.length - 1].length;
  const scanStart: number = Math.max(bodyStart, totalBytes - lastLen - 4);
  const windowBytes: Uint8Array = sliceChunks(chunks, scanStart, totalBytes);
  for (let i = 0; i + 2 < windowBytes.length; i++) {
    if (windowBytes[i] === 48 && windowBytes[i + 1] === 13 && windowBytes[i + 2] === 10) {
      return true;
    }
  }
  return false;
}

/** 校验 Origin 是否为本机回环源（localhost / 127.0.0.1 / [::1]） */
export function isLocalOrigin(origin: string): boolean {
  const trimmed: string = origin.trim();
  if (trimmed.length === 0) {
    return false;
  }
  return /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/i.test(trimmed);
}

/** RFC 9110 大小写不敏感 Bearer 鉴权 */
export function isBearerAuthorized(authHeader: string | undefined, apiKey: string): boolean {
  if (apiKey.length === 0) {
    return true;
  }
  if (authHeader === undefined) {
    return false;
  }
  const trimmed: string = authHeader.trim();
  const spaceIdx: number = trimmed.indexOf(' ');
  if (spaceIdx <= 0) {
    return false;
  }
  const scheme: string = trimmed.substring(0, spaceIdx).toLowerCase();
  const token: string = trimmed.substring(spaceIdx + 1).trim();
  return scheme === 'bearer' && token === apiKey;
}

/** 严格校验可选数值字段（null/undefined → -1 哨兵；非 number 或 NaN/Infinity 或越界抛错返回 400） */
export function parseOptionalNumber(
  raw: Object | undefined | null,
  fieldName: string,
  minValue: number,
  strictGreater: boolean,
  maxValue: number = -1
): number {
  if (raw === undefined || raw === null) {
    return -1;
  }
  if (typeof raw !== 'number' || !Number.isFinite(raw as number)) {
    throw new Error(`Invalid numeric field '${fieldName}'`);
  }
  const val: number = raw as number;
  if (strictGreater ? val <= minValue : val < minValue) {
    throw new Error(`Out-of-range numeric field '${fieldName}'`);
  }
  if (maxValue >= 0 && val > maxValue) {
    throw new Error(`Out-of-range numeric field '${fieldName}'`);
  }
  return val;
}

export function parseOptionalSeed(raw: Object | undefined | null): number | undefined {
  if (raw === undefined || raw === null) {
    return undefined;
  }
  if (typeof raw !== 'number' || !Number.isFinite(raw as number)) {
    throw new Error(`Invalid numeric field 'seed'`);
  }
  return Math.floor(raw as number);
}

export function parseOptionalModel(raw: Object | undefined | null): string {
  if (raw === undefined) {
    return '';
  }
  if (typeof raw !== 'string') {
    throw new Error(`Invalid field 'model': expected string`);
  }
  return raw as string;
}

export function parseOptionalStream(raw: Object | undefined | null): boolean {
  if (raw === undefined || raw === null) {
    return false;
  }
  if (typeof raw !== 'boolean') {
    throw new Error(`Invalid field 'stream': expected boolean`);
  }
  return raw as boolean;
}

/** 解析 OpenAI stop 字段：支持 string / string[] / null / undefined，其余类型抛错返回 400 */
export function parseStopParam(raw: Object | undefined | null): string[] {
  if (raw === undefined || raw === null) {
    return [];
  }
  if (typeof raw === 'string') {
    const s: string = raw as string;
    return s.length > 0 ? [s] : [];
  }
  if (Array.isArray(raw)) {
    const arr: Object[] = raw as Object[];
    const out: string[] = [];
    for (const item of arr) {
      if (typeof item === 'string') {
        const s: string = item as string;
        if (s.length > 0 && out.indexOf(s) < 0) {
          out.push(s);
        }
      } else if (item !== null && item !== undefined) {
        throw new Error(`Invalid field 'stop': array items must be strings`);
      }
    }
    return out;
  }
  throw new Error(`Invalid field 'stop': expected string, array of strings, or null`);
}

export function extractThinkingOptions(body: ChatRequestBody): ThinkingOptions | undefined {
  const kwRaw: ChatTemplateKwargs | undefined | null = body.chat_template_kwargs;
  const hasKw: boolean = kwRaw !== undefined && kwRaw !== null && typeof kwRaw === 'object';
  const kw: ChatTemplateKwargs | undefined = hasKw ? (kwRaw as ChatTemplateKwargs) : undefined;

  const preserveThinking: boolean | undefined =
    body.preserve_thinking !== undefined && body.preserve_thinking !== null
      ? body.preserve_thinking
      : (kw !== undefined && kw.preserve_thinking !== undefined && kw.preserve_thinking !== null
        ? kw.preserve_thinking : undefined);
  if (preserveThinking === undefined) {
    return undefined;
  }
  // 注意：此处刻意不透传 reasoning_effort / base_reasoning_effort。
  // HTTP 路径的 pos0 effort 恒为默认档（high），保证 leadingSystem 前缀字节级稳定，
  //  WorkBuddy 多轮工具调用才能命中引擎的 LCP prefix cache。
  return {
    preserveThinking: preserveThinking
  };
}

export interface ParsedChatMessages {
  promptMessages: PromptMessage[];
  inferenceMessages: InferenceMessage[];
  images: string[];
}

/**
 * 解析 OpenAI /v1/chat/completions messages 数组：
 *   - content 支持 string 或 OpenAI content-parts 数组（text / input_text / image_url / input_image / image）；
 *   - 校验每条 image_url 合法性（data:image/...;base64,... 或 file:///...，拒绝路径穿越）；
 *   - 保留逐消息图片关联、reasoning、tool_calls / tool_call_id / name，同时汇总扁平 images 列表。
 */
export function parseChatMessages(messages: ChatMessage[]): ParsedChatMessages {
  const promptMessages: PromptMessage[] = [];
  const inferenceMessages: InferenceMessage[] = [];
  const allImages: string[] = [];
  for (const message of messages) {
    if (message === null || message === undefined || typeof message !== 'object') {
      throw new Error('each message must be an object');
    }
    if (typeof message.role !== 'string' || (message.role as string).length === 0) {
      throw new Error('each message must have a non-empty string role');
    }
    const role: string = message.role as string;
    const extracted: ExtractedContent = extractMultimodalContent(message.content, true);
    const msgImages: string[] = [];
    for (const rawUrl of extracted.images) {
      const normalized: string = normalizeImageUrl(rawUrl);
      msgImages.push(normalized);
      allImages.push(normalized);
    }
    const item: PromptMessage = {
      role: role,
      content: extracted.text
    };
    const infMsg: InferenceMessage = {
      role: role,
      content: extracted.text
    };
    if (msgImages.length > 0) {
      item.images = msgImages;
      infMsg.images = msgImages.slice();
    }
    if (message.reasoning_content !== undefined && message.reasoning_content !== null) {
      const rc: string = normalizeMessageContent(message.reasoning_content);
      item.reasoningContent = rc;
      infMsg.reasoningContent = rc;
    }
    if (message.reasoning !== undefined && message.reasoning !== null) {
      const r: string = normalizeMessageContent(message.reasoning);
      item.reasoning = r;
      if (infMsg.reasoningContent === undefined) {
        infMsg.reasoningContent = r;
      }
    }
    if (message.tool_calls !== undefined && message.tool_calls !== null) {
      item.toolCalls = message.tool_calls;
    }
    if (typeof message.tool_call_id === 'string') {
      item.toolCallId = message.tool_call_id as string;
    }
    if (typeof message.name === 'string') {
      item.name = message.name as string;
    }
    promptMessages.push(item);
    inferenceMessages.push(infMsg);
  }
  return {
    promptMessages: promptMessages,
    inferenceMessages: inferenceMessages,
    images: allImages
  };
}

export function buildPrompt(
  model: ModelEntry | null,
  messages: ChatMessage[],
  thinking?: ThinkingOptions,
  tools?: Object[] | null,
  toolChoice?: Object | null
): string {
  // T-47：与试跑页共用同一套 chat template 规则（service/PromptBuilder.ets）
  const parsed: ParsedChatMessages = parseChatMessages(messages);
  return buildChatPrompt(model, parsed.promptMessages, 0, thinking, tools, toolChoice);
}

export function mergeStop(fromRequest: Object | string | string[] | null | undefined, fromModel: string[]): string[] {
  const out: string[] = [];
  if (typeof fromRequest === 'string') {
    const s: string = fromRequest as string;
    if (s.length > 0) {
      out.push(s);
    }
  } else if (Array.isArray(fromRequest)) {
    const arr: Object[] = fromRequest as Object[];
    for (const item of arr) {
      if (typeof item === 'string') {
        const s: string = item as string;
        if (s.length > 0 && out.indexOf(s) < 0) {
          out.push(s);
        }
      }
    }
  }
  for (const item of fromModel) {
    if (item.length > 0 && out.indexOf(item) < 0) {
      out.push(item);
    }
  }
  return out;
}

function nowSeconds(): number {
  return Math.floor(Date.now() / 1000);
}

/** 由请求 id 反推通道名，用于调用记录（FR-914） */
function channelOf(id: string): string {
  if (id.indexOf('chatcmpl-') === 0) {
    return 'chat';
  }
  if (id.indexOf('gen-') === 0) {
    return 'generate';
  }
  return 'completions';
}

export class HttpServer {
  private server: socket.TCPSocketServer | null = null;
  private clients: Map<number, ClientState> = new Map<number, ClientState>();
  private apiKey: string = '';
  private host: string = DEFAULT_HOST;
  private port: number = DEFAULT_PORT;
  private running: boolean = false;
  private startedAt: number = 0;
  private requestCount: number = 0;
  private tokenCount: number = 0;
  private lastError: string = '';
  private cacheDir: string = '';
  private tempImgSeq: number = 0;

  setCacheDir(dir: string): void {
    this.cacheDir = dir;
  }

  getStatus(): ServiceStatus {
    const status: ServiceStatus = {
      running: this.running,
      host: this.host,
      port: this.port,
      startedAt: this.startedAt,
      requestCount: this.requestCount,
      tokenCount: this.tokenCount,
      lastError: this.lastError
    };
    return status;
  }

  baseUrl(): string {
    return `http://${this.host}:${this.port}/v1`;
  }

  /** 更新鉴权 Key（重置 API Key 时无需重启服务，旧 Key 立即失效） */
  setApiKey(apiKey: string): void {
    this.apiKey = apiKey;
  }

  async start(host: string, port: number, apiKey: string, cacheDir: string = ''): Promise<boolean> {
    if (cacheDir.length > 0) {
      this.cacheDir = cacheDir;
    }
    if (this.running) {
      return true;
    }
    this.host = host;
    this.port = port;
    this.apiKey = apiKey;
    this.lastError = '';

    try {
      const server = socket.constructTCPSocketServerInstance();
      server.on('connect', (connection: socket.TCPSocketConnection) => {
        this.onConnection(connection);
      });
      server.on('error', (err: BusinessError) => {
        this.lastError = err.message;
        LogService.error(TAG, `服务端错误：${err.message}`);
      });
      const address: socket.NetAddress = {
        address: host,
        port: port,
        family: 1
      };
      await server.listen(address);
      this.server = server;
      this.running = true;
      this.startedAt = Date.now();
      LogService.info(TAG, `推理服务已启动：${host}:${port}`);
      return true;
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      this.lastError = error.message;
      LogService.error(TAG, `启动失败：${error.message}（端口 ${port} 可能被占用）`);
      return false;
    }
  }

  async stop(): Promise<void> {
    if (this.server === null) {
      this.running = false;
      return;
    }
    try {
      await this.server.close();
    } catch (err) {
      LogService.warn(TAG, '关闭服务端失败');
    }
    this.clients.forEach((state: ClientState) => {
      state.closed = true;
      this.cancelClientInference(state);
      try {
        state.conn.close();
      } catch (err) {
        // ignore
      }
    });
    this.clients.clear();
    this.server = null;
    this.running = false;
    LogService.info(TAG, '推理服务已停止');
  }

  private cleanupTempFiles(state: ClientState): void {
    if (state.tempFiles.length === 0) {
      return;
    }
    const toRemove: string[] = state.tempFiles.slice();
    state.tempFiles = [];
    for (const filePath of toRemove) {
      try {
        fs.unlinkSync(filePath);
      } catch (err) {
        // ignore cleanup errors
      }
    }
  }

  private writeTempImage(parsed: ParsedDataUri): string {
    const baseDir: string = this.cacheDir.length > 0 ? this.cacheDir : '/tmp';
    const sep: string = baseDir.endsWith('/') ? '' : '/';
    const filePath: string = `${baseDir}${sep}http_mm_${Date.now()}_${++this.tempImgSeq}${parsed.ext}`;
    let fd: number = -1;
    try {
      const opened = fs.openSync(filePath, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
      fd = opened.fd;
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
    return filePath;
  }

  /** 原生 NAPI 模式需读取本地文件（OH_ImageSourceNative）：将 data:image/...;base64,... 解码到 cacheDir 临时文件 */
  private materializeDataUrisForNative(parsed: ParsedChatMessages, state: ClientState): void {
    const uriToPath: Map<string, string> = new Map<string, string>();
    try {
      for (let i = 0; i < parsed.images.length; i++) {
        const imgUrl: string = parsed.images[i];
        if (!isDataImageUri(imgUrl)) {
          continue;
        }
        let localPath: string | undefined = uriToPath.get(imgUrl);
        if (localPath === undefined) {
          const decoded: ParsedDataUri = parseDataImageUri(imgUrl);
          localPath = this.writeTempImage(decoded);
          uriToPath.set(imgUrl, localPath);
          state.tempFiles.push(localPath);
        }
        parsed.images[i] = localPath;
      }
      if (uriToPath.size > 0) {
        for (const msg of parsed.inferenceMessages) {
          if (msg.images !== undefined) {
            for (let j = 0; j < msg.images.length; j++) {
              const mapped: string | undefined = uriToPath.get(msg.images[j]);
              if (mapped !== undefined) {
                msg.images[j] = mapped;
              }
            }
          }
        }
      }
    } catch (err) {
      this.cleanupTempFiles(state);
      const errMsg: string = err instanceof Error ? err.message : String(err);
      throw new Error(errMsg);
    }
  }

  private cancelClientInference(state: ClientState): void {
    const handlers: InferenceHandlers | null = state.activeHandlers;
    if (handlers !== null) {
      state.activeHandlers = null;
      engineService.cancelRequest(handlers);
    }
    this.cleanupTempFiles(state);
  }

  private onConnection(connection: socket.TCPSocketConnection): void {
    const state: ClientState = {
      conn: connection,
      chunks: [],
      totalBytes: 0,
      headerEnd: -1,
      headerParsed: false,
      method: '',
      target: '',
      headers: new Map<string, string>(),
      contentLength: 0,
      isChunked: false,
      continueSent: false,
      dispatched: false,
      closed: false,
      responded: false,
      activeHandlers: null,
      origin: '',
      tempFiles: []
    };
    this.clients.set(connection.clientId, state);
    connection.on('message', (info: socket.SocketMessageInfo) => {
      if (state.closed || state.dispatched) {
        return;
      }
      const chunk = new Uint8Array(info.message);
      state.chunks.push(chunk);
      state.totalBytes += chunk.length;
      this.tryHandle(state);
    });
    connection.on('close', () => {
      state.closed = true;
      this.clients.delete(connection.clientId);
      this.cancelClientInference(state);
    });
    connection.on('error', (err: BusinessError) => {
      state.closed = true;
      this.clients.delete(connection.clientId);
      this.cancelClientInference(state);
      LogService.warn(TAG, `连接错误：${err.message}`);
    });
  }

  private tryHandle(state: ClientState): void {
    if (state.closed || state.dispatched) {
      return;
    }

    if (!state.headerParsed) {
      const headerEnd: number = findHeaderEndInChunks(state.chunks, MAX_HEADER_BYTES + 4);
      if (headerEnd < 0) {
        if (state.totalBytes > MAX_HEADER_BYTES) {
          state.dispatched = true;
          state.chunks = [];
          state.totalBytes = 0;
          this.sendError(state, 413, 'Request headers too large', 'invalid_request_error');
        }
        return;
      }
      if (headerEnd > MAX_HEADER_BYTES) {
        state.dispatched = true;
        state.chunks = [];
        state.totalBytes = 0;
        this.sendError(state, 413, 'Request headers too large', 'invalid_request_error');
        return;
      }
      const headerBytes: Uint8Array = sliceChunks(state.chunks, 0, headerEnd);
      const headerText: string = decodeUtf8(headerBytes);
      const lines: string[] = headerText.split('\r\n');
      if (lines.length === 0) {
        state.dispatched = true;
        state.chunks = [];
        state.totalBytes = 0;
        this.sendError(state, 400, 'Malformed HTTP request', 'invalid_request_error');
        return;
      }
      const requestLine: string[] = lines[0].split(' ');
      if (requestLine.length < 2 || requestLine[0].length === 0 || requestLine[1].length === 0) {
        state.dispatched = true;
        state.chunks = [];
        state.totalBytes = 0;
        this.sendError(state, 400, 'Malformed HTTP request line', 'invalid_request_error');
        return;
      }
      const headers: Map<string, string> = new Map<string, string>();
      for (let i = 1; i < lines.length; i++) {
        const index: number = lines[i].indexOf(':');
        if (index > 0) {
          const key: string = lines[i].substring(0, index).trim().toLowerCase();
          headers.set(key, lines[i].substring(index + 1).trim());
        }
      }
      const originHeader: string | undefined = headers.get('origin');
      state.origin = originHeader !== undefined ? originHeader : '';

      const teHeader: string | undefined = headers.get('transfer-encoding');
      const isChunked: boolean = teHeader !== undefined && teHeader.toLowerCase().indexOf('chunked') >= 0;
      let contentLength: number = 0;
      if (!isChunked) {
        const lengthHeader: string | undefined = headers.get('content-length');
        if (lengthHeader !== undefined) {
          contentLength = parseContentLengthHeader(lengthHeader);
          if (contentLength < 0) {
            state.dispatched = true;
            state.chunks = [];
            state.totalBytes = 0;
            this.sendError(state, 400, 'Invalid Content-Length header', 'invalid_request_error');
            return;
          }
          if (contentLength > MAX_BODY_BYTES) {
            state.dispatched = true;
            state.chunks = [];
            state.totalBytes = 0;
            this.sendError(state, 413, 'Payload Too Large', 'invalid_request_error');
            return;
          }
        }
      }

      const expectHeader: string | undefined = headers.get('expect');
      if (expectHeader !== undefined && expectHeader.toLowerCase().indexOf('100-continue') >= 0 &&
        !state.continueSent) {
        state.continueSent = true;
        state.conn.send({ data: 'HTTP/1.1 100 Continue\r\n\r\n' }).catch(() => {
          // ignore; connection error handler cleans up
        });
      }

      state.headerEnd = headerEnd;
      state.headerParsed = true;
      state.method = requestLine[0];
      state.target = requestLine[1];
      state.headers = headers;
      state.contentLength = contentLength;
      state.isChunked = isChunked;
    }

    const bodyStart: number = state.headerEnd + 4;
    const receivedBodyBytes: number = state.totalBytes - bodyStart;
    let body: string = '';

    if (state.isChunked) {
      if (receivedBodyBytes > MAX_BODY_BYTES + 65536) {
        state.dispatched = true;
        state.chunks = [];
        state.totalBytes = 0;
        this.sendError(state, 413, 'Payload Too Large', 'invalid_request_error');
        return;
      }
      const shouldAttemptDecode: boolean =
        receivedBodyBytes <= 4096 ||
        chunksEndWithCrlfCrlf(state.chunks, state.totalBytes) ||
        lastChunkMayContainZeroTerminator(state.chunks, bodyStart, state.totalBytes);
      if (!shouldAttemptDecode) {
        return;
      }
      const rawBodyBytes: Uint8Array = sliceChunks(state.chunks, bodyStart, state.totalBytes);
      const parsed: ChunkedParseResult = parseChunkedBody(rawBodyBytes, MAX_BODY_BYTES);
      if (parsed.status === 'incomplete') {
        return;
      }
      if (parsed.status === 'too_large') {
        state.dispatched = true;
        state.chunks = [];
        state.totalBytes = 0;
        this.sendError(state, 413, 'Payload Too Large', 'invalid_request_error');
        return;
      }
      if (parsed.status !== 'complete') {
        state.dispatched = true;
        state.chunks = [];
        state.totalBytes = 0;
        this.sendError(state, 400, 'Malformed chunked transfer body', 'invalid_request_error');
        return;
      }
      body = parsed.body.length > 0 ? decodeUtf8(parsed.body) : '';
    } else {
      if (receivedBodyBytes < state.contentLength) {
        if (receivedBodyBytes > MAX_BODY_BYTES) {
          state.dispatched = true;
          state.chunks = [];
          state.totalBytes = 0;
          this.sendError(state, 413, 'Payload Too Large', 'invalid_request_error');
        }
        return;
      }
      if (state.contentLength > 0) {
        const bodyBytes: Uint8Array = sliceChunks(state.chunks, bodyStart, bodyStart + state.contentLength);
        body = decodeUtf8(bodyBytes);
      }
    }

    state.dispatched = true;
    state.chunks = [];
    state.totalBytes = 0;

    let path: string = state.target;
    let query: string = '';
    const qIndex: number = state.target.indexOf('?');
    if (qIndex >= 0) {
      path = state.target.substring(0, qIndex);
      query = state.target.substring(qIndex + 1);
    }
    const request: HttpRequest = {
      method: state.method,
      path: path,
      query: query,
      headers: state.headers,
      body: body
    };
    try {
      this.dispatch(state, request);
    } catch (err) {
      const message = err instanceof Error ? err.message : JSON.stringify(err);
      LogService.error(TAG, `请求处理异常：${message}`);
      this.sendError(state, 500, message, 'internal_error');
    }
  }

  private corsHeaders(origin: string = ''): Map<string, string> {
    const headers: Map<string, string> = new Map<string, string>();
    if (isLocalOrigin(origin)) {
      headers.set('Access-Control-Allow-Origin', origin.trim());
      headers.set('Vary', 'Origin');
    }
    headers.set('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    headers.set('Access-Control-Allow-Headers', 'Authorization, Content-Type');
    return headers;
  }

  private async send(state: ClientState, code: number, contentType: string, body: string): Promise<void> {
    if (state.closed || state.responded) {
      return;
    }
    // 同一连接只允许一个响应（并发错误回调/异常兜底重复触发时避免写出两个头）
    state.responded = true;
    const headers = this.corsHeaders(state.origin);
    headers.set('Content-Type', contentType);
    let contentLength = 0;
    if (body.length > 0) {
      contentLength = new util.TextEncoder().encodeInto(body).length;
    }
    headers.set('Content-Length', `${contentLength}`);
    headers.set('Connection', 'close');
    let head = `HTTP/1.1 ${code} ${statusText(code)}\r\n`;
    headers.forEach((value: string, key: string) => {
      head += `${key}: ${value}\r\n`;
    });
    head += '\r\n';
    try {
      await state.conn.send({ data: head });
      if (body.length > 0) {
        await state.conn.send({ data: body });
      }
    } catch (err) {
      LogService.warn(TAG, '响应发送失败');
    } finally {
      state.closed = true;
      this.clients.delete(state.conn.clientId);
      try {
        await state.conn.close();
      } catch (err) {
        // ignore
      }
    }
  }

  private sendJson(state: ClientState, code: number, payload: Object): void {
    this.send(state, code, 'application/json; charset=utf-8', JSON.stringify(payload));
  }

  private sendError(state: ClientState, code: number, message: string, type: string): void {
    const info: ErrorInfo = { message: message, type: type };
    const body: ErrorBody = { error: info };
    this.sendJson(state, code, body);
  }

  private authorized(request: HttpRequest): boolean {
    return isBearerAuthorized(request.headers.get('authorization'), this.apiKey);
  }

  private dispatch(state: ClientState, request: HttpRequest): void {
    if (request.method === 'OPTIONS') {
      this.send(state, 204, 'text/plain', '');
      return;
    }
    if (request.path === '/health') {
      const ordered: ModelEntry[] = this.orderedLoadedModels();
      const modelNames: string[] = [];
      for (const item of ordered) {
        modelNames.push(item.name);
      }
      const body: HealthBody = {
        status: this.running ? 'ok' : 'stopped',
        version: APP_VERSION,
        model: ordered.length > 0 ? ordered[0].name : '',
        models: modelNames,
        uptime: this.startedAt > 0 ? nowSeconds() - Math.floor(this.startedAt / 1000) : 0
      };
      this.sendJson(state, 200, body);
      return;
    }
    if (!this.authorized(request)) {
      this.sendError(state, 401, 'Invalid API key', 'invalid_request_error');
      return;
    }
    this.requestCount++;
    if (request.path === '/v1/models' && request.method === 'GET') {
      this.handleModels(state);
      return;
    }
    if (request.path === '/v1/chat/completions' && request.method === 'POST') {
      this.handleChat(state, request);
      return;
    }
    if (request.path === '/v1/completions' && request.method === 'POST') {
      this.handleCompletion(state, request);
      return;
    }
    if (request.path === '/api/generate' && request.method === 'POST') {
      this.handleGenerate(state, request);
      return;
    }
    this.sendError(state, 404, `Unknown endpoint ${request.path}`, 'invalid_request_error');
  }

  private handleModels(state: ClientState): void {
    const data: ModelObject[] = [];
    const ordered: ModelEntry[] = this.orderedLoadedModels();
    for (const active of ordered) {
      const entry: ModelObject = {
        id: active.name,
        object: 'model',
        created: Math.floor(active.installedAt / 1000),
        owned_by: active.organization.length > 0 ? active.organization : 'local'
      };
      data.push(entry);
    }
    const body: ModelListBody = { object: 'list', data: data };
    this.sendJson(state, 200, body);
  }

  /**
   * 已加载模型按「默认模型在前，其余保持装载顺序」排列。
   * 默认模型 id 取 settings.defaultModelId，失效时回落到第一个已加载模型。
   */
  private orderedLoadedModels(): ModelEntry[] {
    const loaded: ModelEntry[] = engineService.loadedModels();
    if (loaded.length === 0) {
      return [];
    }
    const ids: string[] = [];
    for (const entry of loaded) {
      ids.push(entry.id);
    }
    const orderedIds: string[] = orderLoadedIds(ids, pickDefaultModelId(ids, settingsStore.current().defaultModelId));
    const out: ModelEntry[] = [];
    for (const id of orderedIds) {
      for (const entry of loaded) {
        if (entry.id === id) {
          out.push(entry);
          break;
        }
      }
    }
    return out;
  }

  /**
   * 解析请求的 model 字段（多模型：
   *   - 未带 model：使用默认模型（默认模型在前排列的第一个）；
   *   - 带 model：可以是任一已加载模型的 name / enName / id；
   *   - WorkBuddy 会把其自定义模型条目 id 作为 model 发送：新条目 id 就是模型名，
   *     直接命中下面的 name 匹配；旧条目 id `local-model-hub` / `local-model-hub-<模型名>`
   *     仍兼容，分别指向默认模型与对应已加载模型；
   *   - 不匹配或未加载返回 null，由调用方返回 404（不会静默改用另一个模型）。
   */
  private resolveModel(name: string): ModelEntry | null {
    const loaded: ModelEntry[] = this.orderedLoadedModels();
    if (loaded.length === 0) {
      return null;
    }
    const defaultModel: ModelEntry = loaded[0];
    if (name.length === 0) {
      return defaultModel;
    }
    if (name === WORKBUDDY_ENTRY_ID) {
      return defaultModel;
    }
    for (const model of loaded) {
      // 旧前缀条目 id（历史配置）：local-model-hub-<清洗后的模型名>
      if (name === `local-model-hub-${workbuddyEntryIdFor(model.name)}`) {
        return model;
      }
    }
    for (const model of loaded) {
      // 新条目 id 就是模型名，与 model.name 一致；enName / id 兼容其它调用方
      if (name === model.name || name === model.enName || name === model.id ||
        name === workbuddyEntryIdFor(model.name)) {
        return model;
      }
    }
    return null;
  }

  private noModelReason(requested: string): string {
    const loaded: ModelEntry[] = this.orderedLoadedModels();
    if (loaded.length === 0) {
      return 'No model loaded';
    }
    if (loaded.length === 1) {
      return `Model '${requested}' is not loaded; current model is '${loaded[0].name}'`;
    }
    const names: string[] = [];
    for (const model of loaded) {
      names.push(model.name);
    }
    return `Model '${requested}' is not loaded; loaded models: ${names.join(', ')}`;
  }

  private parseBody<T>(text: string): T | null {
    try {
      const parsed: Object = JSON.parse(text) as Object;
      if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
        return null;
      }
      return parsed as T;
    } catch (err) {
      return null;
    }
  }

  private handleChat(state: ClientState, request: HttpRequest): void {
    const body = this.parseBody<ChatRequestBody>(request.body);
    if (body === null) {
      this.sendError(state, 400, 'Invalid JSON body', 'invalid_request_error');
      return;
    }
    let requestedModel: string = '';
    try {
      requestedModel = parseOptionalModel(body.model);
    } catch (err) {
      const msg: string = err instanceof Error ? err.message : String(err);
      this.sendError(state, 400, msg, 'invalid_request_error');
      return;
    }
    if (!Array.isArray(body.messages) || (body.messages as Object[]).length === 0) {
      this.sendError(state, 400, 'messages must be a non-empty array', 'invalid_request_error');
      return;
    }
    const messages: ChatMessage[] = body.messages as ChatMessage[];
    const model = this.resolveModel(requestedModel);
    if (model === null) {
      this.sendError(state, 404, this.noModelReason(requestedModel), 'model_not_found');
      return;
    }
    const rawThinking: ThinkingOptions | undefined = extractThinkingOptions(body);
    let parsedMessages: ParsedChatMessages;
    let prompt: string = '';
    let opts: RunOptions;
    try {
      parsedMessages = parseChatMessages(messages);
      let toolsArr: Object[] | null = null;
      if (body.tools !== undefined && body.tools !== null) {
        if (!Array.isArray(body.tools)) {
          throw new Error("field 'tools' must be an array");
        }
        toolsArr = body.tools as Object[];
      }
      prompt = buildChatPrompt(model, parsedMessages.promptMessages, 0, rawThinking, toolsArr, body.tool_choice);
      opts = {
        temperature: parseOptionalNumber(body.temperature, 'temperature', 0, false),
        topP: parseOptionalNumber(body.top_p, 'top_p', 0, true, 1),
        topK: parseOptionalNumber(body.top_k, 'top_k', 0, false),
        maxTokens: parseOptionalNumber(body.max_tokens, 'max_tokens', 0, true),
        repetitionPenalty: parseOptionalNumber(body.repetition_penalty, 'repetition_penalty', 0, true),
        seed: parseOptionalSeed(body.seed),
        stop: parseStopParam(body.stop),
        stream: parseOptionalStream(body.stream),
        includeUsage: includeUsage(body),
        chat: true,
        prefilledThink: hasPrefilledThink(prompt),
        toolParamTypes: extractToolParamTypes(toolsArr),
        toolCount: toolsArr !== null ? toolsArr.length : 0,
        id: `chatcmpl-${Date.now()}`
      };
      if (rawThinking !== undefined && rawThinking.preserveThinking !== undefined &&
        rawThinking.preserveThinking !== null) {
        opts.preserveThinking = rawThinking.preserveThinking;
      }
    } catch (err) {
      const msg: string = err instanceof Error ? err.message : String(err);
      this.sendError(state, 400, msg, 'invalid_request_error');
      return;
    }
    if (parsedMessages.images.length > 0) {
      if (!engineService.supportsVision(model.id)) {
        this.sendError(state, 400, `Model '${model.name}' does not support image inputs`, 'invalid_request_error');
        return;
      }
      if (!engineService.isCliProxy(model.id)) {
        try {
          this.materializeDataUrisForNative(parsedMessages, state);
        } catch (err) {
          const msg: string = err instanceof Error ? err.message : String(err);
          this.sendError(state, 500, `Failed to decode image payload: ${msg}`, 'internal_error');
          return;
        }
      }
      opts.images = parsedMessages.images;
      opts.messages = parsedMessages.inferenceMessages;
    }
    this.runInference(state, model, prompt, opts);
  }

  private handleCompletion(state: ClientState, request: HttpRequest): void {
    const body = this.parseBody<CompletionRequestBody>(request.body);
    if (body === null || typeof body.prompt !== 'string') {
      this.sendError(state, 400, 'prompt must be a string', 'invalid_request_error');
      return;
    }
    let requestedModel: string = '';
    try {
      requestedModel = parseOptionalModel(body.model);
    } catch (err) {
      const msg: string = err instanceof Error ? err.message : String(err);
      this.sendError(state, 400, msg, 'invalid_request_error');
      return;
    }
    const model = this.resolveModel(requestedModel);
    if (model === null) {
      this.sendError(state, 404, this.noModelReason(requestedModel), 'model_not_found');
      return;
    }
    const promptStr: string = body.prompt as string;
    let opts: RunOptions;
    try {
      opts = {
        temperature: parseOptionalNumber(body.temperature, 'temperature', 0, false),
        topP: parseOptionalNumber(body.top_p, 'top_p', 0, true, 1),
        topK: parseOptionalNumber(body.top_k, 'top_k', 0, false),
        maxTokens: parseOptionalNumber(body.max_tokens, 'max_tokens', 0, true),
        repetitionPenalty: parseOptionalNumber(body.repetition_penalty, 'repetition_penalty', 0, true),
        seed: parseOptionalSeed(body.seed),
        stop: parseStopParam(body.stop),
        stream: parseOptionalStream(body.stream),
        includeUsage: includeUsage(body),
        chat: false,
        prefilledThink: false,
        id: `cmpl-${Date.now()}`
      };
    } catch (err) {
      const msg: string = err instanceof Error ? err.message : String(err);
      this.sendError(state, 400, msg, 'invalid_request_error');
      return;
    }
    this.runInference(state, model, promptStr, opts);
  }

  private handleGenerate(state: ClientState, request: HttpRequest): void {
    const body = this.parseBody<CompletionRequestBody>(request.body);
    if (body === null || typeof body.prompt !== 'string') {
      this.sendError(state, 400, 'prompt must be a string', 'invalid_request_error');
      return;
    }
    let requestedModel: string = '';
    try {
      requestedModel = parseOptionalModel(body.model);
    } catch (err) {
      const msg: string = err instanceof Error ? err.message : String(err);
      this.sendError(state, 400, msg, 'invalid_request_error');
      return;
    }
    const model = this.resolveModel(requestedModel);
    if (model === null) {
      this.sendError(state, 404, this.noModelReason(requestedModel), 'model_not_found');
      return;
    }
    const promptStr: string = body.prompt as string;
    let opts: RunOptions;
    try {
      opts = {
        temperature: parseOptionalNumber(body.temperature, 'temperature', 0, false),
        topP: parseOptionalNumber(body.top_p, 'top_p', 0, true, 1),
        topK: parseOptionalNumber(body.top_k, 'top_k', 0, false),
        maxTokens: parseOptionalNumber(body.max_tokens, 'max_tokens', 0, true),
        repetitionPenalty: parseOptionalNumber(body.repetition_penalty, 'repetition_penalty', 0, true),
        seed: parseOptionalSeed(body.seed),
        stop: parseStopParam(body.stop),
        stream: parseOptionalStream(body.stream),
        chat: false,
        prefilledThink: false,
        id: `gen-${Date.now()}`
      };
    } catch (err) {
      const msg: string = err instanceof Error ? err.message : String(err);
      this.sendError(state, 400, msg, 'invalid_request_error');
      return;
    }
    this.runInference(state, model, promptStr, opts);
  }

  private buildInferenceRequest(model: ModelEntry, prompt: string, defaults: GenerationDefaults,
    opts: RunOptions): InferenceRequest {
    const request: InferenceRequest = {
      modelId: model.id,
      prompt: prompt,
      defaults: defaults,
      stopStrings: mergeStop(opts.stop, model.stopStrings),
      seed: opts.seed
    };
    if (opts.images !== undefined && opts.images.length > 0) {
      request.images = opts.images;
    }
    if (opts.messages !== undefined && opts.messages.length > 0) {
      request.messages = opts.messages;
    }
    if (opts.preserveThinking !== undefined) {
      request.preserveThinking = opts.preserveThinking;
    }
    return request;
  }

  /** 诊断：把 prompt/cache token 格式化成日志片段，用于观测 prefix cache 命中率 */
  private cacheUsageText(usage?: InferenceUsage): string {
    if (usage === undefined) {
      return 'prompt=-,cached=-';
    }
    const prompt: number = usage.prompt_tokens !== undefined ? usage.prompt_tokens : -1;
    const cached: number = usage.prompt_tokens_details !== undefined
      ? usage.prompt_tokens_details.cached_tokens : 0;
    return `prompt=${prompt},cached=${cached}`;
  }

  private runInference(state: ClientState, model: ModelEntry, prompt: string, opts: RunOptions): void {
    if (state.closed) {
      this.cleanupTempFiles(state);
      return;
    }
    const defaults: GenerationDefaults = this.defaultsFor(opts, model);
    const startMs = Date.now();
    const toolCount: number = opts.toolCount !== undefined ? opts.toolCount : 0;
    LogService.info(TAG,
      `开始推理：model=${model.name}，stream=${opts.stream}，maxTokens=${defaults.maxTokens}，` +
      `promptChars=${prompt.length}，tools=${toolCount}`);

    if (opts.stream) {
      this.streamInference(state, model, prompt, defaults, opts, startMs);
      return;
    }

    const request: InferenceRequest = this.buildInferenceRequest(model, prompt, defaults, opts);
    let finalized: boolean = false;
    const handlers: InferenceHandlers = {
      onToken: (text: string) => {
        // 非流式：忽略增量，最终一次性返回
        void text;
      },
      onDone: (text: string, finishReason: string, tokens: number, usage?: InferenceUsage) => {
        if (finalized) {
          return;
        }
        finalized = true;
        state.activeHandlers = null;
        this.cleanupTempFiles(state);
        this.tokenCount += tokens;
        LogService.info(TAG,
          `推理完成：model=${model.name}，${tokens} tokens，finish=${finishReason}，${this.cacheUsageText(usage)}`);
        const reason: string = normalizeFinishReason(finishReason);
        if (opts.chat) {
          // Chat 接口剥离 <think> 思考段并解析 <tool_call>，按 OpenAI 协议透出 reasoning_content 与 tool_calls
          const view: ThinkView = parseThinkStream(text.length > 0 ? text : '', opts.prefilledThink, true);
          const tc: ToolCallView = parseToolCalls(view.text, `call_${opts.id}`, true, opts.toolParamTypes);
          const cleanContent: string = tc.content.trim();
          const reasoning: string = view.reasoning.trim();
          const hasCalls: boolean = tc.toolCalls.length > 0;
          const messageBody: ChatMessageBody = {
            role: 'assistant',
            content: (hasCalls && cleanContent.length === 0) ? null : cleanContent
          };
          if (reasoning.length > 0) {
            messageBody.reasoning_content = reasoning;
          }
          if (hasCalls) {
            messageBody.tool_calls = tc.toolCalls;
          }
          const finalReason: string = (hasCalls && reason === 'stop') ? 'tool_calls' : reason;
          const choice: ChatChoice = { index: 0, message: messageBody, finish_reason: finalReason };
          const payload: ChatResponseBody = {
            id: opts.id,
            object: 'chat.completion',
            created: nowSeconds(),
            model: model.name,
            choices: [choice],
            usage: usage
          };
          this.sendJson(state, 200, payload);
        } else {
          // 原始 /v1/completions 与 /api/generate 不剥离 <think>
          const choice: CompletionChoice = { index: 0, text: text, finish_reason: reason };
          const payload: CompletionResponseBody = {
            id: opts.id,
            object: 'text_completion',
            created: nowSeconds(),
            model: model.name,
            choices: [choice],
            usage: usage
          };
          this.sendJson(state, 200, payload);
        }
      },
      onError: (message: string) => {
        if (finalized) {
          return;
        }
        finalized = true;
        state.activeHandlers = null;
        this.cleanupTempFiles(state);
        this.sendError(state, 500, message, 'engine_error');
      }
    };
    state.activeHandlers = handlers;
    engineService.infer(request, handlers).catch((err: string) => {
      if (!finalized) {
        finalized = true;
        state.activeHandlers = null;
        this.cleanupTempFiles(state);
        this.sendError(state, 500, err, 'engine_error');
      }
    });
  }

  private defaultsFor(opts: RunOptions, model: ModelEntry): GenerationDefaults {
    // 基线：产物自带 api_config 用产物默认值，否则用设置页默认值
    const appDefaults: GenerationDefaults = settingsStore.current().defaults;
    const base: GenerationDefaults = model.hasModelDefaults ? {
      temperature: model.temperature,
      topK: model.topK,
      topP: model.topP,
      maxTokens: model.maxTokens,
      repetitionPenalty: model.repetitionPenalty
    } : appDefaults;
    const defaults: GenerationDefaults = {
      temperature: opts.temperature >= 0 ? opts.temperature : base.temperature,
      // top_k=0 合法（关闭 top-k 裁剪），使用 -1 作为未指定哨兵（HAP-03）
      topK: opts.topK >= 0 ? Math.floor(opts.topK) : base.topK,
      topP: opts.topP > 0 ? opts.topP : base.topP,
      // 客户端显式传入时以客户端为准；未指定时至少 512，避免思考模型只输出思考段
      maxTokens: opts.maxTokens > 0 ? Math.floor(opts.maxTokens)
        : (base.maxTokens < MIN_MAX_TOKENS ? MIN_MAX_TOKENS : base.maxTokens),
      repetitionPenalty: opts.repetitionPenalty > 0 ? opts.repetitionPenalty : base.repetitionPenalty
    };
    return defaults;
  }

  private async streamInference(state: ClientState, model: ModelEntry, prompt: string,
    defaults: GenerationDefaults, opts: RunOptions, startMs: number): Promise<void> {
    if (state.closed || state.responded) {
      this.cleanupTempFiles(state);
      return;
    }
    state.responded = true;
    const headers = this.corsHeaders(state.origin);
    headers.set('Content-Type', 'text/event-stream; charset=utf-8');
    headers.set('Cache-Control', 'no-cache');
    headers.set('Connection', 'close');
    let head = 'HTTP/1.1 200 OK\r\n';
    headers.forEach((value: string, key: string) => {
      head += `${key}: ${value}\r\n`;
    });
    head += '\r\n';
    try {
      await state.conn.send({ data: head });
    } catch (err) {
      state.closed = true;
      this.clients.delete(state.conn.clientId);
      this.cleanupTempFiles(state);
      return;
    }
    if (state.closed) {
      this.clients.delete(state.conn.clientId);
      this.cleanupTempFiles(state);
      return;
    }

    // 串行化 SSE 发送队列：保证所有 chunk 与 [DONE] 严格按序落盘后再关闭 TCP（HAP-02）
    let closed: boolean = false;
    let sendQueue: Promise<void> = Promise.resolve();
    const created: number = nowSeconds();
    const enqueueSend = (text: string): void => {
      sendQueue = sendQueue.then(async (): Promise<void> => {
        if (closed || state.closed) {
          return;
        }
        try {
          await state.conn.send({ data: text });
        } catch (err) {
          closed = true;
          state.closed = true;
          this.cancelClientInference(state);
        }
      });
    };
    const finishAndClose = (): void => {
      state.activeHandlers = null;
      this.cleanupTempFiles(state);
      sendQueue = sendQueue.then(async (): Promise<void> => {
        closed = true;
        state.closed = true;
        this.clients.delete(state.conn.clientId);
        try {
          await state.conn.close();
        } catch (err) {
          // ignore
        }
      });
    };

    const sendChunk = (chunk: ChatChunkBody | CompletionChunkBody): void => {
      if (opts.includeUsage) {
        chunk.usage = null;
      }
      enqueueSend(`data: ${JSON.stringify(chunk)}\n\n`);
    };

    const request: InferenceRequest = this.buildInferenceRequest(model, prompt, defaults, opts);
    let rawAcc: string = '';
    let sentLen: number = 0;
    let sentReasoningLen: number = 0;
    let sentToolCalls: number = 0;
    let finalized: boolean = false;

    const handlers: InferenceHandlers = {
      onToken: (text: string) => {
        if (finalized || text.length === 0 || closed || state.closed) {
          return;
        }
        this.tokenCount++;
        rawAcc += text;
        if (!opts.chat) {
          sentLen += text.length;
          const choice: CompletionChunkChoice = { index: 0, text: text, finish_reason: null };
          const payload: CompletionChunkBody = {
            id: opts.id,
            object: 'text_completion',
            created: created,
            model: model.name,
            choices: [choice]
          };
          sendChunk(payload);
          return;
        }
        const view: ThinkView = parseThinkStream(rawAcc, opts.prefilledThink, false);
        const tc: ToolCallView = parseToolCalls(view.text, `call_${opts.id}`, false, opts.toolParamTypes);
        let reasoningDelta: string = '';
        if (view.reasoning.length > sentReasoningLen) {
          reasoningDelta = view.reasoning.substring(sentReasoningLen);
          sentReasoningLen = view.reasoning.length;
        }
        let contentDelta: string = '';
        if (tc.content.length > sentLen) {
          contentDelta = tc.content.substring(sentLen);
          sentLen = tc.content.length;
        }
        if (reasoningDelta.length > 0 || contentDelta.length > 0) {
          const delta: DeltaBody = {};
          if (reasoningDelta.length > 0) {
            delta.reasoning_content = reasoningDelta;
          }
          if (contentDelta.length > 0) {
            delta.content = contentDelta;
          }
          const choice: ChatChunkChoice = { index: 0, delta: delta, finish_reason: null };
          const payload: ChatChunkBody = {
            id: opts.id,
            object: 'chat.completion.chunk',
            created: created,
            model: model.name,
            choices: [choice]
          };
          sendChunk(payload);
        }
        while (sentToolCalls < tc.toolCalls.length) {
          const tcDelta: DeltaBody = { tool_calls: [tc.toolCalls[sentToolCalls]] };
          sentToolCalls++;
          const tcChoice: ChatChunkChoice = { index: 0, delta: tcDelta, finish_reason: null };
          const tcPayload: ChatChunkBody = {
            id: opts.id,
            object: 'chat.completion.chunk',
            created: created,
            model: model.name,
            choices: [tcChoice]
          };
          sendChunk(tcPayload);
        }
      },
      onDone: (text: string, finishReason: string, tokens: number, usage?: InferenceUsage) => {
        if (finalized) {
          return;
        }
        finalized = true;
        LogService.info(TAG,
          `流式推理完成：model=${model.name}，${tokens} tokens，finish=${finishReason}，${this.cacheUsageText(usage)}`);
        const rawFinal: string = text.length > 0 ? text : rawAcc;
        const finish: string = normalizeFinishReason(finishReason);
        if (opts.chat) {
          // 与 onToken 保持同一前导空白口径（不对 finalView.text 做 .trim()），防止 sentLen 错位吞字（HAP-08）
          const finalView: ThinkView = parseThinkStream(rawFinal, opts.prefilledThink, true);
          const finalTc: ToolCallView = parseToolCalls(finalView.text, `call_${opts.id}`, true, opts.toolParamTypes);
          let reasoningTail: string = '';
          if (finalView.reasoning.length > sentReasoningLen) {
            reasoningTail = finalView.reasoning.substring(sentReasoningLen);
            sentReasoningLen = finalView.reasoning.length;
          }
          let contentTail: string = '';
          if (finalTc.content.length > sentLen) {
            contentTail = finalTc.content.substring(sentLen);
            sentLen = finalTc.content.length;
          }
          if (reasoningTail.length > 0 || contentTail.length > 0) {
            const tailDelta: DeltaBody = {};
            if (reasoningTail.length > 0) {
              tailDelta.reasoning_content = reasoningTail;
            }
            if (contentTail.length > 0) {
              tailDelta.content = contentTail;
            }
            const tailChoice: ChatChunkChoice = { index: 0, delta: tailDelta, finish_reason: null };
            const tailPayload: ChatChunkBody = {
              id: opts.id,
              object: 'chat.completion.chunk',
              created: created,
              model: model.name,
              choices: [tailChoice]
            };
            sendChunk(tailPayload);
          }
          while (sentToolCalls < finalTc.toolCalls.length) {
            const tcDelta: DeltaBody = { tool_calls: [finalTc.toolCalls[sentToolCalls]] };
            sentToolCalls++;
            const tcChoice: ChatChunkChoice = { index: 0, delta: tcDelta, finish_reason: null };
            const tcPayload: ChatChunkBody = {
              id: opts.id,
              object: 'chat.completion.chunk',
              created: created,
              model: model.name,
              choices: [tcChoice]
            };
            sendChunk(tcPayload);
          }
          const finalFinish: string = (sentToolCalls > 0 && finish === 'stop') ? 'tool_calls' : finish;
          const delta: DeltaBody = {};
          const choice: ChatChunkChoice = { index: 0, delta: delta, finish_reason: finalFinish };
          const payload: ChatChunkBody = {
            id: opts.id,
            object: 'chat.completion.chunk',
            created: created,
            model: model.name,
            choices: [choice]
          };
          sendChunk(payload);
        } else {
          if (rawFinal.length > sentLen) {
            const tail: string = rawFinal.substring(sentLen);
            sentLen = rawFinal.length;
            const tailChoice: CompletionChunkChoice = { index: 0, text: tail, finish_reason: null };
            const tailPayload: CompletionChunkBody = {
              id: opts.id,
              object: 'text_completion',
              created: created,
              model: model.name,
              choices: [tailChoice]
            };
            sendChunk(tailPayload);
          }
          const choice: CompletionChunkChoice = { index: 0, text: '', finish_reason: finish };
          const payload: CompletionChunkBody = {
            id: opts.id,
            object: 'text_completion',
            created: created,
            model: model.name,
            choices: [choice]
          };
          sendChunk(payload);
        }
        if (opts.includeUsage && usage !== undefined && finishReason !== 'canceled') {
          const summary: ChatChunkBody = {
            id: opts.id,
            object: opts.chat ? 'chat.completion.chunk' : 'text_completion',
            created: created,
            model: model.name,
            choices: [],
            usage: usage
          };
          enqueueSend(`data: ${JSON.stringify(summary)}\n\n`);
        }
        enqueueSend('data: [DONE]\n\n');
        finishAndClose();
        LogService.info(TAG, `流式完成：${tokens} tokens，${Date.now() - startMs} ms`);
      },
      onError: (message: string) => {
        if (finalized) {
          return;
        }
        finalized = true;
        if (!closed && !state.closed) {
          const info: ErrorInfo = { message: message, type: 'engine_error' };
          const body: ErrorBody = { error: info };
          enqueueSend(`data: ${JSON.stringify(body)}\n\n`);
          enqueueSend('data: [DONE]\n\n');
        }
        finishAndClose();
      }
    };
    state.activeHandlers = handlers;
    engineService.infer(request, handlers).catch((err: string) => {
      LogService.error(TAG, `推理失败：${err}`);
      handlers.onError(err);
    });
  }
}

export const httpServer: HttpServer = new HttpServer();
