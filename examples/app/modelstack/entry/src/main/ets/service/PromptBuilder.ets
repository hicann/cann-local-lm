/*
 * 本地模型管家 — 对话 prompt 构造（试跑页与 HTTP 服务共用）
 *
 * 规则与 service/HttpServer.ets 的 buildPrompt 同构（模板优先级一致）：
 *   1. Qwen4 官方协议（4 档 reasoning_effort: xhigh / high / low / off + preserve_thinking + KV 保活切档 + tools/tool_calls）
 *   2. `<|im_start|>`（通用 Qwen / MiniCPM ChatML 系，含 tools/tool_calls）
 *   3. `<|turn>`（Gemma 4 系）
 *   4. `<start_of_turn>`（Gemma 系）
 *   5. 退化为 `role: content` 纯文本
 *
 * 两处合并（单一实现）已记入 03-tasks.md T-47（v2.1），见 ADR-0008。
 */

import { ModelEntry } from '../model/Types';

/** Native NAPI 桥接约定的图片占位符（与 engine_bridge.cpp kImageSentinel 严格一致） */
export const IMAGE_PLACEHOLDER: string = '[[image]]';

/** OpenAI content 解析结果（文本 + 提取出的图片 URL 列表） */
export interface ExtractedContent {
  text: string;
  images: string[];
}

/** 对话消息（role 取 system / developer / user / assistant / tool） */
export interface PromptMessage {
  role: string;
  content: string;
  /** 可选附带图片（本地路径、file:// 或 data:image/...;base64,...） */
  images?: string[];
  reasoningContent?: string;
  reasoning?: string;
  toolCalls?: Object[] | null;
  toolCallId?: string;
  name?: string;
}

/** Qwen4 官方 4 档思维强度（严格对齐 checkpoint/encoding_qwen4.py） */
export type ReasoningEffort = 'xhigh' | 'high' | 'low' | 'off';

export const SUPPORTED_REASONING_EFFORTS: ReasoningEffort[] = ['xhigh', 'high', 'low', 'off'];
export const DEFAULT_REASONING_EFFORT: ReasoningEffort = 'high';

/** 可选思维链控制参数（严格对齐 Qwen4 encoding_qwen4.py + 多轮 KV 保活基线） */
export interface ThinkingOptions {
  enableThinking?: boolean | null;
  reasoningEffort?: string | null;
  preserveThinking?: boolean | null;
  /** 多轮会话锁定的 Position-0 基线强度（永不写入 'off'，避免切档击穿 KV Cache / 锁死思考） */
  baseReasoningEffort?: string | null;
}

/** 保留最近 N 条消息进入 prompt（避免无限增长） */
export const MAX_HISTORY: number = 12;

/** 判断 prompt 是否以未闭合思考标签结尾（覆盖 Qwen4 `<think>` 与 DeepSeek `<think>\n`） */
export function hasPrefilledThink(prompt: string): boolean {
  return prompt.endsWith('<think>') || prompt.endsWith('<think>\n');
}

function extractImageUrlFromPart(rec: Record<string, Object>): string {
  const imageUrlField: Object | undefined = rec['image_url'];
  if (typeof imageUrlField === 'string') {
    return (imageUrlField as string).trim();
  }
  if (imageUrlField !== undefined && imageUrlField !== null && typeof imageUrlField === 'object') {
    const nested: Record<string, Object> = imageUrlField as Record<string, Object>;
    const urlVal: Object | undefined = nested['url'];
    if (typeof urlVal === 'string') {
      return (urlVal as string).trim();
    }
  }
  const directUrl: Object | undefined = rec['url'];
  if (typeof directUrl === 'string') {
    return (directUrl as string).trim();
  }
  const directImage: Object | undefined = rec['image'];
  if (typeof directImage === 'string') {
    return (directImage as string).trim();
  }
  return '';
}

/**
 * 解析 OpenAI message.content（string / null / undefined / content-parts 数组）为文本与图片 URL 列表：
 *   - 文本分片（text / input_text）顺序拼接；
 *   - 图片分片（image_url / input_image / image）提取 url；includePlaceholders=true 时在原位写入 [[image]] 占位符；
 *   - image_url 缺失有效字符串 url 时抛出异常，供 HttpServer 返回 HTTP 400。
 */
export function extractMultimodalContent(
  raw: Object | undefined | null,
  includePlaceholders: boolean = true
): ExtractedContent {
  if (raw === undefined || raw === null) {
    return { text: '', images: [] };
  }
  if (typeof raw === 'string') {
    return { text: raw as string, images: [] };
  }
  if (Array.isArray(raw)) {
    const parts: Object[] = raw as Object[];
    let out: string = '';
    const images: string[] = [];
    for (const part of parts) {
      if (part === undefined || part === null) {
        continue;
      }
      if (typeof part === 'string') {
        out += part as string;
        continue;
      }
      if (typeof part === 'object') {
        const rec: Record<string, Object> = part as Record<string, Object>;
        const ptypeVal: Object | undefined = rec['type'];
        const ptype: string = typeof ptypeVal === 'string' ? ptypeVal as string : '';
        if (ptype === 'text' || ptype === 'input_text') {
          const textVal: Object | undefined = rec['text'];
          if (typeof textVal === 'string') {
            out += textVal as string;
          } else if (textVal !== undefined && textVal !== null) {
            throw new Error("text content part 'text' must be a string");
          }
        } else if (ptype === 'image_url' || ptype === 'input_image' || ptype === 'image') {
          const url: string = extractImageUrlFromPart(rec);
          if (url.length === 0) {
            throw new Error("image_url content part must contain a non-empty string 'url'");
          }
          images.push(url);
          if (includePlaceholders) {
            out += IMAGE_PLACEHOLDER;
          }
        }
      }
    }
    return { text: out, images: images };
  }
  if (typeof raw === 'number' || typeof raw === 'boolean') {
    return { text: `${raw}`, images: [] };
  }
  try {
    return { text: JSON.stringify(raw), images: [] };
  } catch (err) {
    return { text: '', images: [] };
  }
}

function countMarker(text: string, marker: string): number {
  if (marker.length === 0) {
    return 0;
  }
  let count: number = 0;
  let cursor: number = 0;
  let found: number = text.indexOf(marker, cursor);
  while (found >= 0) {
    count++;
    cursor = found + marker.length;
    found = text.indexOf(marker, cursor);
  }
  return count;
}

/** 为携带图片的消息补齐/归一化 [[image]] 占位符（保持与 engine_bridge.cpp kImageSentinel 一致） */
export function buildMultimodalTextWithPlaceholders(text: string, images: string[] | undefined): string {
  if (images === undefined || images.length === 0) {
    return text;
  }
  const needed: number = images.length;
  if (countMarker(text, IMAGE_PLACEHOLDER) === needed) {
    return text;
  }
  if (countMarker(text, '<image>') === needed) {
    return text.split('<image>').join(IMAGE_PLACEHOLDER);
  }
  let prefix: string = '';
  for (let i = 0; i < needed; i++) {
    prefix += IMAGE_PLACEHOLDER;
  }
  return prefix + text;
}

function renderMessageContent(message: PromptMessage): string {
  const rawContent: Object | undefined | null = message.content as Object | undefined | null;
  if (message.images !== undefined && message.images.length > 0) {
    const baseText: string = Array.isArray(rawContent)
      ? extractMultimodalContent(rawContent, true).text
      : normalizeMessageContent(rawContent);
    return buildMultimodalTextWithPlaceholders(baseText, message.images);
  }
  if (Array.isArray(rawContent)) {
    return extractMultimodalContent(rawContent, true).text;
  }
  return normalizeMessageContent(rawContent);
}

/** 将 OpenAI content（string / null / undefined / content-parts 数组）归一化为纯文本 */
export function normalizeMessageContent(raw: Object | undefined | null): string {
  if (raw === undefined || raw === null) {
    return '';
  }
  if (typeof raw === 'string') {
    return raw as string;
  }
  if (Array.isArray(raw)) {
    const parts: Object[] = raw as Object[];
    let out: string = '';
    for (const part of parts) {
      if (part === undefined || part === null) {
        continue;
      }
      if (typeof part === 'string') {
        out += part as string;
        continue;
      }
      if (typeof part === 'object') {
        const rec: Record<string, Object> = part as Record<string, Object>;
        const ptype: Object | undefined = rec['type'];
        if (ptype === 'text' || ptype === 'input_text') {
          const textVal: Object | undefined = rec['text'];
          if (typeof textVal === 'string') {
            out += textVal as string;
          }
        }
      }
    }
    return out;
  }
  if (typeof raw === 'number' || typeof raw === 'boolean') {
    return `${raw}`;
  }
  try {
    return JSON.stringify(raw);
  } catch (err) {
    return '';
  }
}

function isSupportedEffort(value: string): boolean {
  return value === 'xhigh' || value === 'high' || value === 'low' || value === 'off';
}

/**
 * 严格对齐 Qwen4 `Qwen4ChatEncoder.normalize_thinking_controls`：
 *   - null 与 undefined 等价处理
 *   - (undefined|null, undefined|null) -> 'high'
 *   - (false, undefined|null|'off') -> 'off'
 *   - (true, undefined|null) -> 'high'
 *   - (false, 'low'|'high'|'xhigh') 或 (true, 'off') -> 抛出冲突异常
 */
export function normalizeThinkingControls(
  enableThinking?: boolean | null,
  reasoningEffort?: string | null
): ReasoningEffort {
  const hasEnable: boolean = enableThinking !== undefined && enableThinking !== null;
  const hasEffort: boolean = reasoningEffort !== undefined && reasoningEffort !== null;
  if (hasEnable && typeof enableThinking !== 'boolean') {
    throw new Error(
      `unsupported enable_thinking value: ${String(enableThinking)}, expected true, false, or null`
    );
  }
  if (hasEffort && (typeof reasoningEffort !== 'string' || !isSupportedEffort(reasoningEffort))) {
    throw new Error(
      `unsupported reasoning_effort value: ${String(reasoningEffort)}, expected one of xhigh, high, low, off`
    );
  }
  if (!hasEnable) {
    if (!hasEffort) {
      return DEFAULT_REASONING_EFFORT;
    }
    return reasoningEffort as ReasoningEffort;
  }
  if (enableThinking === false) {
    if (!hasEffort || reasoningEffort === 'off') {
      return 'off';
    }
    throw new Error(
      `conflict thinking settings: enable_thinking=false reasoning_effort=${reasoningEffort}`
    );
  }
  if (!hasEffort) {
    return DEFAULT_REASONING_EFFORT;
  }
  if (reasoningEffort === 'off') {
    throw new Error('conflict thinking settings: enable_thinking=true reasoning_effort=off');
  }
  return reasoningEffort as ReasoningEffort;
}

/** 判断当前请求是否应按 Qwen4 官方思维强度协议构造 prompt（先判模型身份，绝不劫持非 Qwen4 模型） */
export function isQwen4PromptTarget(model: ModelEntry | null, thinking?: ThinkingOptions): boolean {
  if (model !== null) {
    const name: string = model.name !== undefined && model.name !== null ? model.name.toLowerCase() : '';
    const enName: string = model.enName !== undefined && model.enName !== null ? model.enName.toLowerCase() : '';
    const template: string = model.chatTemplate !== undefined && model.chatTemplate !== null
      ? model.chatTemplate : '';
    if (template.indexOf('Reasoning effort is set to ') >= 0) {
      return true;
    }
    return name.indexOf('qwen4') >= 0 || name.indexOf('qwen-4') >= 0 || name.indexOf('qwen_4') >= 0 ||
      enName.indexOf('qwen4') >= 0 || enName.indexOf('qwen-4') >= 0 || enName.indexOf('qwen_4') >= 0;
  }
  if (thinking !== undefined &&
    ((thinking.reasoningEffort !== undefined && thinking.reasoningEffort !== null) ||
      (thinking.enableThinking !== undefined && thinking.enableThinking !== null))) {
    return true;
  }
  return false;
}

interface ParsedToolChoice {
  mode: string;
  forcedName: string;
}

function parseToolChoice(raw: Object | undefined | null): ParsedToolChoice {
  if (raw === undefined || raw === null) {
    return { mode: 'auto', forcedName: '' };
  }
  if (typeof raw === 'string') {
    const v: string = raw as string;
    if (v === 'auto' || v === 'none' || v === 'required') {
      return { mode: v, forcedName: '' };
    }
    throw new Error(`unsupported tool_choice value: '${v}' (expected auto, none, required, or function object)`);
  }
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    const rec: Record<string, Object> = raw as Record<string, Object>;
    const fnObj: Object | undefined = rec['function'];
    if (rec['type'] === 'function' && fnObj !== undefined && fnObj !== null && typeof fnObj === 'object') {
      const fnRec: Record<string, Object> = fnObj as Record<string, Object>;
      const nameObj: Object | undefined = fnRec['name'];
      if (typeof nameObj === 'string' && (nameObj as string).trim().length > 0) {
        return { mode: 'function', forcedName: (nameObj as string).trim() };
      }
    }
    throw new Error("unsupported tool_choice object: expected {type:'function', function:{name}}");
  }
  throw new Error('unsupported tool_choice type');
}

interface NormalizedToolSpec {
  type: string;
  function: Object;
}

function normalizeTools(raw: Object | undefined | null): Object[] {
  if (raw === undefined || raw === null) {
    return [];
  }
  if (!Array.isArray(raw)) {
    throw new Error("field 'tools' must be an array");
  }
  const items: Object[] = raw as Object[];
  const out: Object[] = [];
  for (const item of items) {
    if (item === undefined || item === null || typeof item !== 'object' || Array.isArray(item)) {
      throw new Error('unsupported tool spec: expected object');
    }
    const rec: Record<string, Object> = item as Record<string, Object>;
    if (rec['type'] === 'function' && rec['function'] !== undefined) {
      out.push(item);
    } else if (rec['function'] !== undefined) {
      const wrapped: NormalizedToolSpec = { type: 'function', function: rec['function'] };
      out.push(wrapped as Object);
    } else {
      const wrapped: NormalizedToolSpec = { type: 'function', function: item };
      out.push(wrapped as Object);
    }
  }
  return out;
}

/**
 * 稳定 JSON 序列化：递归按字典序排列对象键，数组保持原序。
 * 目的：同一份工具定义在不同请求间产出字节级一致的 prompt 前缀，
 * 让引擎的 LCP prefix cache 能命中（首 token 失配即清账）。
 */
function stableStringify(value: Object): string {
  if (Array.isArray(value)) {
    const items: string[] = [];
    for (const item of value as Object[]) {
      items.push(stableStringify(item));
    }
    return `[${items.join(',')}]`;
  }
  const kind: string = typeof value;
  if (kind === 'string' || kind === 'number' || kind === 'boolean') {
    return JSON.stringify(value);
  }
  if (kind === 'object' && value !== null) {
    const rec: Record<string, Object> = value as Record<string, Object>;
    const keys: string[] = Object.keys(rec).sort();
    const parts: string[] = [];
    for (const key of keys) {
      parts.push(`${JSON.stringify(key)}:${stableStringify(rec[key])}`);
    }
    return `{${parts.join(',')}}`;
  }
  return 'null';
}

/** 工具排序键：优先 function.name；取不到时退化为整条工具的稳定序列化 */
function stableToolKey(tool: Object): string {
  const rec: Record<string, Object> = tool as Record<string, Object>;
  const fn: Object | undefined = rec['function'] as Object | undefined;
  if (fn !== undefined && fn !== null && typeof fn === 'object') {
    const fnRec: Record<string, Object> = fn as Record<string, Object>;
    const name: Object | undefined = fnRec['name'] as Object | undefined;
    if (typeof name === 'string') {
      return name as string;
    }
  }
  return stableStringify(tool);
}

function renderToolsBlock(toolsNorm: Object[], choice: ParsedToolChoice): string {
  let out: string = '\n\n# Tools\n\n' +
    'You may call one or more functions to assist with the user query.\n\n' +
    'You are provided with function signatures within <tools></tools> XML tags:\n' +
    '<tools>\n';
  // 排序工具 + 稳定键序：消除客户端每次重发工具清单时的顺序/键序抖动，保住 prompt 前缀
  const ordered: Object[] = toolsNorm.slice();
  ordered.sort((a: Object, b: Object) => {
    const ka: string = stableToolKey(a);
    const kb: string = stableToolKey(b);
    return ka < kb ? -1 : (ka > kb ? 1 : 0);
  });
  for (const tool of ordered) {
    out += `${stableStringify(tool)}\n`;
  }
  out += '</tools>\n\nIf you choose to call a function, use exactly this format:\n' +
    '<tool_call>\n' +
    '<function={function-name}>\n' +
    '<parameter={parameter-name}>\n' +
    '{parameter-value}\n' +
    '</parameter>\n' +
    '</function>\n' +
    '</tool_call>';
  if (choice.mode === 'required') {
    out += '\n\nYou MUST call at least one of the provided functions.';
  } else if (choice.mode === 'function' && choice.forcedName.length > 0) {
    out += `\n\nYou MUST call the function '${choice.forcedName}'.`;
  }
  return out;
}

function renderQwen4ToolCalls(toolCalls: Object[] | undefined | null): string {
  if (toolCalls === undefined || toolCalls === null) {
    return '';
  }
  if (!Array.isArray(toolCalls)) {
    throw new Error("assistant 'tool_calls' must be an array");
  }
  let out: string = '';
  for (const tc of toolCalls) {
    if (tc === undefined || tc === null || typeof tc !== 'object' || Array.isArray(tc)) {
      throw new Error('tool_call entry must be an object');
    }
    const tcRec: Record<string, Object> = tc as Record<string, Object>;
    const fnObj: Object = (tcRec['function'] !== undefined && tcRec['function'] !== null &&
      typeof tcRec['function'] === 'object') ? tcRec['function'] : tc;
    const fnRec: Record<string, Object> = fnObj as Record<string, Object>;
    const nameObj: Object | undefined = fnRec['name'];
    if (typeof nameObj !== 'string' || (nameObj as string).length === 0) {
      throw new Error("tool_call missing string 'name'");
    }
    const fname: string = nameObj as string;
    const rawArgs: Object | undefined = fnRec['arguments'];
    let argsRec: Record<string, Object> = {};
    if (rawArgs === undefined || rawArgs === null) {
      argsRec = {};
    } else if (typeof rawArgs === 'string') {
      const trimmed: string = (rawArgs as string).trim();
      if (trimmed.length > 0) {
        let parsed: Object;
        try {
          parsed = JSON.parse(trimmed) as Object;
        } catch (err) {
          throw new Error('tool arguments not valid JSON');
        }
        if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new Error('tool arguments JSON must be an object');
        }
        argsRec = parsed as Record<string, Object>;
      }
    } else if (typeof rawArgs === 'object' && !Array.isArray(rawArgs)) {
      argsRec = rawArgs as Record<string, Object>;
    } else {
      throw new Error('unsupported tool arguments type');
    }
    out += `<tool_call>\n<function=${fname}>\n`;
    const keys: string[] = Object.keys(argsRec);
    for (const k of keys) {
      const val: Object | undefined = argsRec[k];
      const valStr: string = typeof val === 'string' ? (val as string) : JSON.stringify(val);
      out += `<parameter=${k}>\n${valStr}\n</parameter>\n`;
    }
    out += '</function>\n</tool_call>';
  }
  return out;
}

interface AssistantParts {
  reasoning: string;
  content: string;
}

function splitAssistantParts(message: PromptMessage): AssistantParts {
  const rawRC: Object | undefined | null = message.reasoningContent as Object | undefined | null;
  const rawR: Object | undefined | null = message.reasoning as Object | undefined | null;
  const hasRC: boolean = rawRC !== undefined && rawRC !== null;
  const hasR: boolean = rawR !== undefined && rawR !== null;
  const contentStr: string = normalizeMessageContent(message.content as Object | undefined | null);
  if (hasRC || hasR) {
    const rText: string = hasRC ? normalizeMessageContent(rawRC) : normalizeMessageContent(rawR);
    return { reasoning: rText.trim(), content: contentStr.trim() };
  }
  const trimmedStart: string = contentStr.trimStart();
  if (trimmedStart.startsWith('<think>')) {
    const closeIdx: number = trimmedStart.indexOf('</think>', 7);
    if (closeIdx >= 0) {
      return {
        reasoning: trimmedStart.substring(7, closeIdx).trim(),
        content: trimmedStart.substring(closeIdx + 8).trim()
      };
    }
    // 历史 assistant 含未闭合 <think>...：归入 reasoning 正常闭合，避免拼出 <think></think><think>...
    return {
      reasoning: trimmedStart.substring(7).trim(),
      content: ''
    };
  }
  return { reasoning: '', content: contentStr.trim() };
}

function buildQwen4ChatPrompt(
  messages: PromptMessage[],
  thinking?: ThinkingOptions,
  tools?: Object[] | null,
  toolChoice?: Object | null
): string {
  const effort: ReasoningEffort = normalizeThinkingControls(
    thinking !== undefined ? thinking.enableThinking : undefined,
    thinking !== undefined ? thinking.reasoningEffort : undefined
  );
  let preserveThinking: boolean = true;
  if (thinking !== undefined && thinking.preserveThinking !== undefined && thinking.preserveThinking !== null) {
    if (typeof thinking.preserveThinking !== 'boolean') {
      throw new Error(
        `unsupported preserve_thinking value: ${String(thinking.preserveThinking)}, expected true, false, or null`
      );
    }
    preserveThinking = thinking.preserveThinking;
  }

  let pos0Effort: ReasoningEffort = effort;
  let hasBaseEffort: boolean = false;
  if (thinking !== undefined && thinking.baseReasoningEffort !== undefined && thinking.baseReasoningEffort !== null) {
    const rawBase: string = thinking.baseReasoningEffort;
    if (typeof rawBase !== 'string' || !isSupportedEffort(rawBase)) {
      throw new Error(
        `unsupported base_reasoning_effort value: ${String(rawBase)}, expected one of xhigh, high, low, off`
      );
    }
    // Position 0 永不写入 'off'，防止锁死后续轮次思考能力并保持 KV Cache 前缀命中
    pos0Effort = rawBase === 'off' ? DEFAULT_REASONING_EFFORT : (rawBase as ReasoningEffort);
    hasBaseEffort = true;
  }

  const choice: ParsedToolChoice = parseToolChoice(toolChoice);
  const toolsNorm: Object[] = choice.mode === 'none' ? [] : normalizeTools(tools as Object | undefined | null);

  let lastUserIdx: number = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'user') {
      lastUserIdx = i;
      break;
    }
  }

  let leadingSystem: string = `Reasoning effort is set to ${pos0Effort}.`;
  if (toolsNorm.length > 0) {
    leadingSystem += renderToolsBlock(toolsNorm, choice);
  }
  let out: string = `<|im_start|>system\n${leadingSystem}<|im_end|>\n`;
  for (let i = 0; i < messages.length; i++) {
    const message: PromptMessage = messages[i];
    const role: string = message.role === 'developer' ? 'system' : message.role;
    const textContent: string = renderMessageContent(message);
    if (role === 'system' || role === 'user') {
      out += `<|im_start|>${role}\n${textContent}<|im_end|>\n`;
    } else if (role === 'tool') {
      out += `<|im_start|>tool\n${textContent}\n<|im_end|>\n`;
    } else if (role === 'assistant') {
      const parts: AssistantParts = splitAssistantParts(message);
      const reasoning: string = (!preserveThinking && i < lastUserIdx) ? '' : parts.reasoning;
      const tcStr: string = renderQwen4ToolCalls(message.toolCalls);
      out += `<|im_start|>assistant\n<think>${reasoning}</think>${parts.content}${tcStr}<|im_end|>\n`;
    } else {
      out += `<|im_start|>${role}\n${textContent}<|im_end|>\n`;
    }
  }
  if (hasBaseEffort && effort !== 'off' && effort !== pos0Effort) {
    out += `<|im_start|>system\nReasoning effort is set to ${effort}.<|im_end|>\n`;
  }
  // 自适应模式（xhigh/high/low）预填 <think>（不带换行）；off 档预填闭合空块 <think></think>
  out += effort === 'off' ? '<|im_start|>assistant\n<think></think>' : '<|im_start|>assistant\n<think>';
  return out;
}

export function buildChatPrompt(
  model: ModelEntry | null,
  messages: PromptMessage[],
  maxHistory: number = 0,
  thinking?: ThinkingOptions,
  tools?: Object[] | null,
  toolChoice?: Object | null
): string {
  const name: string = model !== null && model.name !== undefined && model.name !== null
    ? model.name.toLowerCase() : '';
  const template: string = model !== null && model.chatTemplate !== undefined && model.chatTemplate !== null
    ? model.chatTemplate : '';
  const recent: PromptMessage[] = maxHistory > 0 ? trimHistory(messages, maxHistory) : messages;

  if (isQwen4PromptTarget(model, thinking)) {
    return buildQwen4ChatPrompt(recent, thinking, tools, toolChoice);
  }

  const choice: ParsedToolChoice = parseToolChoice(toolChoice);
  const toolsNorm: Object[] = choice.mode === 'none' ? [] : normalizeTools(tools as Object | undefined | null);

  if (template.indexOf('<|im_start|>') >= 0 ||
    (template.length === 0 && (name.indexOf('qwen') >= 0 || name.indexOf('minicpm') >= 0))) {
    let out: string = '';
    if (toolsNorm.length > 0) {
      out += `<|im_start|>system\n${renderToolsBlock(toolsNorm, choice).trimStart()}<|im_end|>\n`;
    }
    for (const message of recent) {
      const role: string = message.role === 'developer' ? 'system' : message.role;
      const content: string = renderMessageContent(message);
      if (role === 'assistant') {
        const tcStr: string = renderQwen4ToolCalls(message.toolCalls);
        out += `<|im_start|>assistant\n${content}${tcStr}<|im_end|>\n`;
      } else if (role === 'tool') {
        out += `<|im_start|>tool\n${content}\n<|im_end|>\n`;
      } else {
        out += `<|im_start|>${role}\n${content}<|im_end|>\n`;
      }
    }
    out += '<|im_start|>assistant\n';
    return out;
  }
  if (template.indexOf('<｜User｜>') >= 0 || (template.length === 0 && name.indexOf('deepseek') >= 0)) {
    let system = '';
    let out = '<｜begin▁of▁sentence｜>';
    for (const message of recent) {
      if (message.role === 'system' || message.role === 'developer') {
        system = normalizeMessageContent(message.content as Object | undefined | null);
      }
    }
    if (toolsNorm.length > 0) {
      system += renderToolsBlock(toolsNorm, choice);
    }
    out += system;
    for (const message of recent) {
      const content: string = normalizeMessageContent(message.content as Object | undefined | null);
      if (message.role === 'user') {
        out += `<｜User｜>${content}`;
      } else if (message.role === 'assistant') {
        const tcStr: string = renderQwen4ToolCalls(message.toolCalls);
        out += `<｜Assistant｜>${content}${tcStr}<｜end▁of▁sentence｜>`;
      }
    }
    const wantsThink: boolean = template.length === 0 || template.indexOf('<think>') >= 0;
    out += wantsThink ? '<｜Assistant｜><think>\n' : '<｜Assistant｜>';
    return out;
  }
  if (template.indexOf('<|turn>') >= 0 || (template.length === 0 && name.indexOf('gemma-4') >= 0)) {
    let out: string = '<bos>';
    for (const message of recent) {
      const role: string = message.role === 'assistant' ? 'model' : message.role;
      const content: string = renderMessageContent(message);
      out += `<|turn>${role}\n${content}<turn|>\n`;
    }
    out += '<|turn>model\n';
    return out;
  }
  if (template.indexOf('<start_of_turn>') >= 0 || (template.length === 0 && name.indexOf('gemma') >= 0)) {
    let out: string = '';
    for (const message of recent) {
      const role: string = message.role === 'assistant' ? 'model' : 'user';
      const content: string = renderMessageContent(message);
      out += `<start_of_turn>${role}\n${content}<end_of_turn>\n`;
    }
    out += '<start_of_turn>model\n';
    return out;
  }
  let out: string = '';
  for (const message of recent) {
    const content: string = renderMessageContent(message);
    out += `${message.role}: ${content}\n`;
  }
  out += 'assistant: ';
  return out;
}

/** 取最近 max 条（保留开头的 system/developer 指令，且裁剪后不以孤儿 assistant 开头） */
export function trimHistory(messages: PromptMessage[], max: number): PromptMessage[] {
  if (max <= 0 || messages.length <= max) {
    return messages;
  }
  let prefixEnd: number = 0;
  while (prefixEnd < messages.length &&
    (messages[prefixEnd].role === 'system' || messages[prefixEnd].role === 'developer')) {
    prefixEnd++;
  }
  const out: PromptMessage[] = [];
  const tailBudget: number = max - prefixEnd;
  if (tailBudget <= 0) {
    // 极端情况：system/developer 消息数已 >= max；尽量保留最后一条非 system 消息
    if (prefixEnd < messages.length && max >= 2) {
      for (let i = 0; i < max - 1; i++) {
        out.push(messages[i]);
      }
      out.push(messages[messages.length - 1]);
      return out;
    }
    const start: number = messages.length - max;
    for (let i = start; i < messages.length; i++) {
      out.push(messages[i]);
    }
    return out;
  }
  for (let i = 0; i < prefixEnd; i++) {
    out.push(messages[i]);
  }
  let tailStart: number = messages.length - tailBudget;
  if (tailStart < prefixEnd) {
    tailStart = prefixEnd;
  }
  while (tailStart < messages.length - 1 &&
    (messages[tailStart].role === 'assistant' || messages[tailStart].role === 'tool')) {
    tailStart++;
  }
  for (let i = tailStart; i < messages.length; i++) {
    out.push(messages[i]);
  }
  return out;
}
