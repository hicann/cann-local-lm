/*
 * infiniLLM推理器 — 对话测试会话（应用级单例）
 *
 * 页面只订阅快照；切页不丢消息/草稿/进行中的生成。进程重启后清空（不持久化）。
 *
 * 性能指标：
 *   - TTFT（首字耗时） = 首个 token 到达时间 − 发送时间（包含排队/预填充）
 *   - 总耗时 = 完成时间 − 发送时间
 *   - TPS = 生成 tokens ÷（总耗时 − 首字耗时），即首字后的生成速度
 *   - 无可计算数据（停止/错误/无 tokens）时 TPS 为 0，UI 显示「—」，不猜测
 */

import { appService } from './AppService';
import { MIN_MAX_TOKENS } from '../model/Constants';
import { engineService } from './EngineService';
import { explainError, ErrorExplanation } from './ErrorCatalog';
import { LogService } from './LogService';
import {
  buildChatPrompt,
  hasPrefilledThink,
  MAX_HISTORY,
  PromptMessage,
  trimHistory
} from './PromptBuilder';
import { cleanFinalAnswer, parseThinkStream, ThinkView } from '../model/ThinkParser';
import { GenerationDefaults, InferenceHandlers, InferenceMessage, InferenceRequest, ModelEntry } from '../model/Types';

const TAG: string = 'ChatSession';
const STOPPED_PLACEHOLDER: string = '（已停止生成）';

export interface ChatItem {
  id: number;
  /** user | assistant */
  role: string;
  content: string;
  /** 用户消息附带的本地图片路径列表（可选） */
  images?: string[];
  /** 思考段内容（多轮 preserve_thinking 透传给 PromptBuilder；无思考为空串） */
  reasoningContent: string;
  /** 生成该条回复的模型名（user 项为空串；多模型时用于区分每条回复） */
  modelName: string;
  tokens: number;
  durationMs: number;
  ttftMs: number;
  /** 首字后的生成速度（tokens/s）；无效时为 0 */
  tps: number;
  /** 用户主动停止 */
  stopped: boolean;
  /** 失败时的原始错误（仅用于“查看详情”和重试判定）；无错误为空串 */
  error: string;
  errorTitle: string;
  errorAdvice: string;
}

/** 计算生成 TPS：多于 1 token 时用 (tokens - 1) / 首字后耗时，单 token 回落总耗时，避免 1 token 虚高 */
export function computeTps(tokens: number, durationMs: number, postFirstTokenMs: number): number {
  if (tokens <= 0) {
    return 0;
  }
  if (tokens > 1 && postFirstTokenMs > 0) {
    return ((tokens - 1) * 1000) / postFirstTokenMs;
  }
  if (durationMs > 0) {
    return (tokens * 1000) / durationMs;
  }
  return 0;
}

/** 去除被停止消息的 UI 占位提示，避免把「（已停止生成）」喂给下一轮 LLM */
export function stripStoppedPlaceholder(content: string): string {
  const trimmed: string = content.trim();
  if (trimmed === STOPPED_PLACEHOLDER) {
    return '';
  }
  const suffix: string = `\n\n${STOPPED_PLACEHOLDER}`;
  if (trimmed.endsWith(suffix)) {
    return trimmed.substring(0, trimmed.length - suffix.length).trim();
  }
  return trimmed;
}

/** 构建发往 LLM 的历史消息（过滤错误、空停止占位符，并透传 reasoningContent） */
export function buildChatHistoryMessages(items: ChatItem[]): PromptMessage[] {
  const out: PromptMessage[] = [];
  for (const item of items) {
    if (item.error.length > 0) {
      continue;
    }
    if (item.stopped) {
      const cleaned: string = stripStoppedPlaceholder(item.content);
      if (cleaned.length === 0) {
        continue;
      }
      const msg: PromptMessage = { role: item.role, content: cleaned };
      if (item.reasoningContent.length > 0) {
        msg.reasoningContent = item.reasoningContent;
      }
      out.push(msg);
      continue;
    }
    if (item.role === 'assistant' && item.content.length === 0 && item.reasoningContent.length === 0) {
      continue;
    }
    const msg: PromptMessage = { role: item.role, content: item.content };
    if (item.images !== undefined && item.images.length > 0) {
      msg.images = item.images.slice();
    }
    if (item.reasoningContent.length > 0) {
      msg.reasoningContent = item.reasoningContent;
    }
    out.push(msg);
  }
  return out;
}

export type ChatListener = () => void;

/** 发送结果：空串 = 已开始/无需处理；CHAT_NO_MODEL = 当前未加载模型；CHAT_NO_VISION = 当前模型不支持图片 */
export const CHAT_NO_MODEL: string = 'NO_MODEL';
export const CHAT_NO_VISION: string = 'NO_VISION';
export const MAX_ATTACHED_IMAGES: number = 4;

class ChatSessionClass {
  items: ChatItem[] = [];
  streaming: string = '';
  generating: boolean = false;
  elapsedText: string = '';
  /** 输入框草稿（切页也不丢） */
  input: string = '';
  /** 待发送的图片路径列表（切页也不丢） */
  pendingImages: string[] = [];
  /** 生成开始时间（页面计时用） */
  startMs: number = 0;
  /** 用户为本次会话选择的对话模型 id；空串表示跟随默认模型 */
  modelId: string = '';

  private listeners: ChatListener[] = [];
  private seq: number = 1;
  /** 当前这轮生成的编号：清空/停止后，旧回调据此丢弃，避免残留气泡 */
  private genSeq: number = 0;
  /** 当前这轮请求的 handlers 引用：只取消自己的请求，避免误伤 HTTP/其他调用 */
  private activeHandlers: InferenceHandlers | null = null;
  /** 当前轮原始输出（含 <think> 思考段）；streaming 只保存面向用户的可见回答 */
  private rawStream: string = '';

  subscribe(listener: ChatListener): void {
    this.listeners.push(listener);
  }

  unsubscribe(listener: ChatListener): void {
    const index: number = this.listeners.indexOf(listener);
    if (index >= 0) {
      this.listeners.splice(index, 1);
    }
  }

  private notify(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  setInput(value: string): void {
    if (this.input === value) {
      return;
    }
    this.input = value;
  }

  /** 当前对话模型是否具备视觉能力（原生 Qwen4 / V4.7 或 CLI 代理 vision:true） */
  currentModelHasVision(): boolean {
    const model: ModelEntry | null = this.currentModel();
    if (model === null) {
      return false;
    }
    return model.hasVision === true || engineService.supportsVision(model.id);
  }

  private warmPendingImages(): void {
    const model = this.currentModel();
    if (model !== null) {
      engineService.prefetchVision(model.id, this.pendingImages.slice());
    }
  }

  addPendingImages(paths: string[]): void {
    let changed: boolean = false;
    for (const raw of paths) {
      if (this.pendingImages.length >= MAX_ATTACHED_IMAGES) {
        break;
      }
      const p: string = raw.trim();
      if (p.length > 0 && this.pendingImages.indexOf(p) < 0) {
        this.pendingImages.push(p);
        changed = true;
      }
    }
    if (changed) {
      this.notify();
      this.warmPendingImages();
    }
  }

  removePendingImage(index: number): void {
    if (index < 0 || index >= this.pendingImages.length) {
      return;
    }
    this.pendingImages.splice(index, 1);
    this.notify();
    this.warmPendingImages();
  }

  clearPendingImages(): void {
    if (this.pendingImages.length === 0) {
      return;
    }
    this.pendingImages = [];
    this.notify();
    this.warmPendingImages();
  }

  /**
   * 解析本次对话使用的模型：
   *   - 已选中的模型仍在运行 → 使用它；
   *   - 选中模型已被停止 → 清空选择并回落到默认模型（appService.defaultModel / 首个已加载模型）；
   *   - 没有已加载模型 → null。
   */
  currentModel(): ModelEntry | null {
    const loaded: ModelEntry[] = appService.loadedModels();
    if (loaded.length === 0) {
      this.modelId = '';
      return null;
    }
    if (this.modelId.length > 0) {
      for (const entry of loaded) {
        if (entry.id === this.modelId) {
          return entry;
        }
      }
      this.modelId = '';
    }
    return loaded[0];
  }

  /** 切换本次会话的对话模型（必须是已加载模型；生成中不允许切换） */
  setModel(modelId: string): boolean {
    if (this.generating) {
      return false;
    }
    let found: ModelEntry | null = null;
    for (const entry of appService.loadedModels()) {
      if (entry.id === modelId) {
        found = entry;
        break;
      }
    }
    if (found === null) {
      return false;
    }
    this.modelId = modelId;
    if (!(found.hasVision === true || engineService.supportsVision(found.id))) {
      this.pendingImages = [];
    }
    this.notify();
    return true;
  }

  /** 当前轮已用毫秒（仅生成中有效） */
  elapsedMs(): number {
    return this.generating && this.startMs > 0 ? Date.now() - this.startMs : 0;
  }

  private defaultsFor(model: ModelEntry | null): GenerationDefaults {
    // 模型配置里的 maxGenTokens 常偏小（MiniCPM4.7 为 128）；对话场景至少给 MIN_MAX_TOKENS，
    // 让思考模型有机会完成思考并给出最终回答。其余参数沿用模型/应用默认值。
    let base: GenerationDefaults;
    if (model !== null && model.hasModelDefaults) {
      base = {
        temperature: model.temperature,
        topK: model.topK,
        topP: model.topP,
        maxTokens: model.maxTokens,
        repetitionPenalty: model.repetitionPenalty
      };
    } else {
      const settingsDefaults: GenerationDefaults = appService.getSettings().defaults;
      base = {
        temperature: settingsDefaults.temperature,
        topK: settingsDefaults.topK,
        topP: settingsDefaults.topP,
        maxTokens: settingsDefaults.maxTokens,
        repetitionPenalty: settingsDefaults.repetitionPenalty
      };
    }
    return {
      temperature: base.temperature,
      topK: base.topK,
      topP: base.topP,
      maxTokens: base.maxTokens < MIN_MAX_TOKENS ? MIN_MAX_TOKENS : base.maxTokens,
      repetitionPenalty: base.repetitionPenalty
    };
  }

  private history(): PromptMessage[] {
    return buildChatHistoryMessages(this.items);
  }

  private finishCanceled(modelName: string, firstTokenMs: number): void {
    const doneMs: number = Date.now();
    const duration: number = doneMs - this.startMs;
    const ttft: number = firstTokenMs > 0 ? firstTokenMs - this.startMs : 0;
    // 只取已闭合的可见 streaming 文本，绝不把截断的未闭合 <think> 泄露到可见气泡
    const partial: string = this.streaming.trim();
    this.items.push({
      id: this.great(),
      role: 'assistant',
      content: partial.length > 0 ? `${partial}\n\n${STOPPED_PLACEHOLDER}` : STOPPED_PLACEHOLDER,
      reasoningContent: '',
      modelName: modelName,
      tokens: 0,
      durationMs: duration,
      ttftMs: ttft,
      tps: 0,
      stopped: true,
      error: '',
      errorTitle: '',
      errorAdvice: ''
    });
    this.streaming = '';
    this.rawStream = '';
    this.generating = false;
    this.elapsedText = '';
    this.activeHandlers = null;
    this.notify();
  }

  private great(): number {
    return this.seq++;
  }

  /** 发送一条用户消息（可选附带图片）；返回空串表示已开始，CHAT_NO_MODEL / CHAT_NO_VISION 表示拦截 */
  send(text: string, extraImages?: string[]): string {
    const question: string = text.trim();
    const rawImages: string[] = extraImages !== undefined ? extraImages : this.pendingImages;
    const attachedImages: string[] = [];
    for (const img of rawImages) {
      const trimmed: string = img.trim();
      if (trimmed.length > 0) {
        attachedImages.push(trimmed);
      }
    }
    if ((question.length === 0 && attachedImages.length === 0) || this.generating) {
      return '';
    }
    const model: ModelEntry | null = this.currentModel();
    if (model === null) {
      return CHAT_NO_MODEL;
    }
    if (attachedImages.length > 0 && !this.currentModelHasVision()) {
      return CHAT_NO_VISION;
    }
    const modelName: string = model.name;

    this.input = '';
    this.pendingImages = [];
    const gen: number = ++this.genSeq;
    const userItem: ChatItem = {
      id: this.great(),
      role: 'user',
      content: question,
      reasoningContent: '',
      modelName: '',
      tokens: 0,
      durationMs: 0,
      ttftMs: 0,
      tps: 0,
      stopped: false,
      error: '',
      errorTitle: '',
      errorAdvice: ''
    };
    if (attachedImages.length > 0) {
      userItem.images = attachedImages;
    }
    this.items.push(userItem);
    const recent: PromptMessage[] = trimHistory(this.history(), MAX_HISTORY);
    const prompt: string = buildChatPrompt(model, recent, 0);
    const prefilledThink: boolean = hasPrefilledThink(prompt);
    const allImages: string[] = [];
    const infMessages: InferenceMessage[] = [];
    for (const m of recent) {
      const infMsg: InferenceMessage = {
        role: m.role,
        content: m.content
      };
      if (m.images !== undefined && m.images.length > 0) {
        infMsg.images = m.images.slice();
        for (const img of m.images) {
          allImages.push(img);
        }
      }
      if (m.reasoningContent !== undefined && m.reasoningContent.length > 0) {
        infMsg.reasoningContent = m.reasoningContent;
      }
      infMessages.push(infMsg);
    }

    this.streaming = '';
    this.rawStream = '';
    this.generating = true;
    this.startMs = Date.now();
    this.elapsedText = engineService.isModelBusy(model.id) ? '排队中…' : '生成中…';
    let firstTokenMs: number = 0;

    this.notify();

    const request: InferenceRequest = {
      modelId: model.id,
      prompt: prompt,
      defaults: this.defaultsFor(model),
      stopStrings: model.stopStrings
    };
    if (allImages.length > 0) {
      request.images = allImages;
      request.messages = infMessages;
    }

    const handlers: InferenceHandlers = {
      onToken: (piece: string) => {
        if (gen !== this.genSeq) {
          return;
        }
        if (firstTokenMs === 0 && piece.length > 0) {
          firstTokenMs = Date.now();
        }
        this.rawStream = this.rawStream + piece;
        const view: ThinkView = parseThinkStream(this.rawStream, prefilledThink);
        this.streaming = view.text;
        // 思考段对用户隐藏：显示“思考中…”，避免 <think> 标记与内部推理直接上屏
        this.elapsedText = view.thinking && this.streaming.length === 0 ? '思考中…' : '生成中…';
        this.notify();
      },
      onDone: (full: string, finishReason: string, tokens: number) => {
        if (gen !== this.genSeq) {
          return;
        }
        // 原生取消可能通过 done + finishReason='canceled' 返回（NAPI-04 / HAP-16）
        if (isCanceled(finishReason)) {
          this.finishCanceled(modelName, firstTokenMs);
          return;
        }
        const doneMs: number = Date.now();
        const duration: number = doneMs - this.startMs;
        const ttft: number = firstTokenMs > 0 ? firstTokenMs - this.startMs : 0;
        const postFirstTokenMs: number = firstTokenMs > 0 ? doneMs - firstTokenMs : 0;
        const tps: number = computeTps(tokens, duration, postFirstTokenMs);
        const rawFinal: string = full.length > 0 ? full : this.rawStream;
        const finalView: ThinkView = parseThinkStream(rawFinal, prefilledThink, true);
        const visibleContent: string = cleanFinalAnswer(rawFinal, prefilledThink);
        const reasoningContent: string = !finalView.thinking ? finalView.reasoning.trim() : '';
        this.items.push({
          id: this.great(),
          role: 'assistant',
          content: visibleContent,
          reasoningContent: reasoningContent,
          modelName: modelName,
          tokens: tokens,
          durationMs: duration,
          ttftMs: ttft,
          tps: tps,
          stopped: false,
          error: '',
          errorTitle: '',
          errorAdvice: ''
        });
        this.streaming = '';
        this.rawStream = '';
        this.generating = false;
        this.elapsedText = '';
        this.activeHandlers = null;
        LogService.info(TAG, `对话完成：${tokens} tokens，首字 ${ttft}ms，总 ${duration}ms，TPS ${tps.toFixed(1)}（${finishReason}，模型 ${modelName}）`);
        this.notify();
      },
      onError: (message: string) => {
        if (gen !== this.genSeq) {
          return;
        }
        if (isCanceled(message)) {
          this.finishCanceled(modelName, firstTokenMs);
          return;
        }
        const doneMs: number = Date.now();
        const duration: number = doneMs - this.startMs;
        const ttft: number = firstTokenMs > 0 ? firstTokenMs - this.startMs : 0;
        const explanation: ErrorExplanation = explainError(message, 'chat');
        this.items.push({
          id: this.great(),
          role: 'assistant',
          content: '',
          reasoningContent: '',
          modelName: modelName,
          tokens: 0,
          durationMs: duration,
          ttftMs: ttft,
          tps: 0,
          stopped: false,
          error: message,
          errorTitle: explanation.title,
          errorAdvice: explanation.advice
        });
        LogService.error(TAG, `对话失败：${message}`);
        this.streaming = '';
        this.rawStream = '';
        this.generating = false;
        this.elapsedText = '';
        this.activeHandlers = null;
        this.notify();
      }
    };

    this.activeHandlers = handlers;
    engineService.infer(request, handlers).catch((err: string) => {
      handlers.onError(`${err}`);
    });
    return '';
  }

  /** 停止当前生成（只取消本会话请求，不影响其他客户端） */
  stop(): void {
    if (!this.generating) {
      return;
    }
    const handlers: InferenceHandlers | null = this.activeHandlers;
    if (handlers !== null) {
      engineService.cancelRequest(handlers);
    }
    // 若请求还在排队，cancelRequest 会同步回调 canceled 并结束本轮；
    // 只有仍在 active 的请求才进入“停止中…”（等待 native 取消事件）
    if (this.generating) {
      this.elapsedText = '停止中…';
      this.notify();
    }
  }

  /** 清空会话（生成中会先取消；旧回调通过 genSeq 丢弃，不会残留气泡） */
  clearAll(): void {
    if (this.generating) {
      const handlers: InferenceHandlers | null = this.activeHandlers;
      if (handlers !== null) {
        engineService.cancelRequest(handlers);
      }
    }
    this.genSeq = this.genSeq + 1;
    this.generating = false;
    this.items = [];
    this.pendingImages = [];
    this.streaming = '';
    this.rawStream = '';
    this.elapsedText = '';
    this.activeHandlers = null;
    this.startMs = 0;
    this.notify();
  }

  /** 重试指定失败气泡：把该「用户提问 + 失败气泡」移除后重发同一问题（不影响后续轮次） */
  retry(failedId: number): boolean {
    if (this.generating || this.currentModel() === null) {
      return false;
    }
    let failedIdx: number = -1;
    for (let i = 0; i < this.items.length; i++) {
      if (this.items[i].id === failedId) {
        failedIdx = i;
        break;
      }
    }
    if (failedIdx <= 0) {
      return false;
    }
    const failed: ChatItem = this.items[failedIdx];
    if (failed.error.length === 0) {
      return false;
    }
    const userItem: ChatItem = this.items[failedIdx - 1];
    if (userItem.role !== 'user') {
      return false;
    }
    const text: string = userItem.content;
    const images: string[] | undefined = userItem.images !== undefined ? userItem.images.slice() : undefined;
    const kept: ChatItem[] = [];
    for (const item of this.items) {
      if (item.id !== failed.id && item.id !== userItem.id) {
        kept.push(item);
      }
    }
    this.items = kept;
    return this.send(text, images) === '';
  }
}

/** 引擎把「用户取消」也走 error 事件（status=5 = CANN_LM_ENGINE_CANCELED），统一归一成取消 */
function isCanceled(message: string): boolean {
  if (message.toLowerCase().indexOf('cancel') >= 0) {
    return true;
  }
  return message.indexOf('status=5') >= 0;
}

export const chatSession: ChatSessionClass = new ChatSessionClass();
