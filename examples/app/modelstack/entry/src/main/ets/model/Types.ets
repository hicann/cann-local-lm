/*
 * infiniLLM推理器 — 领域类型定义
 *
 * 数据模型约定：ArkTS 侧不直接接触 C API，
 * 所有引擎交互都通过 service/EngineService 的 JSON 契约完成。
 */

/** 模型运行态 */
export enum ModelState {
  NOT_LOADED = 'not_loaded',
  LOADING = 'loading',
  LOADED = 'loaded',
  UNLOADING = 'unloading',
  ERROR = 'error'
}

/** 模型来源 */
export enum ModelSource {
  COMMUNITY = 'community',
  LOCAL = 'local'
}

/**
 * 通用能力自检状态（按引擎/模型实际表现动态生成，不按模型名特判）。
 * 目前用于「对话质量」快速自检：加载后自动跑一次固定事实补全；
 * 图/格式是否被引擎支持仍由 compat + 加载错误给出。
 */
export enum SelfTestState {
  UNKNOWN = 'unknown',
  CHECKING = 'checking',
  PASSED = 'passed',
  FAILED = 'failed',
  INCONCLUSIVE = 'inconclusive'
}

/** 模型市场中的一个可下载文件（对应社区 files/list 的一条） */
export interface ModelFileItem {
  name: string;
  size: number;
  sha: string;
  downloadUrl: string;
  htmlUrl: string;
}

/** 已安装模型（持久化到 filesDir/models/index.json） */
export interface ModelEntry {
  id: string;
  name: string;
  enName: string;
  source: ModelSource;
  license: string;
  organization: string;
  description: string;
  /** 社区分类标签（安装时落库，避免运行时依赖社区接口刷新） */
  categories?: string[];
  /** 模型目录绝对路径 */
  dir: string;
  /**
   * 实际产物根目录（绝对路径）。
   * 社区 zip 解压后可能多套一层版本目录，此时 packageRoot 是内层产物目录，
   * 而 dir 仍是模型根；旧索引没有该字段时按 dir 兼容处理。
   */
  packageRoot?: string;
  /** 字节 */
  size: number;
  /** 社区版本标识（通常取下载文件名） */
  version: string;
  installedAt: number;
  updateAt: number;
  /** 社区最新版本标识，非空且与 version 不同即表示可更新 */
  latestVersion: string;

  // ── 引擎装载所需的产物路径 ──
  prefillOmc: string;
  decodeOmc: string;
  prefillWeight: string;
  decodeWeight: string;
  metaJson: string;
  tokenizerPath: string;
  tokenizerType: string;

  // ── 视觉塔产物（MiniCPM-V4.7 / Qwen4 多模态；缺省 = 纯文本）──
  visionOmc?: string;
  visionWeight?: string;
  hasVision?: boolean;

  // ── 投机解码产物（dspark runner.json 声明；全部缺省 = 普通自回归）──
  specVerifyOmc?: string;
  specVerifyWeight?: string;
  specDraftOmc?: string;
  specDraftWeight?: string;
  specContextOmc?: string;
  specContextWeight?: string;
  specContextPrefillOmc?: string;
  specMarkovW1?: string;
  specMarkovW2?: string;
  specConfigJson?: string;
  /** 并行校验窗口 S（dspark.json config.verify_len） */
  specVerifyLen?: number;

  // ── 产物自带的推理默认值（api_config.json，实测字段）──
  chatTemplate: string;
  stopStrings: string[];
  temperature: number;
  topK: number;
  topP: number;
  maxTokens: number;
  repetitionPenalty: number;
  /** 产物是否自带 api_config.json（决定缺省参数是否回落到设置页） */
  hasModelDefaults: boolean;

  /** 兼容性：cann=引擎可执行；system=仅系统引擎可用；unknown=未判定 */
  compat: string;

  /**
   * 通用对话能力自检（持久化，非按模型名特判）：
   * 状态 + 原因 + 检测时间 + 检测版本；版本变化（应用/探针更新）后重新检测。
   */
  selfTestState: string;
  selfTestReason: string;
  selfTestAt: number;
  selfTestVersion: string;

  /** 运行态，不持久化 */
  state: ModelState;
  lastError: string;
}

/** 社区模型条目（列表页） */
export interface MarketModelItem {
  id: string;
  name: string;
  enName: string;
  description: string;
  license: string;
  downloads: number;
  favors: number;
  views: number;
  updateTime: string;
  organization: string;
  categories: string[];
  repository: string;
  /** 详情加载后填充 */
  files: ModelFileItem[];
  filesLoading: boolean;
  filesLoaded: boolean;
}

/** 采样与请求默认参数 */
export interface GenerationDefaults {
  temperature: number;
  topK: number;
  topP: number;
  maxTokens: number;
  repetitionPenalty: number;
}

/** 关闭窗口行为 */
export enum CloseAction {
  MINIMIZE = 'minimize',
  EXIT = 'exit'
}

export enum LogLevel {
  DEBUG = 'debug',
  INFO = 'info',
  WARN = 'warn',
  ERROR = 'error'
}

/** 高性能低内存版推理部署模式：auto=按设备内存自动适配（24 GB 启用边推理边加载）；on=始终开启边推理边加载（≤11 GB） */
export enum OffloadMode {
  AUTO = 'auto',
  ON = 'on'
}

/** 应用设置（持久化到 preferences） */
export interface AppSettings {
  port: number;
  host: string;
  allowLan: boolean;
  apiKey: string;
  autoStartService: boolean;
  closeAction: CloseAction;
  launchAtLogin: boolean;
  modelRoot: string;
  defaults: GenerationDefaults;
  logLevel: LogLevel;
  /** 已加载模型 id 列表（支持同时加载多个模型；顺序即装载顺序） */
  activeModelIds: string[];
  /** 默认模型 id：未指定 model 的 API 请求、对话默认模型、WorkBuddy 主条目使用；空串表示无 */
  defaultModelId: string;
  /** 兼容旧字段：始终与 defaultModelId 保持一致 */
  activeModelId: string;
  /** 最近一次成功加载的模型 id；停止后仍保留，用于无模型时 Hero 优先推荐 */
  lastLoadedModelId: string;
  /** 推理后端：auto=优先 cann-local-lm，装载失败回落系统本地模型 */
  backend: BackendKind;
  /** 高性能低内存版边推理边加载模式（auto=24 GB 自动开启，on=始终开启） */
  offloadMode: OffloadMode;
}

/** 服务运行状态 */
export interface ServiceStatus {
  running: boolean;
  host: string;
  port: number;
  startedAt: number;
  requestCount: number;
  tokenCount: number;
  lastError: string;
}

/** 日志条目 */
export interface LogItem {
  id: number;
  time: number;
  level: LogLevel;
  tag: string;
  message: string;
}

/** 下载任务 */
export interface DownloadTask {
  id: string;
  modelName: string;
  enName: string;
  fileName: string;
  url: string;
  totalBytes: number;
  downloadedBytes: number;
  state: string;
  error: string;
  /** 运行态瞬时速度（字节/秒）与最近一次采样点；仅用于 UI 展示，不持久化 */
  speedBytesPerSec: number;
  speedSampleAt: number;
  speedSampleBytes: number;
}

/** 引擎对外事件（与 native 侧 JSON 契约一致） */
export interface EngineStreamEvent {
  type: string;
  requestId: number;
  /** 事件所属模型 id（多模型契约，可选） */
  modelId?: string;
  tokenId?: number;
  text?: string;
  finishReason?: string;
  tokens?: number;
  promptTokens?: number;
  cachedTokens?: number;
  message?: string;
}

/** native 调用统一返回 */
export interface NativeResult {
  ok: boolean;
  message?: string;
  /** 操作对应的模型 id（多模型契约） */
  modelId?: string;
  requestId?: number;
  engineLoaded?: boolean;
  loaded?: boolean;
  /** native 已加载模型数量（多模型契约） */
  loadedCount?: number;
  activeRequests?: number;
  lastError?: string;
  /** 装载总耗时（毫秒） */
  loadMs?: number;
  /** 兼容性预检耗时（毫秒） */
  scanMs?: number;
  /** 图文件映射耗时（毫秒） */
  mapMs?: number;
  /** ExecutorCreate 耗时（毫秒） */
  executorMs?: number;
  /** Context 初始化耗时（毫秒） */
  contextMs?: number;
  /** 卸载总耗时（毫秒） */
  unloadMs?: number;
  /** 卸载中销毁 Executor 的耗时（毫秒） */
  destroyMs?: number;
}

/** native loadModel 入参 */
export interface EngineLoadConfig {
  /** 模型唯一 id（对应 ModelEntry.id），native 按此隔离多个 Executor */
  modelId: string;
  prefillOmc: string;
  decodeOmc: string;
  prefillWeight: string;
  decodeWeight: string;
  metaJson: string;
  tokenizerType: string;
  tokenizerPath: string;
  sharedWeight: boolean;
  // 投机解码（可选；全空 = 不启用）
  specVerifyOmc?: string;
  specVerifyWeight?: string;
  specDraftOmc?: string;
  specDraftWeight?: string;
  specContextOmc?: string;
  specContextWeight?: string;
  specContextPrefillOmc?: string;
  specMarkovW1?: string;
  specMarkovW2?: string;
  specConfigJson?: string;
  specVerifyLen?: number;
  /** Qwen4 v70 边推理边加载槽位数：0=自动（24 GB→144 / 32 GB→256），128..224=强制无损流式卸载，256=全常驻 */
  offloadSlots?: number;
}

/** native generate 入参 */
export interface EngineGenerateRequest {
  /** 目标模型 id（对应 ModelEntry.id） */
  modelId: string;
  prompt: string;
  temperature: number;
  topK: number;
  topP: number;
  seed: number;
  repetitionPenalty: number;
  maxTokens: number;
  stopStrings: string[];
}

/** 一次推理的最终结果 */
export interface PromptTokenDetails {
  cached_tokens: number;
}

export interface InferenceUsage {
  completion_tokens: number;
  prompt_tokens?: number;
  total_tokens?: number;
  prompt_tokens_details?: PromptTokenDetails;
}

export interface InferenceResult {
  usage?: InferenceUsage;
  text: string;
  finishReason: string;
  tokens: number;
}

/** 后端类型 */
export enum BackendKind {
  AUTO = 'auto',
  CANN = 'cann',
  SYSTEM = 'system'
}

/** 推理回调集合 */
export interface InferenceHandlers {
  onToken: (text: string) => void;
  onDone: (text: string, finishReason: string, tokens: number, usage?: InferenceUsage) => void;
  onError: (message: string) => void;
}

/** 结构化对话消息（供 CLI 代理透传多轮与多模态 content 数组） */
export interface InferenceMessage {
  role: string;
  content: string;
  /** 该消息关联的图片列表（本地绝对路径、file:// URI 或 data:image/...;base64,...） */
  images?: string[];
  reasoningContent?: string;
}

/** 单个推理请求 */
export interface InferenceRequest {
  /** 目标模型 id（必须是已加载模型） */
  modelId: string;
  prompt: string;
  defaults: GenerationDefaults;
  stopStrings: string[];
  seed?: number;
  /** 请求携带的图片列表（本地路径、file:// 或 data:image/...;base64,...） */
  images?: string[];
  /** 可选结构化对话消息（多模态请求透传给 CLI server 的 messages 字段） */
  messages?: InferenceMessage[];
  /** 是否保留历史消息中的思考内容 */
  preserveThinking?: boolean;
}
