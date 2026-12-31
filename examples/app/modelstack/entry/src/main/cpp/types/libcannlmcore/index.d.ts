/*
 * libcannlmcore.so —— cann_local_lm 引擎的 NAPI 桥接层类型声明
 *
 * 所有返回值为 JSON 字符串：
 *   { "ok": true, ... } | { "ok": false, "message": "..." }
 */

/** 模型装载参数 */
export interface EngineLoadConfig {
  /** 模型唯一 id（ArkTS 侧传 ModelEntry.id）；native 按此隔离多个模型的 Executor/Context/OMC buffer */
  modelId: string;
  /** prefill 图（.omc）绝对路径 */
  prefillOmc?: string;
  /** decode 图（.omc）绝对路径 */
  decodeOmc?: string;
  /** prefill 外置权重路径 */
  prefillWeight?: string;
  /** decode 外置权重路径 */
  decodeWeight?: string;
  /** meta.json 路径 */
  metaJson?: string;
  /** tokenizer 算法："BPE" | "Qwen" | "SPM" */
  tokenizerType?: string;
  /** tokenizer.json 路径 */
  tokenizerPath?: string;
  /** prefill/decode 权重共享绑定 */
  sharedWeight?: boolean;
}

/** 采样参数（缺省值 = 引擎默认：temperature 1.0 / topK 0 / topP 1.0） */
export interface SamplingParams {
  temperature?: number;
  topK?: number;
  topP?: number;
  seed?: number;
  repetitionPenalty?: number;
}

/** 单次生成请求 */
export interface GenerateRequest extends SamplingParams {
  /** 目标模型 id（必须是已装载模型；缺省且仅装载一个模型时回退该模型） */
  modelId?: string;
  prompt: string;
  /** 0 或负数 = 引擎默认上限 */
  maxTokens?: number;
  stopStrings?: string[];
  stopTokenIds?: number[];
}

/** 流式事件（回调参数为 JSON 字符串） */
export interface StreamEvent {
  type: 'token' | 'done' | 'error';
  requestId: number;
  modelId?: string;
  tokenId?: number;
  text?: string;
  finishReason?: string;
  tokens?: number;
  message?: string;
}

/** 单个已加载模型的状态（多模型） */
export interface EngineStatusModel {
  modelId: string;
  activeRequests: number;
  loadMs: number;
}

/** 引擎状态 */
export interface EngineStatus {
  /** 是否有任一模型已加载 */
  loaded: boolean;
  /** 已加载模型数量 */
  loadedCount?: number;
  /** 所有模型的在飞请求总数 */
  activeRequests: number;
  lastError: string;
  /** 进行中的操作：none | load | unload */
  op?: string;
  /** 进行中操作的模型 id（空闲为空串） */
  opModelId?: string;
  /** 操作阶段：idle | scan | map | executor | context | release */
  phase?: string;
  /** 当前操作已耗时（毫秒） */
  elapsedMs?: number;
  /** 上次装载耗时（毫秒） */
  lastLoadMs?: number;
  /** 上次卸载耗时（毫秒） */
  lastUnloadMs?: number;
  /** 已加载模型明细（多模型） */
  models?: EngineStatusModel[];
}

/**
 * 同步装载：直接占用调用线程（NPU 构图可达数十秒）。
 * 仅用于命令行/诊断；UI 线程请使用 loadModelAsync，否则界面会假死。
 * config 必须带 modelId。
 */
export const loadModel: (config: string) => string;
/** 同步卸载指定模型：同上，UI 线程请使用 unloadModelAsync */
export const unloadModel: (modelId: string) => string;
/** 异步装载（专用引擎线程执行，不阻塞 JS 线程），resolve 结果为 JSON 字符串 */
export const loadModelAsync: (config: string) => Promise<string>;
/** 异步卸载指定模型（专用引擎线程执行，不阻塞 JS 线程），resolve 结果为 JSON 字符串 */
export const unloadModelAsync: (modelId: string) => Promise<string>;
export const prefetchVision: (modelId: string, pathsJson: string) => void;
export const generate: (request: string, onEvent: (event: string) => void) => string;
export const cancel: (requestId: number) => string;
export const status: () => string;
export const ping: () => string;
/** 诊断：枚举 NPU 设备并打印 NN 编译各步返回码（JSON） */
export const probeNn: (omcPath: string) => string;
/** 兼容性预检：判断 omc 是否为 cann-local-lm 导出格式（KV 工位命名 / 权值共享特性） */
export const omcCompat: (omcPath: string) => string;

export const checkSoc: (path: string) => boolean;
/** 当前机器的系统模型设备代号（K0100/K0200）；读取失败返回空串 */
export const getModelDeviceCode: () => string;
