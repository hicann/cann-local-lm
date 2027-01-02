/*
 * infiniLLM推理器 — 常量与默认值
 */

import { AppSettings, BackendKind, CloseAction, GenerationDefaults, LogLevel, OffloadMode } from './Types';

/** 应用版本（展示用，与 app.json5 的 versionName 保持一致） */
export const APP_VERSION: string = '1.1.0';

/** 模型社区 */
export const COMMUNITY_BASE: string = 'https://matrix.openharmony.cn';
export const COMMUNITY_LANGUAGE: string = 'zh_CN';

/**
 * 默认监听端口：11436。
 * 11434 被系统本地模型服务占用，11435 通常被其他本地模型应用占用；多个本地模型应用可共存。
 * 端口被占用时 AppService 会向后自动尝试并持久化。
 */
export const DEFAULT_PORT: number = 11436;
export const DEFAULT_HOST: string = '127.0.0.1';

/** 仅在本机回环地址提供服务（首版不开放局域网） */
export const LISTEN_HOST: string = '127.0.0.1';

/** 存储布局（相对 context.filesDir） */
export const DIR_MODELS: string = 'models';
export const DIR_DOWNLOADS: string = 'downloads';
export const FILE_MODEL_INDEX: string = 'index.json';

/** preferences 名称 */
export const PREF_STORE: string = 'modelstack_settings';

/** 默认推理参数 */
export const DEFAULT_GENERATION: GenerationDefaults = {
  temperature: 0.8,
  topK: 40,
  topP: 0.9,
  maxTokens: 512,
  repetitionPenalty: 1.1
};

/**
 * MiniCPM 系列投机解码开关。
 * 当前设备 ROM 不支持 MiniCPM5 DSpark 产物的特殊共享权值文件，
 * 先关闭 MiniCPM 的投机解码，只装载目标 prefill/decode 图。
 */
export const ENABLE_MINICPM_SPECULATIVE: boolean = false;

/**
 * 对话/HTTP 默认最少生成 token 数。
 * MiniCPM4.7 的 api_config 里 maxGenTokens=128，思考模型容易在思考段就用完配额，
 * 导致用户看不到最终回答（甚至回退显示内部推理）。因此默认提升到 512，客户端显式传 max_tokens 时以客户端为准。
 */
export const MIN_MAX_TOKENS: number = 512;

/** 默认设置（apiKey 由首次启动生成） */
export function defaultSettings(): AppSettings {
  return {
    port: DEFAULT_PORT,
    host: DEFAULT_HOST,
    allowLan: false,
    apiKey: '',
    autoStartService: true,
    closeAction: CloseAction.MINIMIZE,
    launchAtLogin: false,
    modelRoot: '',
    defaults: {
      temperature: DEFAULT_GENERATION.temperature,
      topK: DEFAULT_GENERATION.topK,
      topP: DEFAULT_GENERATION.topP,
      maxTokens: DEFAULT_GENERATION.maxTokens,
      repetitionPenalty: DEFAULT_GENERATION.repetitionPenalty
    },
    logLevel: LogLevel.INFO,
    activeModelIds: [],
    defaultModelId: '',
    activeModelId: '',
    lastLoadedModelId: '',
    backend: BackendKind.AUTO,
    offloadMode: OffloadMode.AUTO
  };
}

/** 常用端口范围 */
export const MIN_PORT: number = 1024;
export const MAX_PORT: number = 65535;

/** 自动端口兜底尝试次数（从 settings.port 开始连续尝试） */
export const PORT_FALLBACK_SPAN: number = 10;

/** API Key 前缀 */
export const API_KEY_PREFIX: string = 'sk-ms-';
