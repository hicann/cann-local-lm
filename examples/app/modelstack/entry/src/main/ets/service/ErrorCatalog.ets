/*
 * infiniLLM推理器 — 错误归一（禁止裸错误码上屏）
 *
 * 引擎 / 网络 / 文件系统 / WorkBuddy 的原始错误统一经 explainError() 转成
 * 「人话结论 + 下一步建议 + 技术原文」。主提示只展示 title + advice，
 * technical 仅用于“查看详情”与日志核对。
 *
 * 纯逻辑、无 UI / Kit 依赖，可被 Node 24 host 测试直接加载。
 */

export enum ErrorKind {
  CANCELED,
  ENGINE_UNAVAILABLE,
  MODEL_INCOMPATIBLE,
  MODEL_INCOMPLETE,
  OUT_OF_MEMORY,
  NETWORK,
  STORAGE_FULL,
  PERMISSION,
  WORKBUDDY_CONFIG,
  WORKBUDDY_AUTH,
  MODEL_BUSY,
  NO_MODEL,
  UNKNOWN
}

export interface ErrorExplanation {
  kind: ErrorKind;
  /** 一句话结论（主提示标题） */
  title: string;
  /** 下一步该做什么 */
  advice: string;
  /** 原始错误信息（仅“查看详情”/日志使用） */
  technical: string;
  /** 是否值得直接重试 */
  retryable: boolean;
}

export const SCENE_LOAD: string = 'load';
export const SCENE_CHAT: string = 'chat';
export const SCENE_DOWNLOAD: string = 'download';
export const SCENE_COMMUNITY: string = 'community';
export const SCENE_WORKBUDDY: string = 'workbuddy';
export const SCENE_GENERAL: string = 'general';

function has(raw: string, keyword: string): boolean {
  return raw.toLowerCase().indexOf(keyword.toLowerCase()) >= 0;
}

function any(raw: string, keywords: string[]): boolean {
  for (const keyword of keywords) {
    if (has(raw, keyword)) {
      return true;
    }
  }
  return false;
}

function make(kind: ErrorKind, title: string, advice: string, technical: string, retryable: boolean): ErrorExplanation {
  return { kind: kind, title: title, advice: advice, technical: technical, retryable: retryable };
}

function isCanceled(raw: string): boolean {
  return has(raw, 'cancel') || raw.indexOf('status=5') >= 0 || raw.indexOf('已取消') >= 0 ||
    raw.indexOf('已停止') >= 0;
}

/** 是否属于“当前系统运行时/设备不支持”的加载失败（区别于普通可重试失败） */
export function isRuntimeUnsupported(raw: string): boolean {
  return any(raw, ['special share weight', 'loadprivateweight', 'graphop_special_share_weight']) ||
    any(raw, ['extension config', 'nncompilation_build failed']) ||
    (has(raw, 'platform') && has(raw, 'checkplatforminfo')) ||
    has(raw, 'hiai foundation not support');
}

/**
 * 把原始错误串归一成用户可读解释。
 * @param raw 原始错误（引擎/HTTP/文件系统/WorkBuddy 服务返回）
 * @param scene 'load' | 'chat' | 'download' | 'community' | 'workbuddy' | 'general'
 */
export function explainError(raw: string, scene: string = SCENE_GENERAL): ErrorExplanation {
  const text: string = raw !== undefined && raw !== null && raw.length > 0 ? raw : '未提供错误信息';

  if (isCanceled(text)) {
    return make(ErrorKind.CANCELED, '已取消', '', text, true);
  }
  if (has(text, '模型正在处理请求') || has(text, '推理进行中')) {
    return make(ErrorKind.MODEL_BUSY, '模型正在处理请求', '请稍后重试；当前模型仍在正常运行，其它已加载模型不受影响。', text, true);
  }
  if (any(text, ['未加载模型', 'no model loaded', 'model_not_found', 'no_model'])) {
    return make(ErrorKind.NO_MODEL, '还没有可用的模型', '请先到「模型」页加载模型。', text, false);
  }
  if (has(text, 'service_down')) {
    return make(ErrorKind.NETWORK, '本地服务启动失败', '请到接入页重试启动服务，并确认端口未被其他程序占用。', text, true);
  }

  if (scene === SCENE_LOAD) {
    if (isRuntimeUnsupported(text)) {
      const platformIssue: boolean = any(text, ['extension config', 'nncompilation_build failed', 'checkplatforminfo', 'hiai foundation not support']);
      if (platformIssue) {
        return make(ErrorKind.MODEL_INCOMPATIBLE, '这个模型与当前设备不兼容',
          '模型可能是为其他芯片平台编译的，请改用适配当前设备的模型。', text, false);
      }
      return make(ErrorKind.MODEL_INCOMPATIBLE, '当前系统版本暂不支持这个模型',
        '该模型需要更高版本的系统运行时。请升级系统后重试，或先使用其他模型。', text, false);
    }
    if (any(text, ['产物不完整', '缺少', 'no such file', 'not found', '文件不存在'])) {
      return make(ErrorKind.MODEL_INCOMPLETE, '模型文件不完整',
        '请卸载后重新下载；若仍然失败，可能是安装包损坏或模型格式暂不支持。', text, true);
    }
    if (has(text, 'executorcreate failed')) {
      return make(ErrorKind.MODEL_INCOMPATIBLE, '这个模型暂时无法运行',
        '该模型可能与当前设备或系统版本不兼容，请尝试其他模型；如果它之前可以运行，可重试或重新下载。', text, false);
    }
    if (any(text, ['out of memory', 'oom', 'alloc', '内存不足'])) {
      return make(ErrorKind.OUT_OF_MEMORY, '设备内存不足',
        '请先停止其他模型或关闭占用内存的应用，再重试。', text, true);
    }
    if (any(text, ['libcannlmcore', 'libcann_lm_engine', 'native unavailable', 'engine not found', 'dlopen', '引擎不可用'])) {
      return make(ErrorKind.ENGINE_UNAVAILABLE, '推理引擎不可用',
        '应用内未找到或无法加载推理引擎，请重新安装应用后重试。', text, true);
    }
    return make(ErrorKind.UNKNOWN, '模型加载失败',
      '请重试一次；如果仍然失败，可能是当前设备或系统版本暂不支持该模型，可卸载后重新下载或换一个模型。', text, true);
  }

  if (scene === SCENE_DOWNLOAD) {
    if (any(text, ['enospc', 'no space', '空间不足', 'disk full'])) {
      return make(ErrorKind.STORAGE_FULL, '存储空间不足',
        '请卸载不用的模型或清理空间后再试（下载与解压峰值约为包体 2 倍多）。', text, false);
    }
    if (any(text, ['下载文件不完整', '下载未完成'])) {
      return make(ErrorKind.NETWORK, '下载没有完成',
        '请检查网络后重试；已安装的模型不会受到影响。', text, true);
    }
    if (any(text, ['sha-256', 'sha256', '文件校验失败', '安装包校验失败'])) {
      return make(ErrorKind.MODEL_INCOMPLETE, '模型安装包校验失败',
        '安装包可能已损坏或传输有误，请重试；旧版本不会受影响。', text, true);
    }
    if (any(text, ['已恢复到旧版本', '新版本加载失败'])) {
      return make(ErrorKind.MODEL_INCOMPLETE, '新版本无法加载，已恢复旧版本',
        '当前仍使用更新前的版本；可以稍后重试更新或换一个版本。', text, true);
    }
    if (any(text, ['解压失败', '安装包内容不完整', '产物不完整', '格式不支持'])) {
      return make(ErrorKind.MODEL_INCOMPLETE, '模型安装包无法使用',
        '请重试；如果仍然失败，可能是社区包已损坏或格式暂不支持。', text, true);
    }
    if (any(text, ['http ', 'http400', 'http401', 'http403', 'http404', 'http500', 'timeout', 'socket', 'network', '连接', '请求失败'])) {
      const brief: string = text.length > 180 ? text.slice(0, 180) + '…' : text;
      return make(ErrorKind.NETWORK, '网络连接失败',
        brief.length > 0 ? `请检查网络后重试；已安装的模型不受影响。原始原因：${brief}` : '请检查网络后重试；已安装的模型不受影响。', text, true);
    }
    if (any(text, ['file exists', 'eexist', '文件已存在'])) {
      return make(ErrorKind.UNKNOWN, '安装目录冲突',
        '本地存在未完成的安装残留目录，请重试一次；若仍失败，重启应用后会自动清理残留。', text, true);
    }
    // 兜底分支：把原始原因摘要直接并入提示，避免用户还需展开「查看详情」才能定位
    const brief: string = text.length > 180 ? text.slice(0, 180) + '…' : text;
    return make(ErrorKind.UNKNOWN, '下载或安装失败',
      brief.length > 0 ? `原始原因：${brief}` : '请重试；如果仍然失败，请稍后再试或换一个版本。', text, true);
  }

  if (scene === SCENE_COMMUNITY) {
    return make(ErrorKind.NETWORK, '无法连接模型社区',
      '请检查网络后重试；已安装的模型仍可正常使用。', text, true);
  }

  if (scene === SCENE_WORKBUDDY) {
    if (any(text, ['parse_failed', '无法解析', '不是数组', 'not array'])) {
      return make(ErrorKind.WORKBUDDY_CONFIG, 'WorkBuddy 配置无法读取',
        '为避免覆盖你的其他配置，本次没有写入。请检查 WorkBuddy 配置是否损坏后重试。', text, false);
    }
    if (any(text, ['no_permission', '权限', 'denied', '授权'])) {
      return make(ErrorKind.WORKBUDDY_AUTH, '没有获得文件访问授权',
        '请在系统弹窗中允许访问 WorkBuddy 的配置文件后重试。', text, true);
    }
    if (any(text, ['超时', 'timeout', '没有获得'])) {
      return make(ErrorKind.WORKBUDDY_AUTH, '没有等到授权确认',
        '请重试并完成系统授权；也可以使用「复制手动配置」。', text, true);
    }
    if (any(text, ['verify_failed', '回读校验'])) {
      return make(ErrorKind.WORKBUDDY_CONFIG, '写入 WorkBuddy 后校验失败',
        '请再试一次；若仍失败，可使用「复制手动配置」。', text, true);
    }
    return make(ErrorKind.UNKNOWN, '接入 WorkBuddy 失败',
      '请重试一次；如果仍然失败，可使用「复制手动配置」手动添加。', text, true);
  }

  if (scene === SCENE_CHAT) {
    if (any(text, ['out of memory', 'oom', 'alloc', '内存不足'])) {
      return make(ErrorKind.OUT_OF_MEMORY, '设备内存不足',
        '请关闭占用内存的应用后重试，或换一个更小的模型。', text, true);
    }
    if (any(text, ['产物', 'no such file', 'not found'])) {
      return make(ErrorKind.MODEL_INCOMPLETE, '模型文件不可用',
        '请到「模型」页重新加载模型；如果仍然失败，可卸载后重新下载。', text, true);
    }
    if (any(text, ['http ', 'timeout', 'socket', 'network'])) {
      return make(ErrorKind.NETWORK, '请求没有完成',
        '请稍后重试。', text, true);
    }
    return make(ErrorKind.UNKNOWN, '生成失败',
      '请重试；如果仍然失败，可停止后重新发送，或到「模型」页重新加载模型。', text, true);
  }

  // general
  if (any(text, ['enospc', 'no space', '空间不足', 'disk full'])) {
    return make(ErrorKind.STORAGE_FULL, '存储空间不足', '请清理空间后重试。', text, false);
  }
  if (any(text, ['timeout', 'socket', 'network', 'http ', '请求失败'])) {
    return make(ErrorKind.NETWORK, '网络连接失败', '请检查网络后重试。', text, true);
  }
  if (any(text, ['permission', '权限', 'denied', '授权'])) {
    return make(ErrorKind.PERMISSION, '缺少权限', '请确认系统授权后重试。', text, true);
  }
  return make(ErrorKind.UNKNOWN, '操作失败', '请重试一次；如果仍然失败，请稍后再试。', text, true);
}

/** 一行式摘要（日志/窄空间） */
export function explainBrief(raw: string, scene: string = SCENE_GENERAL): string {
  return explainError(raw, scene).title;
}
