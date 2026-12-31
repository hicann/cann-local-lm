/*
 * infiniLLM推理器 — 一键接入 WorkBuddy（写 WorkBuddy 用户级模型配置）
 *
 * 两条落地路径，优先自动、失败可降级：
 *   1. 直写：应用有权限时直接读写目标目录 models.json；
 *   2. 系统授权：HarmonyOS 沙箱不允许直写用户目录，改用 2in1 的
 *      DocumentViewPicker authMode（系统级授权对话框）拿到文件/目录 URI 后读写，
 *      授权结果记在 preferences，后续“一键”直接复用。
 *
 * 状态策略：
 *   - 本会话有可用授权时，以 WorkBuddy 实际配置文件为准（可发现用户在外部删除/修改）；
 *   - 授权不可用时，以“上次成功写入记录”做乐观状态（不把重启后无法验证误报为未接入）；
 *   - 模型变化 / API Key 重置 / 服务地址变化 → 需更新，并说明原因；
 *   - 任何解析失败都不覆盖原文件；写入前备份到应用沙箱；写后回读校验。
 *
 * 条目 id / name 使用模型名（如 `Qwen4-35B-A3B`），与 entries 里的 model 字段一致，
 * vendor 固定为本应用名称「infiniLLM推理器」，不写 api / endpoint / maxInputTokens / maxOutputTokens。
 * 托管识别以 vendor「infiniLLM推理器」为主，兼容 apiKey 前缀 + 本机地址与 `local-model-hub` 前缀条目。
 */

import { fileIo as fs, picker } from '@kit.CoreFileKit';
import { bundleManager, common, Want } from '@kit.AbilityKit';
import { preferences } from '@kit.ArkData';
import { util } from '@kit.ArkTS';
import { BusinessError } from '@kit.BasicServicesKit';
import { ModelEntry } from '../model/Types';
import {
  WbLastWrite, WbModelEntry, WbPreview, WbResult, WbState, WbStatus,
  WB_REASON_KEY, WB_REASON_MODEL, WB_REASON_NAME, WB_REASON_NONE, WB_REASON_URL,
  WORKBUDDY_ABILITY, WORKBUDDY_BUNDLE, WORKBUDDY_CONFIG_DIRS, WORKBUDDY_CONFIG_FILE,
  WORKBUDDY_ENTRY_ID, WORKBUDDY_ENTRY_VENDOR, WORKBUDDY_KEY_PREFIX,
  WORKBUDDY_LOCAL_URL_PREFIX, WORKBUDDY_SCHEME
} from '../model/ThirdParty';
import {
  compareManagedEntries, findManagedModelEntries, mergeModelEntries, staleReasonCode, WbManagedMarkers,
  WbMergeResult, workbuddyEntryIdFor
} from '../model/WorkbuddyConfig';
import { appService } from './AppService';
import { maskApiKey } from './ApiKeyService';
import { LogService } from './LogService';

const TAG: string = 'WorkBuddy';
const PREF_WORKBUDDY: string = 'modelstack_workbuddy';
const KEY_URI: string = 'fileUri';
const KEY_LAST_WRITE: string = 'lastWrite';

/** 本应用托管条目的识别锚点（vendor 为本应用名称「infiniLLM推理器」，兼容密钥+本机地址与旧前缀） */
function managedMarkers(): WbManagedMarkers {
  return {
    keyPrefix: WORKBUDDY_KEY_PREFIX,
    localUrlPrefix: WORKBUDDY_LOCAL_URL_PREFIX,
    appVendor: WORKBUDDY_ENTRY_VENDOR,
    legacyId: WORKBUDDY_ENTRY_ID
  };
}

interface Prepared {
  ok: boolean;
  code: string;
  message: string;
  text: string;
  existed: boolean;
}

interface StaleCheck {
  stale: boolean;
  reasonCode: string;
}

/** 常见文件系统错误码 → 用户可读结论 */
function describeFsError(err: BusinessError): string {
  switch (err.code) {
    case 13900002:
      return '文件不存在';
    case 13900012:
      return '系统沙箱不允许访问该目录（权限不足）';
    case 13900025:
      return '磁盘空间不足';
    case 13900001:
      return '系统沙箱不允许访问该目录（操作不被允许）';
    default:
      return err.message.length > 0 ? err.message : `错误码 ${err.code}`;
  }
}

/** 是否为「系统不让我们碰这个目录」一类错误 */
function isDenied(err: BusinessError): boolean {
  return err.code === 13900001 || err.code === 13900012;
}

/** 是否为「目标文件不存在」错误（兼容 HarmonyOS 13900002 / POSIX ENOENT） */
function isNotFound(err: BusinessError): boolean {
  if (err.code === 13900002 || err.code === 2) {
    return true;
  }
  const msg: string = err.message !== undefined ? err.message.toLowerCase() : '';
  return msg.indexOf('no such file') >= 0 || msg.indexOf('enoent') >= 0;
}

/** 授权对话框超时保护：系统 Picker 异常时不至于把页面卡在忙碌态 */
function withTimeout<T>(task: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let done: boolean = false;
    const timer = setTimeout(() => {
      if (!done) {
        done = true;
        reject(new Error('授权对话框超时'));
      }
    }, ms);
    task.then((value: T) => {
      if (!done) {
        done = true;
        clearTimeout(timer);
        resolve(value);
      }
    }).catch((err: BusinessError) => {
      if (!done) {
        done = true;
        clearTimeout(timer);
        reject(err);
      }
    });
  });
}

class WorkbuddyServiceClass {
  /** 探测到的配置文件路径（成功一次后缓存） */
  private resolvedPath: string = '';
  /** 系统授权后拿到的文件 URI（file://docs/…），跨启动尝试复用 */
  private authUri: string = '';
  private authStore: preferences.Preferences | null = null;
  private prepared: boolean = false;
  /** 上次成功写入的快照（授权不可用时用于乐观状态） */
  private lastWrite: WbLastWrite | null = null;
  /** 正在接入中（防重复点击/并发写） */
  private integrating: boolean = false;

  /** 启动/进入接入页时调用：读取上次授权与写入记录（失败不影响其它功能） */
  async prepare(): Promise<void> {
    if (this.prepared) {
      return;
    }
    this.prepared = true;
    const context: common.Context | null = appService.context();
    if (context === null) {
      return;
    }
    try {
      this.authStore = await preferences.getPreferences(context, PREF_WORKBUDDY);
      const uri = this.authStore.getSync(KEY_URI, '') as string;
      if (typeof uri === 'string' && uri.length > 0) {
        this.authUri = uri;
        LogService.info(TAG, `复用已授权 URI：${uri}`);
      }
      const raw = this.authStore.getSync(KEY_LAST_WRITE, '') as string;
      if (typeof raw === 'string' && raw.length > 0) {
        try {
          this.lastWrite = JSON.parse(raw) as WbLastWrite;
        } catch (err) {
          this.lastWrite = null;
        }
      }
    } catch (err) {
      LogService.warn(TAG, '读取 WorkBuddy 授权记录失败（忽略）');
    }
  }

  /** 预览：将要写入的地址 / 模型 / Key（多模型时默认模型在前，列出全部已加载模型） */
  preview(): WbPreview {
    const loaded: ModelEntry[] = appService.loadedModels();
    const defaultModel: ModelEntry | null = appService.defaultModel();
    const running: boolean = appService.serviceStatus().running;
    const names: string[] = [];
    for (const model of loaded) {
      names.push(model.name);
    }
    const reason: string = loaded.length === 0 ? '先加载一个模型' : (running ? '' : '服务未启动，接入时会自动启动');
    return {
      baseUrl: appService.baseUrl(),
      modelName: defaultModel !== null ? defaultModel.name : '',
      modelNames: names,
      apiKeyMasked: maskApiKey(appService.apiKey()),
      ready: loaded.length > 0,
      reason: reason
    };
  }

  /** WorkBuddy 是否安装：能注册 workbuddy:// 就认为已安装（需 module.json5 声明 querySchemes） */
  installed(): boolean {
    try {
      return bundleManager.canOpenLink(WORKBUDDY_SCHEME);
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `探测 WorkBuddy 失败：${error.message}`);
      return true;
    }
  }

  /** 当前是否处于接入处理中 */
  isIntegrating(): boolean {
    return this.integrating;
  }

  /** 按条目自身 model 推导期望显示名，比较单个条目的 url/Key/名称/vendor（无已加载模型分支使用） */
  private staleReasonForEntry(entry: Record<string, Object>, preview: WbPreview, apiKey: string): StaleCheck {
    const modelValue: Object | undefined = entry['model'];
    const modelName: string = typeof modelValue === 'string' ? modelValue as string : '';
    const code: string = staleReasonCode(entry, preview.modelName, preview.baseUrl,
      apiKey, modelName, WORKBUDDY_ENTRY_VENDOR);
    return { stale: code !== WB_REASON_NONE, reasonCode: code };
  }

  /** 当前已加载模型对应的全部 WorkBuddy 条目（默认模型在前，条目 id 使用模型名） */
  private expectedEntries(): WbModelEntry[] {
    const loaded: ModelEntry[] = appService.loadedModels();
    const defaultModel: ModelEntry | null = appService.defaultModel();
    const defaultId: string = defaultModel !== null ? defaultModel.id : '';
    const entries: WbModelEntry[] = [];
    for (const model of loaded) {
      entries.push(this.buildEntry(model));
    }
    // 默认模型排在最前（HttpServer.resolveModel 的空 model 回退也按此顺序）
    if (defaultId.length > 0) {
      const defaultEntryId: string = workbuddyEntryIdFor(
        defaultModel !== null ? defaultModel.name : ''
      );
      const idx: number = entries.findIndex((e: WbModelEntry) => e.id === defaultEntryId);
      if (idx > 0) {
        const picked: WbModelEntry | undefined = entries.splice(idx, 1)[0];
        if (picked !== undefined) {
          entries.unshift(picked);
        }
      }
    }
    return entries;
  }

  /** 比较上次写入记录与当前状态；多模型时按条目集合比较，旧单条记录按单条兼容 */
  private staleAgainstRecord(record: WbLastWrite, preview: WbPreview, apiKey: string): StaleCheck {
    if (preview.modelNames.length > 0) {
      const expected: WbModelEntry[] = this.expectedEntries();
      let actual: Object[] = [];
      if (record.entries !== undefined && record.entries.length > 0) {
        actual = record.entries as Object[];
      } else {
        const legacy: WbModelEntry = {
          id: record.entryId,
          // 旧版本记录缺少显示名/vendor 时留空，比较时按名称需更新处理（与旧单条逻辑一致）
          name: record.entryName !== undefined ? record.entryName : '',
          vendor: record.vendor !== undefined ? record.vendor : '',
          url: record.url,
          apiKey: record.apiKey,
          model: record.modelName,
          useCustomProtocol: false,
          supportsToolCall: false,
          supportsImages: false,
          supportsReasoning: false
        };
        actual = [legacy as Object];
      }
      const code: string = compareManagedEntries(actual, expected as Object[], apiKey);
      return { stale: code !== WB_REASON_NONE, reasonCode: code };
    }
    // 无已加载模型：不比较 model 字段，只比较地址/Key/显示名/vendor
    if (record.url !== preview.baseUrl) {
      return { stale: true, reasonCode: WB_REASON_URL };
    }
    if (apiKey.length > 0 && record.apiKey !== apiKey) {
      return { stale: true, reasonCode: WB_REASON_KEY };
    }
    if (record.entries !== undefined && record.entries.length > 0) {
      for (const entry of record.entries) {
        if (entry.name !== entry.model || entry.vendor !== WORKBUDDY_ENTRY_VENDOR) {
          return { stale: true, reasonCode: WB_REASON_NAME };
        }
      }
      return { stale: false, reasonCode: WB_REASON_NONE };
    }
    if (record.entryName !== record.modelName || record.vendor !== WORKBUDDY_ENTRY_VENDOR) {
      return { stale: true, reasonCode: WB_REASON_NAME };
    }
    return { stale: false, reasonCode: WB_REASON_NONE };
  }

  private staleDetail(reasonCode: string, preview: WbPreview): string {
    if (reasonCode === WB_REASON_MODEL) {
      if (preview.modelNames.length <= 1) {
        return `当前模型已更换为「${preview.modelName.length > 0 ? preview.modelName : '未加载'}」，点「更新接入」同步。`;
      }
      return `已加载模型或默认模型已变化（当前默认：${preview.modelName}，已加载：${preview.modelNames.join('、')}），点「更新接入」同步。`;
    }
    if (reasonCode === WB_REASON_KEY) {
      return 'API Key 已重置，点「更新接入」同步。';
    }
    if (reasonCode === WB_REASON_URL) {
      return `服务地址已变化，最新地址为 ${preview.baseUrl}，点「更新接入」同步。`;
    }
    if (reasonCode === WB_REASON_NAME) {
      return 'WorkBuddy 中的条目名称/供应商与当前配置不一致，点「同步名称」更新。';
    }
    return '';
  }

  private integratedDetail(entries: WbModelEntry[], firstModelName: string): string {
    if (entries.length <= 1) {
      return `已接入。在 WorkBuddy 的模型选择器里选择「${firstModelName}」即可使用。`;
    }
    return `已接入 ${entries.length} 个模型。在 WorkBuddy 的模型选择器里选择对应模型名即可使用。`;
  }

  /** 基于本应用托管条目的状态判定（实际文件可读时） */
  private statusFromEntries(entries: Record<string, Object>[], path: string, installed: boolean,
    authorized: boolean, preview: WbPreview): WbStatus {
    if (entries.length === 0) {
      // 用户可能已在 WorkBuddy 中删除本应用条目；清掉旧记录，避免之后授权失效时误显已接入
      if (this.lastWrite !== null) {
        void this.clearLastWrite();
      }
      return {
        state: WbState.NOT_INTEGRATED, path: path, installed: installed, authorized: authorized,
        modelName: '', reasonCode: WB_REASON_NONE,
        detail: installed ? '还没接入：点「一键接入」把已加载模型写进 WorkBuddy' : '未检测到 WorkBuddy；可复制配置手动接入'
      };
    }
    const expected: WbModelEntry[] = this.expectedEntries();
    if (expected.length > 0) {
      const reason: string = compareManagedEntries(entries as Object[], expected as Object[], appService.apiKey());
      if (reason !== WB_REASON_NONE) {
        return {
          state: WbState.STALE, path: path, installed: installed, authorized: authorized,
          modelName: preview.modelName, reasonCode: reason,
          detail: this.staleDetail(reason, preview)
        };
      }
      return {
        state: WbState.INTEGRATED, path: path, installed: installed, authorized: authorized,
        modelName: preview.modelName, reasonCode: WB_REASON_NONE,
        detail: this.integratedDetail(expected, expected[0].model)
      };
    }
    // 没有已加载模型：不比较 model，只检查地址/Key/名称是否仍匹配
    for (const entry of entries) {
      const check: StaleCheck = this.staleReasonForEntry(entry, preview, appService.apiKey());
      if (check.stale) {
        return {
          state: WbState.STALE, path: path, installed: installed, authorized: authorized,
          modelName: preview.modelName, reasonCode: check.reasonCode,
          detail: this.staleDetail(check.reasonCode, preview)
        };
      }
    }
    const entryCount: number = entries.length;
    return {
      state: WbState.INTEGRATED, path: path, installed: installed, authorized: authorized,
      modelName: preview.modelName, reasonCode: WB_REASON_NONE,
      detail: entryCount > 1
        ? `已接入 ${entryCount} 个模型。加载模型后即可继续使用。`
        : '已接入。加载模型后即可继续使用。'
    };
  }

  /** 基于实际配置文件生成状态（只有在可读时调用） */
  private statusFromFile(target: string, path: string, installed: boolean, preview: WbPreview,
    authorized: boolean): WbStatus {
    const entries: Record<string, Object>[] = this.readManagedEntries(target);
    return this.statusFromEntries(entries, path, installed, authorized, preview);
  }

  /** 当前状态：已接入 / 待接入 / 需更新 / 出错；重启后授权失效时基于上次写入记录乐观确认 */
  status(): WbStatus {
    const path: string = this.resolvePath();
    const preview: WbPreview = this.preview();
    const installed: boolean = this.installed();
    const usingUri: boolean = this.authUri.length > 0;

    if (usingUri && this.canRead(this.authUri)) {
      return this.statusFromFile(this.authUri, path, installed, preview, true);
    }
    // 没有可用授权时：先尝试直读（部分环境/设备允许），再回退到上次写入记录
    if (this.exists(path)) {
      try {
        const text: string = this.readTarget(path);
        const entries: Record<string, Object>[] = findManagedModelEntries(text, managedMarkers());
        if (entries.length > 0) {
          return this.statusFromEntries(entries, path, installed, false, preview);
        }
      } catch (err) {
        // 沙箱拒绝直接读取：继续走“上次写入记录”路径
      }
    }

    if (this.lastWrite !== null) {
      const check: StaleCheck = this.staleAgainstRecord(this.lastWrite, preview, appService.apiKey());
      if (check.stale) {
        return {
          state: WbState.STALE, path: path, installed: installed, authorized: false,
          modelName: this.lastWrite.modelName,
          reasonCode: check.reasonCode, detail: this.staleDetail(check.reasonCode, preview),
          fromRecord: true
        };
      }
      if (preview.modelNames.length > 0) {
        const recordCount: number = this.lastWrite.entries !== undefined ? this.lastWrite.entries.length : 1;
        return {
          state: WbState.INTEGRATED, path: path, installed: installed, authorized: false,
          modelName: this.lastWrite.modelName,
          reasonCode: WB_REASON_NONE,
          detail: recordCount > 1
            ? `上次写入记录显示已接入 ${recordCount} 个模型（本会话尚未重新验证）。在 WorkBuddy 中选择对应模型名；更新接入时会再次确认系统授权。`
            : `上次写入记录显示已接入（本会话尚未重新验证）。在 WorkBuddy 中选择「${this.lastWrite.modelName}」；更新接入时会再次确认系统授权。`,
          fromRecord: true
        };
      }
      // 无运行模型且记录匹配：交给页面显示“待加载模型”；状态仍保持已接入，避免误报
      return {
        state: WbState.INTEGRATED, path: path, installed: installed, authorized: false,
        modelName: this.lastWrite.modelName,
        reasonCode: WB_REASON_NONE,
        detail: '上次写入记录显示已接入（本会话尚未重新验证）。加载模型后即可继续使用；更新接入时会再次确认系统授权。',
        fromRecord: true
      };
    }

    return {
      state: WbState.NOT_INTEGRATED, path: path, installed: installed, authorized: false,
      modelName: '', reasonCode: WB_REASON_NONE,
      detail: installed ? '还没接入：点「一键接入」把已加载模型写进 WorkBuddy' : '未检测到 WorkBuddy；可复制配置手动接入'
    };
  }

  /**
   * 一键接入（UI 入口）：优先直写；沙箱拒绝/读不到时自动进入系统授权流程。
   * 授权取消 → CANCELLED，不修改配置；再次调用可重试。
   */
  async integrateSmart(): Promise<WbResult> {
    if (this.integrating) {
      return { ok: false, code: 'BUSY', message: '正在接入中，请稍候', path: this.resolvePath(), fallback: false };
    }
    this.integrating = true;
    try {
      await this.prepare();
      const first: WbResult = await this.integrate();
      if (first.ok || first.code === 'NO_MODEL' || first.code === 'SERVICE_DOWN' || first.code === 'CANCELLED' ||
        first.code === 'PARSE_FAILED' || first.code === 'VERIFY_FAILED') {
        return first;
      }
      if (first.code === 'NO_PERMISSION' || first.code === 'READ_FAILED') {
        return await this.authorizeAndIntegrate();
      }
      return first;
    } finally {
      this.integrating = false;
    }
  }

  /** 直接写入（有权限时走这条；无权限返回 NO_PERMISSION，由 integrateSmart 转授权流程） */
  async integrate(): Promise<WbResult> {
    const loaded: ModelEntry[] = appService.loadedModels();
    const path: string = this.resolvePath();
    if (loaded.length === 0) {
      return { ok: false, code: 'NO_MODEL', message: '还没有运行中的模型：先到「模型」页加载一个模型', path: path, fallback: false };
    }
    if (!appService.serviceStatus().running) {
      const started: boolean = await appService.startService();
      if (!started) {
        return { ok: false, code: 'SERVICE_DOWN', message: '本地服务启动失败：请检查端口是否被占用', path: path, fallback: false };
      }
    }
    await this.prepare();
    if (this.authUri.length > 0 && !this.canRead(this.authUri)) {
      LogService.info(TAG, '授权 URI 已失效，等待重新授权');
      this.authUri = '';
    }
    let target: string = this.authUri.length > 0 ? this.authUri : path;
    if (this.authUri.length === 0) {
      // 无授权 URI：只有能直接读取目标文件/目录时才尝试直写，否则交给授权流程
      if (!this.exists(target) && !this.reachHome()) {
        return {
          ok: false, code: 'NO_PERMISSION',
          message: '系统沙箱不允许直接访问 WorkBuddy 配置目录',
          path: path, fallback: true
        };
      }
      if (this.exists(target)) {
        try {
          this.readTarget(target);
        } catch (err) {
          const error: BusinessError = err as BusinessError;
          if (isDenied(error)) {
            return {
              ok: false, code: 'READ_FAILED',
              message: '系统沙箱不允许直接读取 WorkBuddy 配置',
              path: target, fallback: true
            };
          }
        }
      }
    }
    const entries: WbModelEntry[] = this.expectedEntries();
    if (entries.length === 0) {
      return { ok: false, code: 'NO_MODEL', message: '还没有运行中的模型：先到「模型」页加载一个模型', path: path, fallback: false };
    }
    const prep: Prepared = this.prepareWrite(target, entries);
    if (!prep.ok) {
      return { ok: false, code: prep.code, message: prep.message, path: target, fallback: true };
    }
    this.backup(target, prep.text);
    try {
      this.writeTarget(target, prep.text, prep.existed);
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.error(TAG, `写入失败：${describeFsError(error)}`);
      return {
        ok: false,
        code: isDenied(error) ? 'NO_PERMISSION' : 'WRITE_FAILED',
        message: `写入失败：${describeFsError(error)}`,
        path: target, fallback: true
      };
    }
    return this.verify(target, entries);
  }

  /**
   * 系统授权后写入：用 DocumentViewPicker.authMode 让用户确认一次，
   * 拿到 URI 后读/写该文件；授权结果持久化，之后直接复用。
   */
  async authorizeAndIntegrate(): Promise<WbResult> {
    LogService.info(TAG, '开始系统授权流程');
    const loaded: ModelEntry[] = appService.loadedModels();
    const path: string = this.resolvePath();
    if (loaded.length === 0) {
      return { ok: false, code: 'NO_MODEL', message: '还没有运行中的模型：先到「模型」页加载一个模型', path: path, fallback: false };
    }
    if (!appService.serviceStatus().running) {
      const started: boolean = await appService.startService();
      if (!started) {
        return { ok: false, code: 'SERVICE_DOWN', message: '本地服务启动失败：请检查端口是否被占用', path: path, fallback: false };
      }
    }
    await this.prepare();
    let target: string = this.authUri;
    if (target.length === 0 || !this.canRead(target)) {
      const picked: string = await this.pickAuthorization();
      if (picked.length === 0) {
        return {
          ok: false, code: 'CANCELLED',
          message: '已取消授权，未修改 WorkBuddy 配置',
          path: path, fallback: true
        };
      }
      target = this.normalizePickedUri(picked);
      await this.saveAuthUri(target);
      LogService.info(TAG, `已获得授权：${target}`);
    }
    const entries: WbModelEntry[] = this.expectedEntries();
    if (entries.length === 0) {
      return { ok: false, code: 'NO_MODEL', message: '还没有运行中的模型：先到「模型」页加载一个模型', path: path, fallback: false };
    }
    const prep: Prepared = this.prepareWrite(target, entries);
    if (!prep.ok) {
      return { ok: false, code: prep.code, message: prep.message, path: target, fallback: true };
    }
    this.backup(target, prep.text);
    try {
      this.writeTarget(target, prep.text, prep.existed);
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.error(TAG, `授权后写入失败：${describeFsError(error)}`);
      return {
        ok: false,
        code: isDenied(error) ? 'NO_PERMISSION' : 'WRITE_FAILED',
        message: `写入失败：${describeFsError(error)}`,
        path: target, fallback: true
      };
    }
    return this.verify(target, entries);
  }

  /** 打开 WorkBuddy（未安装/拉起失败时返回 false） */
  async openApp(): Promise<boolean> {
    const context: common.Context | null = appService.context();
    if (context === null) {
      return false;
    }
    const want: Want = {
      bundleName: WORKBUDDY_BUNDLE,
      abilityName: WORKBUDDY_ABILITY
    };
    try {
      await (context as common.UIAbilityContext).startAbility(want);
      return true;
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `拉起 WorkBuddy 失败：${error.message}`);
      // 兜底：通过 deep link 拉起（WorkBuddy 注册了 workbuddy://）
      try {
        await (context as common.UIAbilityContext).openLink(WORKBUDDY_SCHEME);
        return true;
      } catch (err2) {
        LogService.warn(TAG, '通过 workbuddy:// 拉起也失败');
        return false;
      }
    }
  }

  // ── 内部：授权 ───────────────────────────────────────────────────────

  /** 弹系统授权对话框：先试目标文件，失败再试它所在目录 */
  private async pickAuthorization(): Promise<string> {
    const context: common.Context | null = appService.context();
    if (context === null) {
      return '';
    }
    try {
      LogService.info(TAG, '创建 DocumentViewPicker');
      const docPicker = new picker.DocumentViewPicker(context);
      const fileOptions: picker.DocumentSelectOptions = {
        authMode: true,
        defaultFilePathUri: this.docsUri(this.resolvePath()),
        maxSelectNumber: 1,
        fileSuffixFilters: ['JSON(.json)|.json', 'All files(*.*)|.*']
      };
      try {
        LogService.info(TAG, `打开文件授权对话框：${fileOptions.defaultFilePathUri}`);
        const chosen: string[] = await withTimeout(docPicker.select(fileOptions), 120000);
        LogService.info(TAG, `文件授权返回 ${chosen.length} 项`);
        if (chosen.length > 0) {
          return chosen[0];
        }
      } catch (err) {
        const error: BusinessError = err as BusinessError;
        LogService.warn(TAG, `文件级授权失败，改试目录授权：${error.message}`);
      }
      const dirOptions: picker.DocumentSelectOptions = {
        authMode: true,
        defaultFilePathUri: this.docsUri(this.configDir()),
        selectMode: picker.DocumentSelectMode.FOLDER,
        maxSelectNumber: 1
      };
      try {
        LogService.info(TAG, `打开目录授权对话框：${dirOptions.defaultFilePathUri}`);
        const chosen: string[] = await withTimeout(docPicker.select(dirOptions), 120000);
        LogService.info(TAG, `目录授权返回 ${chosen.length} 项`);
        if (chosen.length > 0) {
          return chosen[0];
        }
      } catch (err) {
        const error: BusinessError = err as BusinessError;
        LogService.warn(TAG, `目录级授权失败：${error.message}`);
      }
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.error(TAG, `授权对话框不可用：${error.message}`);
    }
    return '';
  }

  private async saveAuthUri(uri: string): Promise<void> {
    this.authUri = uri;
    if (this.authStore === null) {
      return;
    }
    try {
      await this.authStore.put(KEY_URI, uri);
      await this.authStore.flush();
    } catch (err) {
      LogService.warn(TAG, '保存授权记录失败（本次仍可用）');
    }
  }

  private async saveLastWrite(entries: WbModelEntry[]): Promise<void> {
    if (entries.length === 0) {
      return;
    }
    const primary: WbModelEntry = entries[0];
    const record: WbLastWrite = {
      entryId: primary.id,
      modelName: primary.model,
      url: primary.url,
      apiKey: primary.apiKey,
      entryName: primary.name,
      vendor: primary.vendor,
      entries: entries,
      writtenAt: Date.now()
    };
    this.lastWrite = record;
    if (this.authStore === null) {
      return;
    }
    try {
      await this.authStore.put(KEY_LAST_WRITE, JSON.stringify(record));
      await this.authStore.flush();
    } catch (err) {
      LogService.warn(TAG, '保存 WorkBuddy 写入记录失败（本次状态仍可用）');
    }
  }

  private async clearLastWrite(): Promise<void> {
    this.lastWrite = null;
    if (this.authStore === null) {
      return;
    }
    try {
      await this.authStore.put(KEY_LAST_WRITE, '');
      await this.authStore.flush();
    } catch (err) {
      LogService.warn(TAG, '清除 WorkBuddy 写入记录失败');
    }
  }

  /** 选中的可能是目录：补上文件名；去掉 networkid 等查询串 */
  private normalizePickedUri(uri: string): string {
    const cut: number = uri.indexOf('?');
    let clean: string = cut > 0 ? uri.substring(0, cut) : uri;
    if (!clean.endsWith('.json')) {
      if (!clean.endsWith('/')) {
        clean = `${clean}/`;
      }
      clean = `${clean}${WORKBUDDY_CONFIG_FILE}`;
    }
    return clean;
  }

  private docsUri(path: string): string {
    if (path.startsWith('file://')) {
      return path;
    }
    return `file://docs${path}`;
  }

  // ── 内部：读写 ───────────────────────────────────────────────────────

  /** 生成单个待写入条目（id/name 用模型名，vendor=infiniLLM推理器，不写 api / endpoint / token 上限） */
  private buildEntry(model: ModelEntry): WbModelEntry {
    const baseUrl: string = appService.baseUrl();
    return {
      id: workbuddyEntryIdFor(model.name),
      name: model.name,
      vendor: WORKBUDDY_ENTRY_VENDOR,
      url: baseUrl,
      apiKey: appService.apiKey(),
      model: model.name,
      useCustomProtocol: false,
      supportsToolCall: true,
      supportsImages: false,
      supportsReasoning: false
    };
  }

  /** 读现有配置 → 合并本应用的全部模型条目 → 得到要写入的完整文本（不落盘）；保持原文件形态 */
  private prepareWrite(target: string, entries: WbModelEntry[]): Prepared {
    // 不可用 exists(target)（fs.accessSync）门控：HarmonyOS 授权 URI（file://docs/...）上
    // accessSync 恒返回 false，若据此跳过读取会以空配置覆盖并清空用户已有模型。
    let existed: boolean = false;
    let text: string = '';
    try {
      text = this.readTarget(target);
      existed = true;
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      if (isNotFound(error)) {
        existed = false;
        text = '';
      } else {
        return {
          ok: false,
          code: isDenied(error) ? 'NO_PERMISSION' : 'READ_FAILED',
          message: `读不到 WorkBuddy 配置：${describeFsError(error)}`,
          text: '', existed: false
        };
      }
    }
    const merged: WbMergeResult = mergeModelEntries(text, entries as Object[], managedMarkers());
    return {
      ok: merged.ok, code: merged.code, message: merged.message,
      text: merged.text, existed: existed
    };
  }

  /** 写入后回读校验；成功后记录本次写入快照（多模型条目集合与写入内容完全一致） */
  private verify(target: string, entries: WbModelEntry[]): WbResult {
    const actual: Record<string, Object>[] = this.readManagedEntries(target);
    const code: string = compareManagedEntries(actual as Object[], entries as Object[], appService.apiKey());
    if (code !== WB_REASON_NONE) {
      return {
        ok: false, code: 'VERIFY_FAILED',
        message: '写入后回读校验未通过（可能被系统截断）',
        path: target, fallback: true
      };
    }
    void this.saveLastWrite(entries);
    const modelNames: string[] = [];
    for (const entry of entries) {
      modelNames.push(entry.model);
    }
    LogService.info(TAG, `已写入 ${target}（模型 ${modelNames.join('、')}，url ${appService.baseUrl()}）`);
    const message: string = entries.length > 1
      ? `已接入 ${entries.length} 个模型：在 WorkBuddy 模型选择器里选择对应模型名`
      : `已接入：在 WorkBuddy 模型选择器里选「${entries[0].model}」`;
    return { ok: true, code: 'OK', message: message, path: target, fallback: false };
  }

  /** 读取目标文件中全部本应用托管条目（含默认条目与多模型前缀条目） */
  private readManagedEntries(target: string): Record<string, Object>[] {
    let text: string = '';
    try {
      text = this.readTarget(target);
    } catch (err) {
      return [];
    }
    return findManagedModelEntries(text, managedMarkers());
  }

  /** 目标可能是沙箱路径，也可能是授权 URI：两种都读（循环读至 EOF，防止短读截断） */
  private readTarget(target: string): string {
    try {
      return fs.readTextSync(target);
    } catch (err) {
      const file = fs.openSync(target, fs.OpenMode.READ_ONLY);
      try {
        const chunkSize: number = 64 * 1024;
        const buffer = new ArrayBuffer(chunkSize);
        const chunks: Uint8Array[] = [];
        let totalBytes: number = 0;
        let offset: number = 0;
        while (true) {
          const readLen: number = fs.readSync(file.fd, buffer, { offset: offset });
          if (readLen <= 0) {
            break;
          }
          const copy = new Uint8Array(readLen);
          copy.set(new Uint8Array(buffer, 0, readLen));
          chunks.push(copy);
          totalBytes += readLen;
          offset += readLen;
        }
        if (totalBytes <= 0) {
          return '';
        }
        const combined = new Uint8Array(totalBytes);
        let pos: number = 0;
        for (const chunk of chunks) {
          combined.set(chunk, pos);
          pos += chunk.length;
        }
        const decoder = util.TextDecoder.create('utf-8');
        return decoder.decodeToString(combined);
      } finally {
        fs.closeSync(file.fd);
      }
    }
  }

  /** 目标是沙箱路径或授权 URI：存在才 TRUNC，否则 CREATE */
  private writeTarget(target: string, text: string, existed: boolean): void {
    const flags: number = existed
      ? (fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC)
      : (fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
    const file = fs.openSync(target, flags);
    try {
      fs.writeSync(file.fd, text);
    } finally {
      fs.closeSync(file.fd);
    }
  }

  /** 备份到应用沙箱（授权 URI 模式下无法在同目录写 .bak） */
  private backup(target: string, nextText: string): void {
    const context: common.Context | null = appService.context();
    if (context === null) {
      return;
    }
    try {
      // 不论目标是路径还是授权 URI，都先尝试读取旧内容再备份；
      // 之前只在 exists(target) 为真时才读，授权 URI 场景 exists 可能为 false，导致备份被跳过。
      let previous: string = '';
      try {
        previous = this.readTarget(target);
      } catch (readErr) {
        previous = '';
      }
      if (previous.trim().length === 0 || previous === nextText) {
        return;
      }
      const backupFile = `${context.filesDir}/workbuddy-models.bak.json`;
      const file = fs.openSync(backupFile, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
      try {
        fs.writeSync(file.fd, previous);
      } finally {
        fs.closeSync(file.fd);
      }
      LogService.info(TAG, '已备份 WorkBuddy 原配置到应用沙箱');
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `备份失败（继续写入）：${describeFsError(error)}`);
    }
  }

  /** 探测配置文件路径：优先已存在的目录，其次首选路径 */
  private resolvePath(): string {
    if (this.resolvedPath.length > 0) {
      return this.resolvedPath;
    }
    const homes: string[] = this.homeDirs();
    let fallback: string = '';
    for (const home of homes) {
      for (const dir of WORKBUDDY_CONFIG_DIRS) {
        const dirPath: string = `${home}/${dir}`;
        const filePath: string = `${dirPath}/${WORKBUDDY_CONFIG_FILE}`;
        if (fallback.length === 0) {
          fallback = filePath;
        }
        if (this.exists(dirPath)) {
          this.resolvedPath = filePath;
          return filePath;
        }
      }
    }
    this.resolvedPath = fallback.length > 0 ? fallback : `/storage/Users/currentUser/${WORKBUDDY_CONFIG_DIRS[0]}/${WORKBUDDY_CONFIG_FILE}`;
    return this.resolvedPath;
  }

  private configDir(): string {
    const path: string = this.resolvePath();
    const index: number = path.lastIndexOf('/');
    return index > 0 ? path.substring(0, index) : path;
  }

  /** 用户主目录候选：currentUser 优先，其次 /storage/Users 下其它用户目录 */
  private homeDirs(): string[] {
    const homes: string[] = ['/storage/Users/currentUser'];
    try {
      for (const name of fs.listFileSync('/storage/Users')) {
        const dir: string = `/storage/Users/${name}`;
        if (name !== 'currentUser' && homes.indexOf(dir) < 0) {
          homes.push(dir);
        }
      }
    } catch (err) {
      LogService.warn(TAG, '列举 /storage/Users 失败，只用默认主目录');
    }
    return homes;
  }

  /** 主目录是否可达（沙箱判定；拿不到 /storage/Users 即视为受限） */
  private reachHome(): boolean {
    try {
      fs.listFileSync('/storage/Users');
      return true;
    } catch (err) {
      return false;
    }
  }

  /** 能否读到目标（授权 URI 的 accessSync 不可靠，以能读为准） */
  private canRead(target: string): boolean {
    try {
      this.readTarget(target);
      return true;
    } catch (err) {
      return false;
    }
  }

  private exists(target: string): boolean {
    try {
      return fs.accessSync(target);
    } catch (err) {
      return false;
    }
  }
}

export const workbuddyService: WorkbuddyServiceClass = new WorkbuddyServiceClass();
