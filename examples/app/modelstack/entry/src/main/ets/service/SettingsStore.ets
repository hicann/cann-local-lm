/*
 * infiniLLM推理器 — 设置存储（preferences）
 *
 * 只做「设置项 ↔ 持久化」的映射，不掺业务逻辑；apiKey 首次启动由 ApiKeyService 注入。
 */

import { preferences } from '@kit.ArkData';
import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { AppSettings, BackendKind, CloseAction, GenerationDefaults, LogLevel, OffloadMode } from '../model/Types';
import { defaultSettings, PREF_STORE } from '../model/Constants';
import { LogService } from './LogService';

const TAG: string = 'SettingsStore';

export class SettingsStore {
  private store: preferences.Preferences | null = null;
  private cache: AppSettings = defaultSettings();
  /** 串行化设置写入，避免“克隆-修改-等待写入”并发时后写覆盖先写 */
  private queue: Promise<void> = Promise.resolve();

  async init(context: common.Context): Promise<AppSettings> {
    try {
      this.store = await preferences.getPreferences(context, PREF_STORE);
      const raw = this.store.getSync('settings', '') as string;
      if (typeof raw === 'string' && raw.length > 0) {
        this.cache = this.fromJson(raw);
      }
    } catch (err) {
      LogService.error(TAG, `读取设置失败：${JSON.stringify(err)}`);
    }
    return this.cache;
  }

  current(): AppSettings {
    return this.cache;
  }

  async save(next: AppSettings): Promise<void> {
    this.cache = next;
    if (this.store === null) {
      return;
    }
    try {
      await this.store.put('settings', JSON.stringify(next));
      await this.store.flush();
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.error(TAG, `保存设置失败：${error.message}`);
    }
  }

  private enqueue(task: () => Promise<void>): Promise<void> {
    const run: Promise<void> = this.queue.then(task, task);
    this.queue = run.then(() => {
    }, () => {
    });
    return run;
  }

  async patch(mutator: (settings: AppSettings) => void): Promise<AppSettings> {
    let result: AppSettings = this.cache;
    await this.enqueue(async () => {
      const next: AppSettings = this.fromJson(JSON.stringify(this.cache));
      mutator(next);
      await this.save(next);
      result = next;
    });
    return result;
  }

  /**
   * 关键设置（如 API Key）的严格写入：写入/落盘失败会抛错，且不改内存缓存，
   * 让调用方能够回滚并把失败展示给用户，而不是把失败报告为成功。
   */
  async patchStrict(mutator: (settings: AppSettings) => void): Promise<AppSettings> {
    let result: AppSettings = this.cache;
    await this.enqueue(async () => {
      const next: AppSettings = this.fromJson(JSON.stringify(this.cache));
      mutator(next);
      if (this.store === null) {
        throw new Error('设置存储尚未就绪，请重试');
      }
      try {
        await this.store.put('settings', JSON.stringify(next));
        await this.store.flush();
      } catch (err) {
        const error: BusinessError = err as BusinessError;
        LogService.error(TAG, `保存设置失败：${error.message}`);
        throw new Error('保存设置失败，请重试');
      }
      this.cache = next;
      result = next;
    });
    return result;
  }

  /** 宽容解析：缺失字段回落到默认值，避免升级后读到旧结构直接崩 */
  private fromJson(raw: string): AppSettings {
    const fallback: AppSettings = defaultSettings();
    try {
      const parsed = JSON.parse(raw) as AppSettings;
      fallback.port = parsed.port ? parsed.port : fallback.port;
      fallback.host = parsed.host ? parsed.host : fallback.host;
      fallback.allowLan = parsed.allowLan === true;
      fallback.apiKey = parsed.apiKey ? parsed.apiKey : '';
      fallback.autoStartService = parsed.autoStartService !== false;
      fallback.closeAction = parsed.closeAction === CloseAction.EXIT ? CloseAction.EXIT : CloseAction.MINIMIZE;
      fallback.launchAtLogin = parsed.launchAtLogin === true;
      fallback.modelRoot = parsed.modelRoot ? parsed.modelRoot : '';
      fallback.logLevel = parsed.logLevel ? parsed.logLevel : LogLevel.INFO;
      // 多模型迁移：旧版本只有 activeModelId（单模型），升级后转为 activeModelIds + defaultModelId；
      // 新版本字段缺失时也做同样的宽容回落。
      fallback.activeModelIds = [];
      if (Array.isArray(parsed.activeModelIds)) {
        const ids: string[] = [];
        for (const item of parsed.activeModelIds as Object[]) {
          if (typeof item === 'string' && (item as string).length > 0 && ids.indexOf(item as string) < 0) {
            ids.push(item as string);
          }
        }
        fallback.activeModelIds = ids;
      }
      const legacyActive: string = parsed.activeModelId ? parsed.activeModelId : '';
      if (fallback.activeModelIds.length === 0 && legacyActive.length > 0) {
        fallback.activeModelIds = [legacyActive];
      }
      let defaultId: string = parsed.defaultModelId ? parsed.defaultModelId : '';
      if (defaultId.length === 0 && legacyActive.length > 0) {
        defaultId = legacyActive;
      }
      if (defaultId.length === 0 && fallback.activeModelIds.length > 0) {
        defaultId = fallback.activeModelIds[0];
      }
      if (defaultId.length > 0 && fallback.activeModelIds.indexOf(defaultId) < 0) {
        fallback.activeModelIds.push(defaultId);
      }
      fallback.defaultModelId = defaultId;
      fallback.activeModelId = defaultId;
      fallback.lastLoadedModelId = parsed.lastLoadedModelId ? parsed.lastLoadedModelId : '';
      fallback.backend = parsed.backend === BackendKind.CANN || parsed.backend === BackendKind.SYSTEM
        ? parsed.backend : BackendKind.AUTO;
      fallback.offloadMode = parsed.offloadMode === OffloadMode.ON ? OffloadMode.ON : OffloadMode.AUTO;
      if (parsed.defaults) {
        const d: GenerationDefaults = parsed.defaults;
        fallback.defaults = {
          temperature: d.temperature === undefined ? fallback.defaults.temperature : d.temperature,
          topK: d.topK === undefined ? fallback.defaults.topK : d.topK,
          topP: d.topP === undefined ? fallback.defaults.topP : d.topP,
          maxTokens: d.maxTokens === undefined ? fallback.defaults.maxTokens : d.maxTokens,
          repetitionPenalty: d.repetitionPenalty === undefined ? fallback.defaults.repetitionPenalty : d.repetitionPenalty
        };
      }
      return fallback;
    } catch (err) {
      LogService.warn(TAG, '设置 JSON 解析失败，回落默认值');
      return fallback;
    }
  }
}

export const settingsStore: SettingsStore = new SettingsStore();
