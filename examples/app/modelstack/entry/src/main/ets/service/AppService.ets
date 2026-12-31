/*
 * infiniLLM推理器 — 应用级服务门面
 *
 * 统一编排：设置加载 → 模型库 → API Key → HTTP 服务 → 自动恢复模型。
 * 多模型语义：
 *   - 可同时加载多个模型（EngineService 按模型 id 管理）；每个模型独立停止/更新/卸载；
 *   - defaultModelId 是「默认模型」：未指定 model 的 API 请求、对话默认模型、
 *     历史 WorkBuddy 兼容条目 local-model-hub 都指向它；默认模型被停止后自动回落到其它已加载模型；
 *   - activeModelIds 持久化已加载模型集合（含自动恢复失败的条目，供下次启动重试）；
 *     显式停止/卸载会让对应模型退出该集合；
 *   - 更新模型只停止目标模型，其它已加载模型继续服务；成功后自动重新加载并恢复默认模型。
 */

import { common } from '@kit.AbilityKit';
import { wantAgent } from '@kit.AbilityKit';
import { backgroundTaskManager } from '@kit.BackgroundTasksKit';
import { BusinessError } from '@kit.BasicServicesKit';
import {
  AppSettings, MarketModelItem, ModelEntry, ModelSource, ModelState, ServiceStatus
} from '../model/Types';
import {
  DEFAULT_PORT, LISTEN_HOST, MAX_PORT, MIN_PORT, PORT_FALLBACK_SPAN
} from '../model/Constants';
import { BUNDLE_NAME } from '../model/Brand';
import { orderLoadedIds, pickDefaultModelId } from '../model/ModelPolicy';
import { gitCodeDirUrlForModel } from '../model/GitCodeDir';
import { settingsStore } from './SettingsStore';
import { modelStore } from './ModelStore';
import { engineService, EngineTransitionInfo } from './EngineService';
import { httpServer } from './HttpServer';
import { downloadManager, InstallHooks } from './DownloadManager';
import { generateApiKey } from './ApiKeyService';
import { LogService } from './LogService';

const TAG: string = 'AppService';
const ABILITY_NAME: string = 'EntryAbility';

function errorText(err: BusinessError | Error): string {
  return err.message !== undefined && err.message.length > 0 ? err.message : `${err}`;
}

class AppServiceClass {
  private appContext: common.Context | null = null;
  private settings: AppSettings | null = null;
  private backgroundRunning: boolean = false;
  private continuousTaskListenerRegistered: boolean = false;
  private initialized: boolean = false;
  private initPromise: Promise<void> | null = null;
  private lastError: string = '';
  /** 最近加载失败的模型 id 列表（成功加载/移除后清空对应项），UI 用于展示失败条并避免残留误导 */
  private failedModelList: string[] = [];
  /** 启动恢复进行期间追踪用户显式停止/卸载的模型 id，避免收尾时被 keptIds 复活 */
  private restoringActive: boolean = false;
  private userUnloadedDuringRestore: Set<string> = new Set<string>();

  isInitialized(): boolean {
    return this.initialized;
  }

  async init(context: common.Context): Promise<void> {
    if (this.initialized) {
      return;
    }
    if (this.initPromise !== null) {
      return this.initPromise;
    }
    this.initPromise = this.doInit(context);
    return this.initPromise;
  }

  private async doInit(context: common.Context): Promise<void> {
    this.appContext = context;
    this.registerContinuousTaskListener();
    engineService.setCacheDir(context.cacheDir);
    const loaded: AppSettings = await settingsStore.init(context);
    this.settings = loaded;
    await modelStore.init(context);

    if (this.settings.apiKey.length === 0) {
      this.settings = await settingsStore.patch((next: AppSettings) => {
        next.apiKey = generateApiKey();
      });
      LogService.info(TAG, '已生成默认 API Key');
    }
    if (this.settings.port < MIN_PORT || this.settings.port > MAX_PORT) {
      this.settings = await settingsStore.patch((next: AppSettings) => {
        next.port = DEFAULT_PORT;
      });
    }
    // 首版总是只监听本机回环；历史/导入配置里的其他 host/allowLan 一律忽略
    await this.startService();

    this.initialized = true;
    LogService.info(TAG, `初始化完成：模型 ${modelStore.list().length} 个，端口 ${this.settings.port}`);

    // 自动恢复上次加载的模型（可多个）：放到首帧后再触发，避免阻塞窗口出现
    if (this.settings.activeModelIds.length > 0 || this.settings.activeModelId.length > 0) {
      setTimeout(() => {
        this.restoreLoadedModels().catch((err: BusinessError) => {
          LogService.warn(TAG, `自动恢复模型异常：${errorText(err)}`);
        });
      }, 350);
    }
  }

  getSettings(): AppSettings {
    if (this.settings === null) {
      return settingsStore.current();
    }
    return this.settings;
  }

  async patchSettings(mutator: (settings: AppSettings) => void): Promise<AppSettings> {
    const next = await settingsStore.patch(mutator);
    this.settings = next;
    return next;
  }

  /** 关键设置写入：失败会抛错，调用方需回滚/提示，不能把失败当作成功 */
  async patchSettingsStrict(mutator: (settings: AppSettings) => void): Promise<AppSettings> {
    const next = await settingsStore.patchStrict(mutator);
    this.settings = next;
    return next;
  }

  /** 启动 HTTP 服务：从 settings.port 起连续尝试，成功后将实际端口写回设置（保持地址稳定） */
  async startService(): Promise<boolean> {
    if (httpServer.getStatus().running) {
      httpServer.setApiKey(this.apiKey());
      return true;
    }
    const settings: AppSettings = this.getSettings();
    const startPort: number = settings.port >= MIN_PORT && settings.port <= MAX_PORT ? settings.port : DEFAULT_PORT;
    const key: string = this.apiKey();
    const cacheDir: string = this.appContext !== null ? this.appContext.cacheDir : '';
    for (let offset = 0; offset < PORT_FALLBACK_SPAN; offset++) {
      const port: number = startPort + offset;
      if (port > MAX_PORT) {
        break;
      }
      const ok: boolean = await httpServer.start(LISTEN_HOST, port, key, cacheDir);
      if (ok) {
        if (port !== settings.port) {
          await this.patchSettings((next: AppSettings) => {
            next.port = port;
          });
          LogService.info(TAG, `端口 ${startPort} 不可用，服务已改用 ${port}`);
        }
        this.lastError = '';
        LogService.info(TAG, `推理服务已启动：${LISTEN_HOST}:${port}`);
        return true;
      }
    }
    this.lastError = httpServer.getStatus().lastError.length > 0
      ? httpServer.getStatus().lastError : '端口被占用或服务无法启动';
    LogService.error(TAG, `推理服务启动失败：${this.lastError}`);
    return false;
  }

  async ensureService(): Promise<boolean> {
    if (httpServer.getStatus().running) {
      return true;
    }
    return this.startService();
  }

  async stopService(): Promise<void> {
    await httpServer.stop();
  }

  serviceStatus(): ServiceStatus {
    return httpServer.getStatus();
  }

  serviceError(): string {
    const status: ServiceStatus = httpServer.getStatus();
    return status.lastError.length > 0 ? status.lastError : this.lastError;
  }

  /** 应用上下文（拉起 WorkBuddy / 文件授权等需要 UIAbilityContext 的场景用） */
  context(): common.Context | null {
    return this.appContext;
  }

  /** 应用缓存目录（供图片选择暂存 / 临时多模态解码使用） */
  cacheDir(): string {
    return this.appContext !== null ? this.appContext.cacheDir : '';
  }

  baseUrl(): string {
    // 始终给本机可连接地址；只有监听地址是 127.0.0.1，绝不返回 0.0.0.0
    const status: ServiceStatus = httpServer.getStatus();
    const settings: AppSettings = this.getSettings();
    const port: number = status.running && status.port > 0
      ? status.port : (settings.port > 0 ? settings.port : DEFAULT_PORT);
    return `http://127.0.0.1:${port}/v1`;
  }

  /** 侧栏/状态卡展示用的 host:port（与 baseUrl 同源） */
  hostPort(): string {
    const status: ServiceStatus = httpServer.getStatus();
    const settings: AppSettings = this.getSettings();
    const port: number = status.running && status.port > 0
      ? status.port : (settings.port > 0 ? settings.port : DEFAULT_PORT);
    return `127.0.0.1:${port}`;
  }

  apiKey(): string {
    return this.getSettings().apiKey;
  }

  /** 重置 API Key：严格落盘成功后才切换服务端 Key；失败时旧 Key 继续有效并向上抛错 */
  async regenerateApiKey(): Promise<string> {
    const nextKey: string = generateApiKey();
    const next: AppSettings = await this.patchSettingsStrict((settings: AppSettings) => {
      settings.apiKey = nextKey;
    });
    httpServer.setApiKey(next.apiKey);
    LogService.info(TAG, 'API Key 已重置（新 Key 已立即生效）');
    return next.apiKey;
  }

  models(): ModelEntry[] {
    return modelStore.list();
  }

  /** 默认模型 id：已加载模型中优先 settings.defaultModelId，失效时回落第一个已加载模型；无则空串 */
  defaultModelId(): string {
    const loadedIds: string[] = engineService.loadedModelIds();
    return pickDefaultModelId(loadedIds, this.getSettings().defaultModelId);
  }

  /** 默认模型（未指定 model 的 API 请求、对话默认、WorkBuddy 主条目使用） */
  defaultModel(): ModelEntry | null {
    const id: string = this.defaultModelId();
    if (id.length === 0) {
      return null;
    }
    const loaded: ModelEntry[] = engineService.loadedModels();
    for (const entry of loaded) {
      if (entry.id === id) {
        return entry;
      }
    }
    return null;
  }

  /** 已加载模型列表：默认模型在前，其余按装载顺序 */
  loadedModels(): ModelEntry[] {
    const loaded: ModelEntry[] = engineService.loadedModels();
    const ids: string[] = [];
    for (const entry of loaded) {
      ids.push(entry.id);
    }
    const ordered: string[] = orderLoadedIds(ids, this.defaultModelId());
    const out: ModelEntry[] = [];
    for (const id of ordered) {
      for (const entry of loaded) {
        if (entry.id === id) {
          out.push(entry);
          break;
        }
      }
    }
    return out;
  }

  loadedModelIds(): string[] {
    const out: string[] = [];
    for (const entry of this.loadedModels()) {
      out.push(entry.id);
    }
    return out;
  }

  /** 设为默认模型（必须已加载）；失败返回 false */
  async setDefaultModel(modelId: string): Promise<boolean> {
    this.lastError = '';
    if (!engineService.isLoaded(modelId)) {
      this.lastError = '模型尚未加载，不能设为默认模型';
      return false;
    }
    await this.patchSettings((settings: AppSettings) => {
      settings.defaultModelId = modelId;
      settings.activeModelId = modelId;
    });
    LogService.info(TAG, `默认模型已切换：${modelId}`);
    return true;
  }

  engineLoaded(): boolean {
    return engineService.isLoaded();
  }

  isModelLoaded(modelId: string): boolean {
    return engineService.isLoaded(modelId);
  }

  isBusy(): boolean {
    return engineService.isBusy();
  }

  isModelBusy(modelId: string): boolean {
    return engineService.isModelBusy(modelId);
  }

  isTransitioning(): boolean {
    return engineService.isTransitioning();
  }

  isModelTransitioning(modelId: string): boolean {
    return engineService.isModelTransitioning(modelId);
  }

  transitionInfo(): EngineTransitionInfo {
    return engineService.transitionInfo();
  }

  lastActionError(): string {
    return this.lastError;
  }

  /** 最近一个加载失败的模型 id（兼容单失败条展示）；没有为空串 */
  lastFailedModelId(): string {
    return this.failedModelList.length > 0 ? this.failedModelList[this.failedModelList.length - 1] : '';
  }

  /** 全部加载失败的模型 id（按发生顺序） */
  failedModelIds(): string[] {
    return this.failedModelList.slice();
  }

  private markLoadFailed(id: string): void {
    this.failedModelList = this.failedModelList.filter((item: string) => item !== id);
    this.failedModelList.push(id);
  }

  private clearLoadFailed(id: string): void {
    this.failedModelList = this.failedModelList.filter((item: string) => item !== id);
  }

  /** 最近一次成功加载的模型 id；无模型时 Hero 优先推荐它，避免退回未验证的新模型 */
  lastLoadedModelId(): string {
    return this.getSettings().lastLoadedModelId;
  }

  /** 加载成功后同步持久化：已加载集合、默认模型、最近成功加载 */
  private async afterModelLoaded(entry: ModelEntry): Promise<void> {
    const loadedIds: string[] = engineService.loadedModelIds();
    const preferred: string = this.getSettings().defaultModelId;
    const defaultId: string = pickDefaultModelId(loadedIds, preferred.length > 0 ? preferred : entry.id);
    await this.patchSettings((settings: AppSettings) => {
      settings.activeModelIds = loadedIds;
      settings.defaultModelId = defaultId;
      settings.activeModelId = defaultId;
      settings.lastLoadedModelId = entry.id;
    });
  }

  /** 停止/更新/卸载后同步持久化：已加载集合与默认模型回退 */
  private async syncLoadedSettings(): Promise<void> {
    const loadedIds: string[] = engineService.loadedModelIds();
    const preferred: string = this.getSettings().defaultModelId;
    const defaultId: string = pickDefaultModelId(loadedIds, preferred);
    await this.patchSettings((settings: AppSettings) => {
      settings.activeModelIds = loadedIds;
      settings.defaultModelId = defaultId;
      settings.activeModelId = defaultId;
    });
  }

  /** 从持久化设置中移除某个模型 id（默认模型回退到其它已加载模型） */
  private async forgetLoadedId(id: string): Promise<void> {
    await this.patchSettings((settings: AppSettings) => {
      settings.activeModelIds = settings.activeModelIds.filter((item: string) => item !== id);
      const loadedIds: string[] = engineService.loadedModelIds();
      const preferred: string = settings.defaultModelId === id ? '' : settings.defaultModelId;
      const defaultId: string = pickDefaultModelId(loadedIds, preferred);
      settings.defaultModelId = defaultId;
      settings.activeModelId = defaultId;
    });
  }

  /**
   * 加载模型（可同时加载多个）：
   *   - 引擎正在装载/卸载（全局同一时刻一个操作）时拒绝；
   *   - 已加载则幂等成功；其它模型正在推理不影响加载；
   *   - 成功后持久化已加载集合、默认模型（无默认时设为当前模型）与最近成功加载；
   *   - 失败时记录失败 id，不改变已加载集合与默认模型。
   */
  async loadModel(entry: ModelEntry): Promise<boolean> {
    this.lastError = '';
    if (this.restoringActive) {
      this.userUnloadedDuringRestore.delete(entry.id);
    }
    if (engineService.isTransitioning()) {
      this.lastError = '引擎正在加载或停止模型，请稍候';
      return false;
    }
    if (engineService.isLoaded(entry.id)) {
      this.clearLoadFailed(entry.id);
      await this.afterModelLoaded(entry);
      return true;
    }
    const ok: boolean = await engineService.loadModel(entry);
    if (!ok) {
      this.markLoadFailed(entry.id);
      this.lastError = entry.lastError.length > 0 ? entry.lastError : '模型加载失败';
      return false;
    }
    this.clearLoadFailed(entry.id);
    await this.afterModelLoaded(entry);
    void this.ensureService();
    LogService.info(TAG, `已加载模型：${entry.name}（${entry.id}）`);
    return true;
  }

  async unloadModel(entry: ModelEntry): Promise<boolean> {
    this.lastError = '';
    if (engineService.isTransitioning()) {
      this.lastError = '引擎正在加载或停止模型，请稍候';
      return false;
    }
    if (engineService.isModelBusy(entry.id)) {
      this.lastError = '模型正在处理请求，请稍候再停止';
      return false;
    }
    if (this.restoringActive) {
      this.userUnloadedDuringRestore.add(entry.id);
    }
    if (!engineService.isLoaded(entry.id)) {
      this.clearLoadFailed(entry.id);
      await this.forgetLoadedId(entry.id);
      return true;
    }
    const ok: boolean = await engineService.unloadModel(entry.id);
    if (ok) {
      this.clearLoadFailed(entry.id);
      await this.syncLoadedSettings();
      LogService.info(TAG, `已停止模型：${entry.name}`);
    } else {
      this.lastError = engineService.lastErrorMessage().length > 0
        ? engineService.lastErrorMessage() : '停止模型失败';
    }
    return ok;
  }

  /** 停止全部已加载模型：任一模型正在处理请求时整体拒绝，避免只停一半造成误判 */
  async unloadAllModels(): Promise<boolean> {
    this.lastError = '';
    if (engineService.isTransitioning()) {
      this.lastError = '引擎正在加载或停止模型，请稍候';
      return false;
    }
    const loaded: ModelEntry[] = engineService.loadedModels();
    if (this.restoringActive) {
      for (const id of this.getSettings().activeModelIds) {
        this.userUnloadedDuringRestore.add(id);
      }
      for (const entry of loaded) {
        this.userUnloadedDuringRestore.add(entry.id);
      }
    }
    if (loaded.length === 0) {
      await this.syncLoadedSettings();
      return true;
    }
    for (const entry of loaded) {
      if (engineService.isModelBusy(entry.id)) {
        this.lastError = `模型「${entry.name}」正在处理请求，请稍候再停止`;
        return false;
      }
    }
    let allOk: boolean = true;
    for (const entry of loaded) {
      const ok: boolean = await engineService.unloadModel(entry.id);
      if (!ok) {
        allOk = false;
        this.lastError = engineService.lastErrorMessage().length > 0
          ? engineService.lastErrorMessage() : '停止模型失败';
        break;
      }
      this.clearLoadFailed(entry.id);
      LogService.info(TAG, `已停止模型：${entry.name}`);
    }
    await this.syncLoadedSettings();
    return allOk;
  }

  /** 等待正在进行的装载/卸载操作结束（自动恢复时若用户刚好手动操作，避免把并发拒绝误判为加载失败） */
  private async waitTransitionIdle(): Promise<void> {
    let guard: number = 0;
    while (engineService.isTransitioning() && guard < 600) {
      await new Promise<void>((resolve: () => void) => {
        setTimeout(() => {
          resolve();
        }, 100);
      });
      guard++;
    }
  }

  /**
   * 加载模型：启动后自动恢复上次已加载的模型集合。
   *   - 默认模型优先加载（尽快可用），其余按装载顺序依次加载；
   *   - 单个模型失败不阻塞其它模型；失败条目保留在 activeModelIds 供下次启动重试；
   *   - 默认模型未能恢复时回落到第一个成功加载的模型并持久化。
   */
  private async restoreLoadedModels(): Promise<void> {
    const settings: AppSettings = this.getSettings();
    let desired: string[] = settings.activeModelIds.slice();
    if (desired.length === 0 && settings.activeModelId.length > 0) {
      desired = [settings.activeModelId];
    }
    if (desired.length === 0) {
      return;
    }
    const ordered: string[] = orderLoadedIds(desired, settings.defaultModelId);
    const initialLastLoaded: string = settings.lastLoadedModelId;
    const restoreFailedIds: string[] = [];
    let lastSuccessId: string = '';
    this.restoringActive = true;
    this.userUnloadedDuringRestore.clear();
    try {
      for (const id of ordered) {
        if (this.userUnloadedDuringRestore.has(id)) {
          continue;
        }
        const entry: ModelEntry | undefined = modelStore.find(id);
        if (entry === undefined) {
          LogService.warn(TAG, `上次运行的模型已不存在：${id}`);
          continue;
        }
        await this.waitTransitionIdle();
        if (this.userUnloadedDuringRestore.has(id) || modelStore.find(id) === undefined) {
          continue;
        }
        if (engineService.isLoaded(id)) {
          lastSuccessId = id;
          continue;
        }
        const ok: boolean = await engineService.loadModel(entry);
        if (ok) {
          this.clearLoadFailed(id);
          lastSuccessId = id;
          LogService.info(TAG, `已自动恢复模型：${entry.name}`);
        } else {
          this.markLoadFailed(id);
          restoreFailedIds.push(id);
          this.lastError = entry.lastError.length > 0 ? entry.lastError : '模型加载失败';
          LogService.warn(TAG, `自动恢复模型失败：${entry.name}：${this.lastError}`);
        }
      }
      // 恢复期间用户可能手动加载或卸载了模型：
      //   - 保留当前仍在运行的模型（含手动加载的其它模型）
      //   - 保留本次恢复失败且未被用户卸载/移除的模型（供下次启动重试）
      //   - 绝不把恢复期间用户显式停止/卸载的模型复活回 activeModelIds（HAP-20）
      const latestDefault: string = this.getSettings().defaultModelId;
      const currentLoaded: string[] = engineService.loadedModelIds();
      const mergedIds: string[] = [];
      for (const id of currentLoaded) {
        if (!this.userUnloadedDuringRestore.has(id) && mergedIds.indexOf(id) < 0) {
          mergedIds.push(id);
        }
      }
      for (const id of restoreFailedIds) {
        if (!this.userUnloadedDuringRestore.has(id) && modelStore.find(id) !== undefined &&
          mergedIds.indexOf(id) < 0) {
          mergedIds.push(id);
        }
      }
      const nextActiveIds: string[] = orderLoadedIds(mergedIds, latestDefault);
      const defaultId: string = pickDefaultModelId(currentLoaded, latestDefault);
      const latestLastLoaded: string = this.getSettings().lastLoadedModelId;
      await this.patchSettings((next: AppSettings) => {
        next.activeModelIds = nextActiveIds;
        next.defaultModelId = defaultId;
        next.activeModelId = defaultId;
        // 恢复期间用户手动加载过其它模型时保留其 lastLoadedModelId，不覆盖为用户操作之后才结束的恢复结果
        if (lastSuccessId.length > 0 && !this.userUnloadedDuringRestore.has(lastSuccessId) &&
          latestLastLoaded === initialLastLoaded) {
          next.lastLoadedModelId = lastSuccessId;
        }
      });
    } finally {
      this.restoringActive = false;
      this.userUnloadedDuringRestore.clear();
    }
  }

  /** 卸载模型文件：仅目标模型正在推理/过渡时拒绝；运行中先停止目标模型；删除目录与索引 */
  async removeModel(entry: ModelEntry): Promise<boolean> {
    this.lastError = '';
    if (engineService.isModelTransitioning(entry.id)) {
      this.lastError = '引擎正在加载或停止模型，请稍候';
      return false;
    }
    if (engineService.isModelBusy(entry.id)) {
      this.lastError = '模型正在处理请求，请稍候再卸载';
      return false;
    }
    if (this.restoringActive) {
      this.userUnloadedDuringRestore.add(entry.id);
    }
    if (engineService.isLoaded(entry.id)) {
      if (engineService.isTransitioning()) {
        this.lastError = '引擎正在加载或停止模型，请稍候';
        return false;
      }
      const ok: boolean = await this.unloadModel(entry);
      if (!ok) {
        return false;
      }
    }
    const removed: boolean = modelStore.remove(entry.id);
    if (removed) {
      this.clearLoadFailed(entry.id);
      await this.patchSettings((settings: AppSettings) => {
        settings.activeModelIds = settings.activeModelIds.filter((item: string) => item !== entry.id);
        const loadedIds: string[] = engineService.loadedModelIds();
        const preferred: string = settings.defaultModelId === entry.id ? '' : settings.defaultModelId;
        const defaultId: string = pickDefaultModelId(loadedIds, preferred);
        settings.defaultModelId = defaultId;
        settings.activeModelId = defaultId;
        if (settings.lastLoadedModelId === entry.id) {
          settings.lastLoadedModelId = '';
        }
      });
      LogService.info(TAG, `已卸载模型：${entry.name}`);
    } else {
      this.lastError = '模型不存在或已被移除';
    }
    return removed;
  }

  /** 更新失败后恢复旧模型（只在提交前确实停止过旧模型的场景调用） */
  private async recoverOldModel(oldEntry: ModelEntry, wasDefault: boolean): Promise<void> {
    const ok: boolean = await this.loadModel(oldEntry);
    if (ok) {
      if (wasDefault) {
        await this.setDefaultModel(oldEntry.id);
      }
    } else {
      LogService.warn(TAG, `恢复旧模型失败：${this.lastError}`);
    }
  }

  /**
   * 从 GitCode 目录增量安装/更新模型：
   *   - 新装：不受其它模型推理影响；
   *   - 更新：只停止目标模型（其它已加载模型继续服务），下载、暂停期间旧模型继续服务；
   *     仅在 staging 校验通过后的提交瞬间才停止目标模型并原子替换；新版本安装成功后自动重新加载
   *     （若目标模型原为默认模型则恢复默认）；提交失败/新版本加载失败则回滚旧版本；
   *   - 目标模型正在推理/过渡时拒绝；下载/替换任一步失败都不丢旧模型。
   */
  async installModel(item: MarketModelItem, dirUrl: string, version: string,
    existing: ModelEntry | null): Promise<ModelEntry> {
    return this.installModelWith(item, version, existing, (hooks: InstallHooks) =>
      downloadManager.installFromDir(item, dirUrl, version, existing, hooks));
  }

  /** 安装/更新统一流程：提交前钩子 + 新版本加载 + 失败回滚 */
  private async installModelWith(item: MarketModelItem, dirKey: string, existing: ModelEntry | null,
    startDownload: (hooks: InstallHooks) => Promise<ModelEntry>): Promise<ModelEntry> {
    this.lastError = '';
    if (existing !== null) {
      if (engineService.isModelBusy(existing.id)) {
        throw new Error('模型正在处理请求，请稍后再试');
      }
      if (engineService.isModelTransitioning(existing.id) || engineService.isTransitioning()) {
        throw new Error('引擎正在加载或停止模型，请稍后再试');
      }
    }
    const targetId: string = existing !== null ? existing.id : '';
    // 提交时动态判断：下载期间用户可能刚好把目标模型加载起来，必须在替换目录前停止它
    let unloadedForCommit: boolean = false;
    let wasDefault: boolean = false;
    let rollbackHandled: boolean = false;
    const hooks: InstallHooks = {
      beforeCommit: async (): Promise<void> => {
        unloadedForCommit = false;
        wasDefault = false;
        if (existing === null) {
          return;
        }
        if (!engineService.isLoaded(existing.id)) {
          return;
        }
        if (engineService.isModelBusy(existing.id)) {
          throw new Error('模型正在处理请求，请稍后再更新');
        }
        if (engineService.isTransitioning()) {
          throw new Error('引擎正在加载或停止模型，请稍候再更新');
        }
        wasDefault = this.defaultModelId() === existing.id;
        const ok: boolean = await engineService.unloadModel(existing.id);
        if (!ok) {
          throw new Error(engineService.lastErrorMessage().length > 0
            ? engineService.lastErrorMessage() : '停止旧模型失败');
        }
        unloadedForCommit = true;
        this.clearLoadFailed(existing.id);
        await this.syncLoadedSettings();
      }
    };
    try {
      const entry: ModelEntry = await startDownload(hooks);
      if (existing === null) {
        return entry;
      }
      if (!unloadedForCommit) {
        // 旧版本在提交时并未运行：新版本已安全落盘，可直接清理旧版本备份
        downloadManager.discardBackup(dirKey);
        return entry;
      }
      // 更新前模型在运行：尝试加载新版本（只影响目标模型，其它已加载模型继续服务）
      const reloaded: boolean = await this.loadModel(entry);
      if (reloaded) {
        if (wasDefault) {
          await this.setDefaultModel(entry.id);
        }
        downloadManager.discardBackup(dirKey);
        return entry;
      }
      // 新版本加载失败：回滚到旧版本并恢复运行，避免用户因更新而失去可用模型
      const newError: string = this.lastError.length > 0 ? this.lastError : '新版本无法加载';
      LogService.error(TAG, `更新后的模型加载失败：${newError}；开始回滚旧版本`);
      const oldEntry: ModelEntry | null = downloadManager.rollbackUpdate(dirKey, existing);
      if (oldEntry !== null) {
        rollbackHandled = true;
        const oldReloaded: boolean = await this.loadModel(oldEntry);
        if (oldReloaded && wasDefault) {
          await this.setDefaultModel(oldEntry.id);
        }
        this.lastError = oldReloaded
          ? '新版本加载失败，已恢复到旧版本并重新运行'
          : '新版本加载失败，已恢复旧版本文件，但旧版本也未能重新加载';
        LogService.warn(TAG, this.lastError);
        throw new Error(this.lastError);
      }
      // 极端情况：备份无法恢复；保留备份等待下次启动恢复，并明确告知
      rollbackHandled = true;
      this.lastError = '新版本加载失败，且旧版本恢复失败，请重试或重新下载旧版本';
      throw new Error(this.lastError);
    } catch (err) {
      const message: string = errorText(err as Error);
      if (this.lastError.length === 0) {
        this.lastError = message;
      }
      // 提交阶段失败（旧模型已停止、目录已回滚）时恢复旧模型运行；不影响其它已加载模型
      if (!rollbackHandled && unloadedForCommit && targetId.length > 0 &&
        !engineService.isLoaded(targetId) && !engineService.isTransitioning() &&
        !engineService.isModelBusy(targetId)) {
        const oldEntry: ModelEntry | undefined = modelStore.find(targetId);
        if (oldEntry !== undefined && oldEntry.state !== ModelState.ERROR) {
          LogService.warn(TAG, '更新未完成，尝试重新加载旧模型');
          void this.recoverOldModel(oldEntry, wasDefault);
        }
      }
      throw new Error(message);
    }
  }

  /** 社区刷新后同步更新标记：仅对当前可见的社区来源模型写入 latestVersion */
  syncLatestVersions(visible: MarketModelItem[], latest: Map<string, string>): void {
    for (const entry of modelStore.list()) {
      if (entry.source !== ModelSource.COMMUNITY) {
        continue;
      }
      let match: MarketModelItem | null = null;
      for (const item of visible) {
        if (item.id === entry.id) {
          match = item;
          break;
        }
      }
      if (match === null) {
        // 不在白名单或已下架：不再提示社区更新，但保留已安装模型
        modelStore.setLatestVersion(entry.id, '');
        continue;
      }
      // 老索引回填：分类只在安装时落库；缺失时用社区数据补一次并写入本地，之后不再依赖接口
      if ((entry.categories === undefined || entry.categories.length === 0) && match.categories.length > 0) {
        modelStore.setCategories(entry.id, match.categories);
      }
      // 目录增量通道模型按 MANIFEST 同步，不参与社区 zip 版本比较
      if (gitCodeDirUrlForModel(entry.enName).length > 0) {
        modelStore.setLatestVersion(entry.id, '');
        continue;
      }
      if (latest.has(entry.id)) {
        const value: string | undefined = latest.get(entry.id);
        if (value !== undefined) {
          modelStore.setLatestVersion(entry.id, value);
        }
      }
    }
  }

  /** 安装完成后立即应用已知最新版本（安装历史版本时马上出现更新入口） */
  setLatestVersion(id: string, latestVersion: string): void {
    modelStore.setLatestVersion(id, latestVersion);
  }

  /**
   * 监听系统/用户取消长时任务（API 15+）：
   * reason=1 用户删除通知栏消息，reason=2 系统取消（资源回收/业务不匹配等）。
   * 取消后同步 backgroundRunning，避免 UI 误判为仍在后台常驻。
   */
  private registerContinuousTaskListener(): void {
    if (this.continuousTaskListenerRegistered || this.appContext === null) {
      return;
    }
    try {
      backgroundTaskManager.on('continuousTaskCancel',
        (info: backgroundTaskManager.ContinuousTaskCancelInfo) => {
          this.backgroundRunning = false;
          LogService.warn(TAG,
            `后台常驻任务被取消：id=${info.id} reason=${info.reason}（本地服务可能被系统挂起）`);
        });
      this.continuousTaskListenerRegistered = true;
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `注册后台任务取消监听失败：${errorText(error)}`);
    }
  }

  /**
   * 关闭窗口 → 保持服务常驻（TASK_KEEPING 计算任务）。
   * 2in1 设备从 API 21 起申请 taskKeeping 无需 ACL，符合本机常驻 HTTP 服务的场景；
   * 原 DATA_TRANSFER 仅用于非托管上传/下载，无真实传输时会被系统一致性校验挂起。
   */
  async enterBackground(): Promise<boolean> {
    if (this.backgroundRunning) {
      return true;
    }
    if (this.appContext === null) {
      return false;
    }
    this.registerContinuousTaskListener();
    try {
      const info: wantAgent.WantAgentInfo = {
        wants: [{
          bundleName: BUNDLE_NAME,
          abilityName: ABILITY_NAME
        }],
        actionType: wantAgent.OperationType.START_ABILITY,
        requestCode: 0,
        actionFlags: [wantAgent.WantAgentFlags.UPDATE_PRESENT_FLAG]
      };
      const agent = await wantAgent.getWantAgent(info);
      await backgroundTaskManager.startBackgroundRunning(this.appContext,
        backgroundTaskManager.BackgroundMode.TASK_KEEPING, agent);
      this.backgroundRunning = true;
      LogService.info(TAG, '已进入后台常驻模式（TASK_KEEPING 持续任务）');
      return true;
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `后台常驻启动失败：code=${error.code} ${errorText(error)}（服务仍在运行，系统可能回收）`);
      return false;
    }
  }

  async leaveBackground(): Promise<void> {
    if (!this.backgroundRunning || this.appContext === null) {
      return;
    }
    try {
      await backgroundTaskManager.stopBackgroundRunning(this.appContext);
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `退出后台常驻失败：${errorText(error)}`);
    }
    this.backgroundRunning = false;
  }

  isBackgroundRunning(): boolean {
    return this.backgroundRunning;
  }
}

export const appService: AppServiceClass = new AppServiceClass();
