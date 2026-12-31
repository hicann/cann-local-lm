/*
 * infiniLLM推理器 — 模型页
 * 结构：头部四格统计卡（本地模型/运行中/存储占用/本地服务地址）→ 我的模型 / 模型社区 → 下载确认 / 卸载确认弹层。
 * 设计约束：主操作唯一；下载/更新按钮只对目标模型的任务禁用，其它模型可并行下载；可同时加载多个模型，
 * 每个模型的加载/停止/更新/卸载按目标模型状态保护（仅全局同一时刻一个装载/卸载操作）。
 */
import { appService } from '../service/AppService';
import { engineService } from '../service/EngineService';
import { communityClient } from '../service/CommunityClient';
import { downloadManager, isActiveDownloadState } from '../service/DownloadManager';
import {
  SCENE_COMMUNITY, SCENE_DOWNLOAD, SCENE_LOAD, explainError, ErrorExplanation
} from '../service/ErrorCatalog';
import { currentDeviceCode } from '../service/Platform';
import {
  DownloadTask, MarketModelItem, ModelEntry, ModelFileItem, ModelSource, ModelState
} from '../model/Types';
import {
  filesForMachine, isModelAllowed, isSameMachineVersion,
  sortedInstallableFiles, stripZipSuffix, versionLabel, versionLabelCompact
} from '../model/ModelPolicy';
import {
  GitCodeDirVariant, gitCodeDirUrlForModel, gitCodeDirVariantsForModel, gitCodeVersionedId
} from '../model/GitCodeDir';
import {
  formatBytes, formatBytesPrecise, formatDuration, formatPercent, formatProgressDetail
} from '../model/Format';
import { Elevation, Layout, Radius, Space, Type, Weight } from './ui/Theme';
import { AppButton, AppButtonSize, AppButtonVariant, PillBadge, EmptyState, InlineNotice } from './ui/UiKit';
import { AppButtonKind, ModalFooter, ModalFrame } from './ui/Modal';
import { AppIcon, IconView } from './ui/Icons';
import { Tone } from './ui/Tone';
import { copyText, toast } from './ui/Dialogs';

interface CommunityRow {
  item: MarketModelItem;
  files: ModelFileItem[];
  fileError: string;
  /** 拍平后的版本化 id（社区 id + 版本名），用于与已安装条目/任务精确对应 */
  rowId: string;
  /** 该行对应的 GitCode 目录地址 */
  dirUrl: string;
  /** 该行对应的版本名 */
  dirVersion: string;
}

/** @Builder 按引用传参：状态变量变化才能实时刷新统计卡片 */
interface MetricCellParams {
  label: string;
  value: string;
  icon: AppIcon;
  iconBg: Resource;
  iconColor: Resource;
  mono: boolean;
  divider: boolean;
  copyValue: string;
}

function errorText(err: Error): string {
  return err.message !== undefined && err.message.length > 0 ? err.message : `${err}`;
}

@Component
export struct ModelsPage {
  @StorageLink('modelsTab') tab: number = 1;
  @State models: ModelEntry[] = [];
  @State tasks: DownloadTask[] = [];
  @State loadedIds: string[] = [];
  @State defaultId: string = '';
  @State loadedCount: number = 0;
  @State storageText: string = '0 B';
  @State hostPortText: string = '';
  @State busyIds: string[] = [];
  @State transitioning: boolean = false;
  @State transitionModelId: string = '';
  @State failedId: string = '';
  @State failedName: string = '';
  @State failedRaw: string = '';
  // 用户手动关闭失败提示后记住该模型；用 AppStorage 持久化，切换侧边栏 tab 重建页面后仍保持
  // 再次尝试加载时清除，避免提示被永久吞掉
  @StorageLink('dismissedFailedModelId') failedDismissedId: string = '';
  @State noticeTitle: string = '';
  @State noticeMessage: string = '';
  @State noticeDetail: string = '';
  @State communityRows: CommunityRow[] = [];
  @State communityState: string = 'loading';
  @State communityError: string = '';
  @State startingIds: string[] = [];
  @State contentW: number = 1000;

  // 下载确认弹层
  @State downloadOpen: boolean = false;
  @State dName: string = '';
  @State dVersion: string = '';
  @State dDirUrl: string = '';
  @State dUpdating: boolean = false;
  @State dSubmitting: boolean = false;
  private dItem: MarketModelItem | null = null;
  private dExisting: ModelEntry | null = null;

  // 卸载确认弹层
  @State uninstallOpen: boolean = false;
  @State uName: string = '';
  @State uSizeText: string = '';
  @State uLoaded: boolean = false;
  @State uProcessing: boolean = false;
  @State uError: string = '';

  private uEntry: ModelEntry | null = null;
  private latestByModel: Map<string, string> = new Map<string, string>();
  private communityRunId: number = 0;
  private alive: boolean = true;
  private timerId: number = -1;

  aboutToAppear(): void {
    this.alive = true;
    if (appService.models().length === 0) {
      this.tab = 1;
    }
    this.refreshRuntime();
    this.loadCommunity();
    this.timerId = setInterval(() => {
      this.refreshRuntime();
    }, 500);
  }

  aboutToDisappear(): void {
    this.alive = false;
    if (this.timerId >= 0) {
      clearInterval(this.timerId);
      this.timerId = -1;
    }
  }

  // ── 状态刷新 ───────────────────────────────────────────────────────────

  private refreshRuntime(): void {
    const loadedList: ModelEntry[] = appService.loadedModels();
    this.loadedIds = appService.loadedModelIds();
    this.defaultId = appService.defaultModelId();
    this.loadedCount = loadedList.length;
    const busyIds: string[] = [];
    for (const item of loadedList) {
      if (engineService.isModelBusy(item.id)) {
        busyIds.push(item.id);
      }
    }
    this.busyIds = busyIds;

    const list: ModelEntry[] = appService.models().slice();
    // 默认模型在前，其余已加载模型按装载顺序，未加载模型按安装时间倒序
    list.sort((a: ModelEntry, b: ModelEntry) => {
      const ai: number = this.loadedIds.indexOf(a.id);
      const bi: number = this.loadedIds.indexOf(b.id);
      if (ai >= 0 && bi >= 0) {
        return ai - bi;
      }
      if (ai >= 0) {
        return -1;
      }
      if (bi >= 0) {
        return 1;
      }
      return b.installedAt - a.installedAt;
    });
    this.models = list;
    this.tasks = downloadManager.list().slice();

    // 头部统计卡片数据
    let totalBytes: number = 0;
    for (const item of list) {
      totalBytes += item.size;
    }
    this.storageText = formatBytes(totalBytes);
    this.hostPortText = appService.hostPort();

    this.transitioning = engineService.isTransitioning();
    this.transitionModelId = this.transitioning ? engineService.transitionInfo().modelId : '';

    const failedKey: string = appService.lastFailedModelId();
    if (failedKey.length > 0 && failedKey !== this.failedDismissedId) {
      const failed: ModelEntry | null = this.findModel(failedKey);
      if (failed !== null) {
        this.failedId = failed.id;
        this.failedName = failed.name;
        this.failedRaw = failed.lastError;
      } else {
        this.failedId = '';
      }
    } else {
      this.failedId = '';
      this.failedName = '';
      this.failedRaw = '';
    }

    // 任务一旦真正出现，就不再需要“正在启动”的占位锁
    if (this.startingIds.length > 0) {
      this.startingIds = this.startingIds.filter((id: string) => this.activeTaskFor(id) === null);
    }
  }

  private findModel(id: string): ModelEntry | null {
    for (const entry of this.models) {
      if (entry.id === id) {
        return entry;
      }
    }
    return null;
  }

  private taskFor(id: string): DownloadTask | null {
    for (const task of this.tasks) {
      if (task.id === id) {
        return task;
      }
    }
    return null;
  }

  private activeTaskFor(id: string): DownloadTask | null {
    const task: DownloadTask | null = this.taskFor(id);
    return task !== null && isActiveDownloadState(task.state) ? task : null;
  }

  /** 该模型自身是否有进行中的下载/安装任务（不影响其它模型并行下载） */
  private downloadLockedFor(id: string): boolean {
    return this.activeTaskFor(id) !== null || this.startingIds.indexOf(id) >= 0;
  }

  private clearStarting(id: string): void {
    this.startingIds = this.startingIds.filter((value: string) => value !== id);
  }

  private versionText(entry: ModelEntry): string {
    if (entry.source === ModelSource.LOCAL) {
      return '本地导入';
    }
    return versionLabel(entry.version);
  }

  private updateAvailable(entry: ModelEntry): boolean {
    return entry.source === ModelSource.COMMUNITY && entry.latestVersion.length > 0 &&
      entry.latestVersion !== entry.version && isSameMachineVersion(entry.version, entry.latestVersion);
  }

  private descOf(entry: ModelEntry): string {
    if (entry.source === ModelSource.LOCAL) {
      // 本地导入模型不显示描述文案，说明由分类标签与来源元信息承担
      return '';
    }
    if (entry.description.length > 0 && entry.description !== entry.name) {
      return entry.description;
    }
    return '';
  }

  private descOfItem(item: MarketModelItem): string {
    if (item.description.length > 0 && item.description !== item.name) {
      return item.description;
    }
    if (item.categories.length > 0) {
      return item.categories.join(' / ');
    }
    return '来自Matrix社区';
  }

  private myModelMeta(entry: ModelEntry): string {
    let base: string;
    if (entry.source === ModelSource.LOCAL) {
      // “本地模型 · 本地导入”重复，安装本机的模型只需表明来源
      base = `${formatBytes(entry.size)} · 本地模型`;
    } else {
      // 日期来自版本包名，显式标注"版本"避免用户误以为是安装/更新时间
      base = `${formatBytes(entry.size)} · 版本 ${versionLabelCompact(entry.version)}`;
    }
    if (this.isLoadedId(entry.id)) {
      const loadMs: number = engineService.loadDurationMs(entry.id);
      if (loadMs > 0) {
        return `${base} · 加载耗时 ${formatDuration(loadMs)}`;
      }
    }
    return base;
  }

  /** 为一个版本构造独立的社区行条目：id 版本化，名称保持社区原名 */
  private variantItem(item: MarketModelItem, rowId: string): MarketModelItem {
    return {
      id: rowId,
      name: item.name,
      enName: item.enName,
      description: item.description,
      license: item.license,
      downloads: item.downloads,
      favors: item.favors,
      views: item.views,
      updateTime: item.updateTime,
      organization: item.organization,
      categories: item.categories,
      repository: item.repository,
      files: item.files,
      filesLoading: item.filesLoading,
      filesLoaded: item.filesLoaded
    };
  }

  private communityMeta(row: CommunityRow): string {
    if (row.fileError.length > 0) {
      return '文件信息获取失败';
    }
    if (row.files.length === 0) {
      return '暂无可下载文件';
    }
    // 大小后接该行版本名（拍平后每行一个版本），再接更新日期
    const namePart: string = row.dirVersion.length > 0
      ? row.dirVersion : stripZipSuffix(row.files[0].name);
    const datePart: string = row.item.updateTime.length >= 10
      ? ` 更新于 ${row.item.updateTime.substring(0, 10)}` : '';
    return `${formatBytesPrecise(row.files[0].size)} · ${namePart}${datePart}`;
  }

  private isLoadedId(id: string): boolean {
    return this.loadedIds.indexOf(id) >= 0;
  }

  private isDefaultId(id: string): boolean {
    return this.defaultId.length > 0 && this.defaultId === id;
  }

  private modelBusy(id: string): boolean {
    return this.busyIds.indexOf(id) >= 0;
  }

  private transitionFor(id: string): boolean {
    return this.transitioning && this.transitionModelId === id;
  }

  /** 全局同一时刻仅一个装载/卸载操作：加载按钮在任意过渡期间禁用 */
  private canLoadEntry(entry: ModelEntry): boolean {
    if (this.transitioning) {
      return false;
    }
    return entry.state !== ModelState.LOADING && entry.state !== ModelState.UNLOADING;
  }

  /** 停止只受目标模型自身的在飞请求与全局过渡影响，其他模型在推理不影响停止本模型 */
  private canStopEntry(entry: ModelEntry): boolean {
    return !this.transitioning && !this.modelBusy(entry.id);
  }

  /** 更新：任意装载/卸载过渡、目标模型自身忙/下载中时禁用；其他模型忙不影响更新目标模型 */
  private canUpdateEntry(entry: ModelEntry): boolean {
    if (this.transitioning || this.downloadLockedFor(entry.id) || this.modelBusy(entry.id)) {
      return false;
    }
    return true;
  }

  /** 卸载：目标模型自身忙/过渡时禁用；已加载目标在任意过渡期间禁用（需先停止） */
  private canUninstallEntry(entry: ModelEntry): boolean {
    if (this.transitionFor(entry.id) || this.modelBusy(entry.id)) {
      return false;
    }
    if (this.isLoadedId(entry.id)) {
      return !this.transitioning;
    }
    return true;
  }

  private canOpenDownload(existing: ModelEntry | null): boolean {
    if (existing === null) {
      return true;
    }
    return this.canUpdateEntry(existing);
  }

  private runtimeKey(): string {
    return `${this.loadedIds.join(',')}|${this.defaultId}|${this.busyIds.join(',')}|` +
      `${this.transitioning}|${this.transitionModelId}`;
  }

  private myRowKey(entry: ModelEntry): string {
    const task: DownloadTask | null = this.taskFor(entry.id);
    const pct: number = task !== null && task.totalBytes > 0
      ? Math.floor(task.downloadedBytes * 100 / task.totalBytes) : 0;
    return `${entry.id}|${entry.state}|${entry.version}|${entry.latestVersion}|${this.runtimeKey()}|` +
      `${this.categoryTagsFor(entry).join(',')}|` +
      `${this.failedId === entry.id}|${this.canLoadEntry(entry)}|${this.canStopEntry(entry)}|` +
      `${this.canUpdateEntry(entry)}|${this.canUninstallEntry(entry)}|` +
      `${this.downloadLockedFor(entry.id)}|${task !== null ? task.state : ''}|${task !== null ? task.error : ''}|${pct}`;
  }

  private communityKey(row: CommunityRow): string {
    const installed: ModelEntry | null = this.findModel(row.rowId);
    const task: DownloadTask | null = this.taskFor(row.rowId);
    const pct: number = task !== null && task.totalBytes > 0
      ? Math.floor(task.downloadedBytes * 100 / task.totalBytes) : 0;
    const updateEnabled: boolean = installed !== null ? this.canUpdateEntry(installed) : true;
    return `${row.rowId}|${installed !== null ? installed.version : ''}|${installed !== null ? installed.latestVersion : ''}|` +
      `${row.fileError.length > 0 ? 'err' : 'ok'}|${this.runtimeKey()}|${updateEnabled}|${this.downloadLockedFor(row.rowId)}|` +
      `${task !== null ? task.state : ''}|${task !== null ? task.error : ''}|${pct}`;
  }

  // ── 社区加载 ───────────────────────────────────────────────────────────

  private async loadCommunity(): Promise<void> {
    const runId: number = ++this.communityRunId;
    this.communityState = 'loading';
    this.communityError = '';
    const res = await communityClient.listAllModels();
    if (runId !== this.communityRunId || !this.alive) {
      return;
    }
    if (!res.ok) {
      const exp: ErrorExplanation = explainError(res.message, SCENE_COMMUNITY);
      if (this.communityRows.length > 0) {
        // 已有列表时刷新失败不清空内容，仅提示
        this.communityState = 'ready';
        toast(exp.title);
      } else {
        this.communityState = 'error';
        this.communityError = res.message;
      }
      return;
    }
    const visible: MarketModelItem[] = [];
    for (const item of res.items) {
      // 白名单 + 二次过滤：仅展示已配置 GitCode 目录（有可下载文件）的模型；
      // 其余白名单模型保留在名单中，配置目录后自动出现。
      if (isModelAllowed(item) && gitCodeDirUrlForModel(item.enName).length > 0) {
        visible.push(item);
      }
    }
    const rows: CommunityRow[] = [];
    const shown: MarketModelItem[] = [];
    const latestMap: Map<string, string> = new Map<string, string>();
    const deviceCode: string = currentDeviceCode();
    if (deviceCode.length === 0) {
      console.warn('DockModels model device code unavailable; showing all versions');
    }
    for (const item of visible) {
      const variants: GitCodeDirVariant[] = gitCodeDirVariantsForModel(item.enName);
      const filesRes = await communityClient.listFiles(item.enName);
      if (runId !== this.communityRunId || !this.alive) {
        return;
      }
      // 按 GitCode 版本拍平：每个版本独立成一行，拥有独立的版本化 id 与安装目录
      for (const variant of variants) {
        const rowId: string = gitCodeVersionedId(item.id, variant.dirVersion);
        const rowItem: MarketModelItem = this.variantItem(item, rowId);
        if (filesRes.ok) {
          const sorted: ModelFileItem[] = sortedInstallableFiles(filesForMachine(filesRes.files, deviceCode));
          // 当前机型没有可安装版本时不展示该条目（如 K0200 上的 K0100-only 模型）；
          // 白名单内模型在社区上架匹配机型的包后会自动出现，无需额外改动。
          if (sorted.length === 0) {
            continue;
          }
          rows.push({
            item: rowItem, files: sorted, fileError: '',
            rowId: rowId, dirUrl: variant.dirUrl, dirVersion: variant.dirVersion
          });
          shown.push(rowItem);
          latestMap.set(rowId, stripZipSuffix(sorted[0].name));
        } else {
          rows.push({
            item: rowItem, files: [], fileError: filesRes.message,
            rowId: rowId, dirUrl: variant.dirUrl, dirVersion: variant.dirVersion
          });
          shown.push(rowItem);
        }
      }
    }
    if (runId !== this.communityRunId || !this.alive) {
      return;
    }
    this.communityRows = rows;
    this.latestByModel = latestMap;
    appService.syncLatestVersions(shown, latestMap);
    this.communityState = 'ready';
    this.refreshRuntime();
  }

  // ── 加载 / 停止 / 重试 ─────────────────────────────────────────────────

  private loadEntry(entry: ModelEntry): void {
    if (this.transitioning) {
      toast('引擎正在加载或停止模型，请稍候');
      return;
    }
    if (this.failedDismissedId === entry.id) {
      this.failedDismissedId = '';
    }
    appService.loadModel(entry).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      if (!ok) {
        toast(appService.lastActionError().length > 0 ? appService.lastActionError() : '模型加载失败');
      }
      this.refreshRuntime();
    }).catch((err: Error) => {
      if (!this.alive) {
        return;
      }
      this.refreshRuntime();
    });
  }

  private stopEntry(entry: ModelEntry): void {
    if (this.transitioning) {
      toast('引擎正在加载或停止模型，请稍候');
      return;
    }
    if (this.modelBusy(entry.id)) {
      toast('模型正在处理请求，请稍候再停止');
      return;
    }
    appService.unloadModel(entry).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      if (!ok) {
        toast(appService.lastActionError().length > 0 ? appService.lastActionError() : '停止模型失败');
      }
      this.refreshRuntime();
    }).catch((err: Error) => {
      if (this.alive) {
        toast(errorText(err));
        this.refreshRuntime();
      }
    });
  }

  private setDefault(entry: ModelEntry): void {
    appService.setDefaultModel(entry.id).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      if (ok) {
        toast(`已将 ${entry.name} 设为默认模型`);
      } else {
        toast(appService.lastActionError().length > 0 ? appService.lastActionError() : '设置默认模型失败');
      }
      this.refreshRuntime();
    }).catch((err: Error) => {
      if (this.alive) {
        toast(errorText(err));
        this.refreshRuntime();
      }
    });
  }

  private retryLoad(): void {
    const entry: ModelEntry | null = this.findModel(this.failedId);
    if (entry !== null) {
      this.loadEntry(entry);
    }
  }

  // ── 目录增量下载 / 安装 ─────────────────────────────────────────────────

  private openDownload(row: CommunityRow): void {
    const existing: ModelEntry | null = this.findModel(row.rowId);
    if (this.downloadLockedFor(row.rowId)) {
      toast('该模型正在下载，请先等待完成或取消后再试');
      return;
    }
    // 按该行对应的 GitCode 目录下载全部文件，已安装时按 MANIFEST 只补变化文件
    const dirUrl: string = row.dirUrl;
    if (dirUrl.length === 0) {
      toast('该模型暂无可下载文件');
      return;
    }
    if (existing !== null && !this.canOpenDownload(existing)) {
      if (this.modelBusy(existing.id)) {
        toast('模型正在处理请求，请稍后再更新');
      } else {
        toast('引擎正在加载或停止模型，请稍候');
      }
      return;
    }
    // 点击「下载」先弹确认框，明确告知用户已点中及下载内容，再进入实际安装
    this.dItem = row.item;
    this.dExisting = existing;
    this.dName = row.item.name;
    this.dVersion = row.dirVersion;
    this.dDirUrl = dirUrl;
    this.dUpdating = existing !== null;
    this.dSubmitting = false;
    this.downloadOpen = true;
  }

  private closeDownload(): void {
    if (this.dSubmitting) {
      return;
    }
    this.downloadOpen = false;
  }

  private confirmDownload(): void {
    if (this.dSubmitting || this.dItem === null) {
      return;
    }
    const item: MarketModelItem = this.dItem;
    const dirUrl: string = this.dDirUrl;
    const dirVersion: string = this.dVersion;
    const existing: ModelEntry | null = this.dExisting;
    this.dSubmitting = true;
    this.downloadOpen = false;
    toast(this.dUpdating ? '正在同步模型…' : '正在准备下载模型…');
    void this.runInstall(item, dirUrl, dirVersion, existing);
  }

  /** 目录增量安装/同步：进度、提示与刷新 */
  private async runInstall(item: MarketModelItem, dirUrl: string, dirVersion: string,
    existing: ModelEntry | null): Promise<void> {
    if (this.startingIds.indexOf(item.id) < 0) {
      this.startingIds = this.startingIds.concat([item.id]);
    }
    this.refreshRuntime();
    try {
      await appService.installModel(item, dirUrl, dirVersion, existing);
      if (!this.alive) {
        return;
      }
      this.clearStarting(item.id);
      this.clearNotice();
      if (existing === null) {
        this.tab = 0;
        toast('模型已安装，可加载运行');
      } else {
        toast('模型已同步');
      }
      this.refreshRuntime();
    } catch (err) {
      if (!this.alive) {
        return;
      }
      this.clearStarting(item.id);
      const raw: string = errorText(err as Error);
      const exp: ErrorExplanation = explainError(raw, SCENE_DOWNLOAD);
      this.noticeTitle = exp.title;
      this.noticeMessage = exp.advice;
      this.noticeDetail = exp.technical;
      toast(exp.title);
      this.refreshRuntime();
    }
  }

  private failureMessage(error: string): string {
    if (error.length === 0) {
      return '请重试';
    }
    const exp: ErrorExplanation = explainError(error, SCENE_DOWNLOAD);
    return exp.advice.length > 0 ? exp.advice : '请重试';
  }

  private retryFailureTask(task: DownloadTask): void {
    for (const row of this.communityRows) {
      if (row.rowId === task.id) {
        this.openDownload(row);
        return;
      }
    }
    toast('该模型当前不在可用列表中，无法重试');
  }

  private dismissTask(task: DownloadTask): void {
    downloadManager.dismiss(task.id);
    this.refreshRuntime();
  }

  private pauseTask(task: DownloadTask): void {
    downloadManager.pause(task.id);
    this.refreshRuntime();
  }

  private resumeTask(task: DownloadTask): void {
    downloadManager.resume(task.id);
    this.refreshRuntime();
  }

  private cancelTask(task: DownloadTask): void {
    downloadManager.cancel(task.id);
    this.refreshRuntime();
  }

  // ── 下载确认弹层 ───────────────────────────────────────────────────────

  @Builder
  downloadContent() {
    Column() {
      if (this.dVersion.length > 0) {
        Text(`版本：${this.dVersion}`)
          .fontSize(Type.bodySize)
          .lineHeight(Type.bodyLine)
          .fontColor($r('app.color.text_primary'))
          .width('100%')
      }
      Text(this.dUpdating
        ? '将按模型目录清单比对本地文件，仅下载变化或缺失的文件，其余直接复用；下载与校验期间当前已加载模型继续服务，提交安装时才会短暂停止并自动重新加载。'
        : '将按模型目录清单下载全部文件到本地，完成后即可加载运行。已存在且校验一致的文件会自动复用，可断点续传。')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.sm })
        .width('100%')
      Text('下载完成后需要加载验证；模型能否在本机运行取决于当前设备与系统版本的兼容性。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_tertiary'))
        .margin({ top: Space.sm })
        .width('100%')
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  downloadFooter() {
    ModalFooter({
      cancelLabel: '取消',
      confirmLabel: this.dUpdating ? '开始同步' : '确认下载',
      confirmVariant: AppButtonKind.PRIMARY,
      busy: this.dSubmitting,
      onCancel: () => {
        this.closeDownload();
      },
      onConfirm: () => {
        this.confirmDownload();
      }
    })
  }

  // ── 卸载确认弹层 ───────────────────────────────────────────────────────

  private openUninstall(entry: ModelEntry): void {
    if (!this.canUninstallEntry(entry)) {
      if (this.modelBusy(entry.id)) {
        toast('模型正在处理请求，请稍后再卸载');
      } else {
        toast('引擎正在加载或停止模型，请稍候');
      }
      return;
    }
    if (this.taskFor(entry.id) !== null) {
      toast('该模型有下载任务进行中，请先处理任务');
      return;
    }
    this.uEntry = entry;
    this.uName = entry.name;
    this.uSizeText = formatBytes(entry.size);
    this.uLoaded = this.isLoadedId(entry.id);
    this.uProcessing = false;
    this.uError = '';
    this.uninstallOpen = true;
  }

  private closeUninstall(): void {
    if (this.uProcessing) {
      return;
    }
    this.uninstallOpen = false;
  }

  private confirmUninstall(): void {
    if (this.uProcessing || this.uEntry === null) {
      return;
    }
    const entry: ModelEntry = this.uEntry;
    this.uProcessing = true;
    this.uError = '';
    appService.removeModel(entry).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      this.uProcessing = false;
      if (ok) {
        this.uninstallOpen = false;
        toast(`已卸载 ${entry.name}`);
        this.clearNotice();
        this.refreshRuntime();
        if (this.models.length === 0) {
          this.tab = 1;
        }
      } else {
        const exp: ErrorExplanation = explainError(appService.lastActionError(), 'general');
        this.uError = `${exp.title}：${exp.advice}`;
        this.refreshRuntime();
      }
    }).catch((err: Error) => {
      if (!this.alive) {
        return;
      }
      this.uProcessing = false;
      const exp: ErrorExplanation = explainError(errorText(err), 'general');
      this.uError = `${exp.title}：${exp.advice}`;
      this.refreshRuntime();
    });
  }

  private clearNotice(): void {
    this.noticeTitle = '';
    this.noticeMessage = '';
    this.noticeDetail = '';
  }

  private clearFailed(): void {
    this.failedDismissedId = this.failedId;
    this.failedId = '';
    this.failedName = '';
    this.failedRaw = '';
  }

  // ── UI：头部统计卡片 ──────────────────────────────────────────────────

  @Builder
  metricCell(params: MetricCellParams) {
    Row() {
      Column() {
        IconView({ icon: params.icon, iconSize: 20, color: params.iconColor })
      }
      .width(40)
      .height(40)
      .borderRadius(12)
      .backgroundColor(params.iconBg)
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.sm })
      .flexShrink(0)

      Column() {
        Text(params.label)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
        Row() {
          Text(params.value)
            .fontSize(params.mono ? Type.monoSize : Type.metricSize)
            .lineHeight(params.mono ? Type.monoLine : Type.metricLine)
            .fontWeight(Weight.emphasis)
            .fontFamily(params.mono ? 'monospace' : 'sans-serif')
            .fontColor($r('app.color.text_primary'))
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .layoutWeight(1)
          if (params.copyValue.length > 0) {
            Row() {
              IconView({ icon: AppIcon.COPY, iconSize: 14, color: $r('app.color.text_secondary') })
            }
            .width(24)
            .height(24)
            .borderRadius(Radius.xs)
            .justifyContent(FlexAlign.Center)
            .alignItems(VerticalAlign.Center)
            .margin({ left: Space.xxs })
            .onClick(() => {
              copyText(params.copyValue, '本地服务地址已复制');
            })
          }
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.xxs })
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)
    }
    .layoutWeight(1)
    .alignItems(VerticalAlign.Center)
    .padding({
      left: params.divider ? Space.lg : Space.xl,
      right: Space.sm,
      top: Space.sm,
      bottom: Space.sm
    })
    .border({ width: { left: params.divider ? 1 : 0 }, color: $r('app.color.border') })
  }

  @Builder
  metrics() {
    Column() {
      if (this.contentW >= 860) {
        Row() {
          this.metricCell({
            label: '本地模型', value: `${this.models.length}`, icon: AppIcon.MODELS,
            iconBg: $r('app.color.brand_soft'), iconColor: $r('app.color.brand'),
            mono: false, divider: false, copyValue: ''
          })
          this.metricCell({
            label: '运行中', value: `${this.loadedCount}`, icon: AppIcon.PLAY,
            iconBg: $r('app.color.success_soft'), iconColor: $r('app.color.success'),
            mono: false, divider: true, copyValue: ''
          })
          this.metricCell({
            label: '存储占用', value: this.storageText, icon: AppIcon.FOLDER,
            iconBg: $r('app.color.accent_soft'), iconColor: $r('app.color.accent'),
            mono: false, divider: true, copyValue: ''
          })
          this.metricCell({
            label: '本地服务地址', value: this.hostPortText, icon: AppIcon.CONNECT,
            iconBg: $r('app.color.info_soft'), iconColor: $r('app.color.info'),
            mono: true, divider: true, copyValue: this.hostPortText
          })
        }
        .width('100%')
      } else {
        Row() {
          this.metricCell({
            label: '本地模型', value: `${this.models.length}`, icon: AppIcon.MODELS,
            iconBg: $r('app.color.brand_soft'), iconColor: $r('app.color.brand'),
            mono: false, divider: false, copyValue: ''
          })
          this.metricCell({
            label: '运行中', value: `${this.loadedCount}`, icon: AppIcon.PLAY,
            iconBg: $r('app.color.success_soft'), iconColor: $r('app.color.success'),
            mono: false, divider: true, copyValue: ''
          })
        }
        .width('100%')
        Row() {
          this.metricCell({
            label: '存储占用', value: this.storageText, icon: AppIcon.FOLDER,
            iconBg: $r('app.color.accent_soft'), iconColor: $r('app.color.accent'),
            mono: false, divider: false, copyValue: ''
          })
          this.metricCell({
            label: '本地服务地址', value: this.hostPortText, icon: AppIcon.CONNECT,
            iconBg: $r('app.color.info_soft'), iconColor: $r('app.color.info'),
            mono: true, divider: true, copyValue: this.hostPortText
          })
        }
        .width('100%')
        .margin({ top: Space.xs })
      }
    }
    .width('100%')
    .padding({ top: Space.sm, bottom: Space.sm })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.lg)
    .shadow(Elevation.card)
  }

  @Builder
  notices() {
    if (this.noticeTitle.length > 0) {
      InlineNotice({
        tone: Tone.DANGER,
        title: this.noticeTitle,
        message: this.noticeMessage,
        detail: this.noticeDetail,
        actionLabel: '知道了',
        onAction: () => {
          this.clearNotice();
        }
      })
        .margin({ top: Space.md })
    } else if (this.failedId.length > 0) {
      InlineNotice({
        tone: Tone.DANGER,
        title: `${this.failedName} 无法运行`,
        message: `${explainError(this.failedRaw, SCENE_LOAD).title}。${explainError(this.failedRaw, SCENE_LOAD).advice}`,
        detail: this.failedRaw,
        actionLabel: '重试',
        onAction: () => {
          this.retryLoad();
        },
        dismissable: true,
        onDismiss: () => {
          this.clearFailed();
        }
      })
        .margin({ top: Space.md })
    }
  }

  // ── UI：分段与列表 ─────────────────────────────────────────────────────

  @Builder
  segmentMy() {
    Row() {
      Text('我的模型')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor(this.tab === 0 ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
      Text(`${this.models.length}`)
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor(this.tab === 0 ? $r('app.color.brand') : $r('app.color.text_tertiary'))
        .margin({ left: Space.xxs })
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.tab === 0 ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.tab === 0 ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.BUTTON)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.tab === 0)
    .accessibilityText(`我的模型，共 ${this.models.length} 个`)
    .onClick(() => {
      this.tab = 0;
    })
  }

  @Builder
  segmentCommunity() {
    Row() {
      Text('模型社区')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor(this.tab === 1 ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
      if (this.communityState === 'ready') {
        Text(`${this.communityRows.length}`)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor(this.tab === 1 ? $r('app.color.brand') : $r('app.color.text_tertiary'))
          .margin({ left: Space.xxs })
      }
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.tab === 1 ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.tab === 1 ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.BUTTON)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.tab === 1)
    .accessibilityText('模型社区')
    .onClick(() => {
      this.tab = 1;
    })
  }

  @Builder
  tabsRow() {
    Row() {
      Row() {
        this.segmentMy()
        this.segmentCommunity()
      }
      .padding(4)
      .backgroundColor($r('app.color.bg_surface_alt'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.lg)

      Blank()

      if (this.tab === 1) {
        AppButton({
          label: '刷新',
          variant: AppButtonVariant.GHOST,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.REFRESH,
          loading: this.communityState === 'loading',
          enabledState: this.communityState !== 'loading',
          onTap: () => {
            this.loadCommunity();
          }
        })
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .margin({ top: Space.xl, bottom: Space.md })
  }

  @Builder
  myModelRow(entry: ModelEntry) {
    Row() {
      Column() {
        IconView({ icon: AppIcon.MODELS, iconSize: 22, color: $r('app.color.brand') })
      }
      .width(Layout.modelTile)
      .height(Layout.modelTile)
      .borderRadius(14)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.md })

      Column() {
        Row() {
          Text(entry.name)
            .fontSize(Type.titleSize)
            .lineHeight(Type.titleLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .constraintSize({ maxWidth: '62%' })
          Row() {
            if (this.isLoadedId(entry.id) && entry.state !== ModelState.UNLOADING) {
              PillBadge({ label: '运行中', tone: Tone.SUCCESS })
            }
            if (this.isDefaultId(entry.id)) {
              PillBadge({ label: '默认', tone: Tone.BRAND })
                .margin({ left: Space.xxs })
            }
            if (entry.state === ModelState.LOADING) {
              PillBadge({ label: '加载中', tone: Tone.BRAND })
                .margin({ left: Space.xxs })
            }
            if (entry.state === ModelState.UNLOADING) {
              PillBadge({ label: '停止中', tone: Tone.WARNING })
                .margin({ left: Space.xxs })
            }
            if (this.updateAvailable(entry)) {
              PillBadge({ label: '有更新', tone: Tone.WARNING })
                .margin({ left: Space.xxs })
            }
            if (entry.state === ModelState.ERROR) {
              PillBadge({ label: '加载失败', tone: Tone.DANGER })
                .margin({ left: Space.xxs })
            }
          }
          .margin({ left: Space.xs })
          .flexShrink(0)
          .alignItems(VerticalAlign.Center)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)

        if (this.descOf(entry).length > 0) {
          Text(this.descOf(entry))
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .margin({ top: Space.xxs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
        }
        if (this.categoryTagsFor(entry).length > 0) {
          Row() {
            ForEach(this.categoryTagsFor(entry), (category: string) => {
              PillBadge({ label: category, tone: Tone.BRAND })
                .margin({ right: Space.xxs })
            })
          }
          .width('100%')
          .margin({ top: Space.xxs })
        }
        Text(this.myModelMeta(entry))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .margin({ top: Space.xxs })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .width('100%')
        if (this.modelBusy(entry.id) && this.isLoadedId(entry.id)) {
          Text('正在处理请求，暂不能停止、更新或卸载')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.warning'))
            .margin({ top: Space.xxs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
        }
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)

      if (entry.state === ModelState.LOADING || entry.state === ModelState.UNLOADING) {
        Row() {
          LoadingProgress()
            .width(16)
            .height(16)
            .color($r('app.color.brand'))
            .margin({ right: Space.xs })
          Text(entry.state === ModelState.LOADING ? '正在加载…' : '正在停止…')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      } else if (this.isLoadedId(entry.id)) {
        Row() {
          if (!this.isDefaultId(entry.id)) {
            AppButton({
              label: '设为默认',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.CHECK,
              onTap: () => {
                this.setDefault(entry);
              }
            })
              .margin({ right: Space.xs })
          }
          if (this.updateAvailable(entry)) {
            AppButton({
              label: '更新',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.DOWNLOAD,
              enabledState: this.canUpdateEntry(entry),
              onTap: () => {
                const row: CommunityRow | null = this.communityRowFor(entry.id);
                if (row !== null) {
                  this.openDownload(row);
                }
              }
            })
              .margin({ right: Space.xs })
          }
          AppButton({
            label: '停止',
            variant: AppButtonVariant.SECONDARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.STOP,
            enabledState: this.canStopEntry(entry),
            onTap: () => {
              this.stopEntry(entry);
            }
          })
            .margin({ right: Space.xs })
          AppButton({
            label: '卸载',
            variant: AppButtonVariant.GHOST_DANGER,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.TRASH,
            enabledState: this.canUninstallEntry(entry),
            onTap: () => {
              this.openUninstall(entry);
            }
          })
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      } else if (entry.state === ModelState.ERROR) {
        Row() {
          AppButton({
            label: '重试',
            variant: AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.REFRESH,
            enabledState: this.canLoadEntry(entry),
            onTap: () => {
              this.loadEntry(entry);
            }
          })
            .margin({ right: Space.xs })
          if (this.updateAvailable(entry)) {
            AppButton({
              label: '更新',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.DOWNLOAD,
              enabledState: this.canUpdateEntry(entry),
              onTap: () => {
                const row: CommunityRow | null = this.communityRowFor(entry.id);
                if (row !== null) {
                  this.openDownload(row);
                }
              }
            })
              .margin({ right: Space.xs })
          }
          AppButton({
            label: '卸载',
            variant: AppButtonVariant.GHOST_DANGER,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.TRASH,
            enabledState: this.canUninstallEntry(entry),
            onTap: () => {
              this.openUninstall(entry);
            }
          })
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      } else {
        Row() {
          AppButton({
            label: '加载运行',
            variant: AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.PLAY,
            enabledState: this.canLoadEntry(entry),
            onTap: () => {
              this.loadEntry(entry);
            }
          })
            .margin({ right: Space.xs })
          if (this.updateAvailable(entry)) {
            AppButton({
              label: '更新',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.DOWNLOAD,
              enabledState: this.canUpdateEntry(entry),
              onTap: () => {
                const row: CommunityRow | null = this.communityRowFor(entry.id);
                if (row !== null) {
                  this.openDownload(row);
                }
              }
            })
              .margin({ right: Space.xs })
          }
          AppButton({
            label: '卸载',
            variant: AppButtonVariant.GHOST_DANGER,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.TRASH,
            enabledState: this.canUninstallEntry(entry),
            onTap: () => {
              this.openUninstall(entry);
            }
          })
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  private communityRowFor(id: string): CommunityRow | null {
    for (const row of this.communityRows) {
      if (row.rowId === id) {
        return row;
      }
    }
    return null;
  }

  /** 已安装模型的分类标签（安装时按社区 categoryList 全量落库）；不再依赖社区接口异步数据 */
  private categoryTagsFor(entry: ModelEntry): string[] {
    return entry.categories !== undefined ? entry.categories : [];
  }

  @Builder
  taskRow(title: string, desc: string, meta: string, task: DownloadTask) {
    Column() {
      Row() {
        Column() {
          IconView({ icon: AppIcon.MODELS, iconSize: 22, color: $r('app.color.brand') })
        }
        .width(Layout.modelTile)
        .height(Layout.modelTile)
        .borderRadius(14)
        .backgroundColor($r('app.color.brand_soft'))
        .justifyContent(FlexAlign.Center)
        .alignItems(HorizontalAlign.Center)
        .margin({ right: Space.md })

        Column() {
          Row() {
            Text(title)
              .fontSize(Type.titleSize)
              .lineHeight(Type.titleLine)
              .fontWeight(Weight.emphasis)
              .fontColor($r('app.color.text_primary'))
              .maxLines(1)
              .textOverflow({ overflow: TextOverflow.Ellipsis })
              .constraintSize({ maxWidth: '62%' })
            Row() {
              if (task.state === 'running') {
                PillBadge({ label: `${formatPercent(task.downloadedBytes, task.totalBytes)}`, tone: Tone.BRAND })
              } else if (task.state === 'paused') {
                PillBadge({ label: '已暂停', tone: Tone.WARNING })
              } else if (task.state === 'failed') {
                PillBadge({ label: '下载失败', tone: Tone.DANGER })
              } else {
                PillBadge({ label: '正在安装', tone: Tone.BRAND })
              }
            }
            .margin({ left: Space.xs })
            .flexShrink(0)
          }
          .width('100%')
          .alignItems(VerticalAlign.Center)

          if (desc.length > 0) {
            Text(desc)
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontColor($r('app.color.text_secondary'))
              .margin({ top: Space.xxs })
              .maxLines(1)
              .textOverflow({ overflow: TextOverflow.Ellipsis })
              .width('100%')
          }
          Text(meta)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
            .margin({ top: Space.xxs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
        }
        .layoutWeight(1)
        .alignItems(HorizontalAlign.Start)
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)

      if (task.state === 'failed') {
        Text(this.failureMessage(task.error))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.danger'))
          .margin({ top: Space.sm })
          .width('100%')
          .maxLines(3)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
        Row() {
          Blank()
          AppButton({
            label: '重试',
            variant: AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.REFRESH,
            onTap: () => {
              this.retryFailureTask(task);
            }
          })
            .margin({ right: Space.xs })
          AppButton({
            label: '清除',
            variant: AppButtonVariant.GHOST,
            buttonSize: AppButtonSize.SM,
            onTap: () => {
              this.dismissTask(task);
            }
          })
        }
        .width('100%')
        .margin({ top: Space.xs })
      } else if (task.state === 'installing') {
        Row() {
          LoadingProgress()
            .width(16)
            .height(16)
            .color($r('app.color.brand'))
            .margin({ right: Space.xs })
          Text('正在校验并安装，请稍候…')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.sm })
      } else {
        Progress({
          value: task.downloadedBytes,
          total: task.totalBytes > 0 ? task.totalBytes : 1,
          type: ProgressType.Linear
        })
          .width('100%')
          .height(6)
          .color($r('app.color.brand'))
          .backgroundColor($r('app.color.track'))
          .margin({ top: Space.sm })
        Row() {
          Text(formatProgressDetail(task.downloadedBytes, task.totalBytes, task.speedBytesPerSec,
            task.state === 'running'))
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .layoutWeight(1)
            .maxLines(2)
          AppButton({
            label: task.state === 'paused' ? '继续' : '暂停',
            variant: task.state === 'paused' ? AppButtonVariant.PRIMARY : AppButtonVariant.SECONDARY,
            buttonSize: AppButtonSize.SM,
            icon: task.state === 'paused' ? AppIcon.PLAY : AppIcon.PAUSE,
            onTap: () => {
              if (task.state === 'paused') {
                this.resumeTask(task);
              } else {
                this.pauseTask(task);
              }
            }
          })
            .margin({ left: Space.xs })
          AppButton({
            label: '取消',
            variant: AppButtonVariant.GHOST,
            buttonSize: AppButtonSize.SM,
            onTap: () => {
              this.cancelTask(task);
            }
          })
            .margin({ left: Space.xxs })
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.xs })
      }
    }
    .width('100%')
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  @Builder
  communityRowView(row: CommunityRow) {
    Row() {
      Column() {
        IconView({ icon: AppIcon.MODELS, iconSize: 22, color: $r('app.color.brand') })
      }
      .width(Layout.modelTile)
      .height(Layout.modelTile)
      .borderRadius(14)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.md })

      Column() {
        Row() {
          Text(row.item.name)
            .fontSize(Type.titleSize)
            .lineHeight(Type.titleLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .constraintSize({ maxWidth: '62%' })
          Row() {
            if (this.findModel(row.rowId) !== null) {
              PillBadge({ label: '已安装', tone: Tone.SUCCESS })
            }
          }
          .margin({ left: Space.xs })
          .flexShrink(0)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)

        if (row.item.description.length > 0 && row.item.description !== row.item.name) {
          Text(row.item.description)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .margin({ top: Space.xxs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
        }
        if (row.item.categories.length > 0) {
          Row() {
            ForEach(row.item.categories, (category: string) => {
              PillBadge({ label: category, tone: Tone.BRAND })
                .margin({ right: Space.xxs })
            })
          }
          .width('100%')
          .margin({ top: Space.xxs })
        }
        Text(this.communityMeta(row))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor(row.fileError.length > 0 ? $r('app.color.danger') : $r('app.color.text_tertiary'))
          .margin({ top: Space.xxs })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .width('100%')
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)

      if (row.fileError.length > 0) {
        AppButton({
          label: '重试',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.REFRESH,
          enabledState: this.communityState !== 'loading',
          onTap: () => {
            this.loadCommunity();
          }
        })
          .margin({ left: Space.sm })
      } else if (row.files.length === 0) {
        Text('暂无可下载文件')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .margin({ left: Space.sm })
      } else if (this.findModel(row.rowId) === null) {
        AppButton({
          label: this.startingIds.indexOf(row.rowId) >= 0 ? '准备中' : '下载',
          loading: this.startingIds.indexOf(row.rowId) >= 0,
          variant: AppButtonVariant.PRIMARY,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.DOWNLOAD,
          enabledState: !this.downloadLockedFor(row.rowId),
          onTap: () => {
            this.openDownload(row);
          }
        })
          .margin({ left: Space.sm })
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  @Builder
  myModelsList() {
    if (this.models.length === 0) {
      Column() {
        EmptyState({
          icon: AppIcon.MODELS,
          title: '还没有安装模型',
          message: '从模型社区下载一个模型，下载完成后会自动出现在这里。',
          actionLabel: '浏览模型社区',
          onAction: () => {
            this.tab = 1;
          }
        })
      }
      .width('100%')
      .backgroundColor($r('app.color.bg_surface'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.xl)
    } else {
      ForEach(this.models, (entry: ModelEntry) => {
        if (this.taskFor(entry.id) !== null) {
          this.taskRow(entry.name, this.descOf(entry), this.myModelMeta(entry), this.taskFor(entry.id) as DownloadTask)
        } else {
          this.myModelRow(entry)
        }
      }, (entry: ModelEntry) => this.myRowKey(entry))
    }
  }

  @Builder
  communityList() {
    if (this.communityState === 'loading') {
      Column() {
        Row() {
          LoadingProgress()
            .width(16)
            .height(16)
            .color($r('app.color.brand'))
            .margin({ right: Space.xs })
          Text('正在获取社区模型…')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
        }
        .margin({ bottom: Space.sm })
        this.skeletonRow()
        this.skeletonRow()
      }
      .width('100%')
      .alignItems(HorizontalAlign.Start)
    } else if (this.communityState === 'error') {
      Column() {
        InlineNotice({
          tone: Tone.DANGER,
          title: '无法连接模型社区',
          message: explainError(this.communityError, SCENE_COMMUNITY).advice,
          actionLabel: '重试',
          onAction: () => {
            this.loadCommunity();
          }
        })
      }
      .width('100%')
    } else if (this.communityRows.length === 0) {
      Column() {
        EmptyState({
          icon: AppIcon.SPARK,
          title: '社区暂时没有可用模型',
          message: '稍后再刷新看看。',
          actionLabel: '刷新',
          onAction: () => {
            this.loadCommunity();
          }
        })
      }
      .width('100%')
      .backgroundColor($r('app.color.bg_surface'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.xl)
    } else {
      ForEach(this.communityRows, (row: CommunityRow) => {
        if (this.taskFor(row.rowId) !== null) {
          this.taskRow(row.item.name, this.descOfItem(row.item), this.communityMeta(row),
            this.taskFor(row.rowId) as DownloadTask)
        } else {
          this.communityRowView(row)
        }
      }, (row: CommunityRow) => this.communityKey(row))
    }
  }

  @Builder
  skeletonRow() {
    Row() {
      Column()
        .width(Layout.modelTile)
        .height(Layout.modelTile)
        .borderRadius(14)
        .backgroundColor($r('app.color.track'))
        .margin({ right: Space.md })
      Column() {
        Row()
          .width('42%')
          .height(16)
          .borderRadius(6)
          .backgroundColor($r('app.color.track'))
        Row()
          .width('70%')
          .height(12)
          .borderRadius(6)
          .backgroundColor($r('app.color.track'))
          .margin({ top: Space.sm })
        Row()
          .width('56%')
          .height(12)
          .borderRadius(6)
          .backgroundColor($r('app.color.track'))
          .margin({ top: Space.xs })
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  @Builder
  uninstallContent() {
    Column() {
      Text(`将删除本机上的模型文件（${this.uSizeText}）${this.uLoaded ? '，模型正在运行，卸载前会自动停止（其它已加载模型不受影响）。' : '。'}此操作不可恢复。`)
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontColor($r('app.color.text_primary'))
        .width('100%')
      if (this.uError.length > 0) {
        InlineNotice({
          tone: Tone.DANGER,
          title: '卸载失败',
          message: this.uError
        })
          .margin({ top: Space.sm })
      }
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  uninstallFooter() {
    ModalFooter({
      cancelLabel: '取消',
      confirmLabel: '卸载',
      confirmVariant: AppButtonKind.DANGER,
      busy: this.uProcessing,
      onCancel: () => {
        this.closeUninstall();
      },
      onConfirm: () => {
        this.confirmUninstall();
      }
    })
  }

  build() {
    Stack() {
      Scroll() {
        Row() {
          Column() {
            this.metrics()
            this.notices()
            this.tabsRow()
            if (this.tab === 0) {
              this.myModelsList()
            } else {
              this.communityList()
            }
          }
          .width('100%')
          .constraintSize({ maxWidth: Layout.contentMax })
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .justifyContent(FlexAlign.Center)
        .padding({
          left: Layout.pagePadX,
          right: Layout.pagePadX,
          top: Layout.pagePadY,
          bottom: Layout.pagePadY
        })
      }
      .width('100%')
      .height('100%')
      .scrollBar(BarState.Auto)
      .edgeEffect(EdgeEffect.None)
      .align(Alignment.Top)
      if (this.downloadOpen) {
        ModalFrame({
          title: this.dUpdating ? `同步 ${this.dName}？` : `下载 ${this.dName}？`,
          maxWidth: Layout.modalConfirm,
          dismissOnScrim: false,
          showClose: !this.dSubmitting,
          onClose: () => {
            this.closeDownload();
          }
        }) {
          this.downloadContent()
          this.downloadFooter()
        }
      }
      if (this.uninstallOpen) {
        ModalFrame({
          title: `卸载 ${this.uName}？`,
          maxWidth: Layout.modalConfirm,
          dismissOnScrim: false,
          showClose: !this.uProcessing,
          onClose: () => {
            this.closeUninstall();
          }
        }) {
          this.uninstallContent()
          this.uninstallFooter()
        }
      }
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.bg_page'))
    .clip(true)
    .onAreaChange((oldValue: Area, newValue: Area) => {
      const w: number = parseFloat(`${newValue.width}`);
      if (!isNaN(w) && w > 0 && Math.abs(w - this.contentW) >= 1) {
        this.contentW = w;
      }
    })
  }
}
