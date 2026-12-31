/*
 * infiniLLM推理器 — GitCode 目录增量下载与安全安装
 *
 * 流程：
 *   拉取目录 MANIFEST.sha256 → 按本地 SHA-256 增量规划（一致文件本地拷贝，仅下载变化文件）
 *   → 逐文件下载到 models/.installing-<id>/ 并校验 SHA-256
 *   → ModelStore.buildEntry 校验产物 → hooks.beforeCommit（如更新运行中的模型，此时才停止）
 *   → 旧目录备份为 models/.backup-<safeName>/ → staging 原子替换为正式目录
 *   → 重建索引（保留 installedAt/id/latestVersion）→ 清理备份 → 完成
 *
 * 关键约束：
 *   - 旧模型在下载、暂停、安装期间保持原样，可继续对话/服务；
 *   - 任一步失败都不丢旧模型；崩溃后的残留由 ModelStore.cleanupInterruptedInstalls() 恢复/清理；
 *   - 取消/暂停的回调竞态保护：取消优先于暂停；旧请求回调不得重造任务；
 *   - 同一模型同一时间只允许一个任务，不同模型可并行下载；空间预检会扣除其它进行中任务的预留；
 *   - 增量依据为目录内 MANIFEST.sha256：权重微调时只重新下载变化的文件。
 */

import { http } from '@kit.NetworkKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { freeBytes, requiredBytes } from './StorageSpace';
import { formatBytes } from '../model/Format';
import { DownloadTask, MarketModelItem, ModelEntry, ModelSource, ModelState } from '../model/Types';
import {
  DirPlanItem, GitCodeDirRef, parseGitCodeDirUrl
} from '../model/GitCodeDir';
import { GitCodeDirClient } from './GitCodeDirClient';
import { modelStore } from './ModelStore';
import { LogService } from './LogService';

const gitCodeDirClient: GitCodeDirClient = new GitCodeDirClient();

const TAG: string = 'Download';

export type DownloadListener = (task: DownloadTask) => void;

/** 任务是否仍占用下载/安装流程（进行中、暂停、安装） */
export function isActiveDownloadState(state: string): boolean {
  return state === 'running' || state === 'paused' || state === 'installing';
}

/** 安装钩子：在旧模型被停止/目录被替换前调用（AppService 用它卸载正在运行的旧模型） */
export interface InstallHooks {
  beforeCommit?: () => Promise<void>;
}

/** 一次安装的上下文：暂停/继续期间保留，直到完成 / 失败 / 取消 */
interface InstallContext {
  item: MarketModelItem;
  existing: ModelEntry | null;
  targetDir: string;
  stagingDir: string;
  backupDir: string;
  hooks: InstallHooks | null;
  resolve: (entry: ModelEntry) => void;
  reject: (reason: Error) => void;
  dirRef: GitCodeDirRef;
  dirPlan: DirPlanItem[];
  dirVersion: string;
  /** staging 是否已初始化：暂停后继续时保留已下载文件与分片断点，避免整包重下 */
  stagingReady: boolean;
}

/** 把 staging 目录提交为正式模型 */
interface CommitParams {
  task: DownloadTask;
  ctx: InstallContext;
  version: string;
}

function joinPath(a: string, b: string): string {
  return a.endsWith('/') ? a + b : a + '/' + b;
}

function sanitize(name: string): string {
  return name.replace(/[^a-zA-Z0-9._-]/g, '_');
}

function errorMessage(err: BusinessError | Error): string {
  return err.message !== undefined && err.message.length > 0 ? err.message : `${err}`;
}

function pathExists(path: string): boolean {
  try {
    return fs.accessSync(path);
  } catch (err) {
    return false;
  }
}

function baseName(path: string): string {
  const index: number = path.lastIndexOf('/');
  return index >= 0 ? path.substring(index + 1) : path;
}

export class DownloadManager {
  private tasks: Map<string, DownloadTask> = new Map<string, DownloadTask>();
  private listeners: DownloadListener[] = [];
  /** 每个任务可能有多个并发分片请求 */
  private requests: Map<string, http.HttpRequest[]> = new Map<string, http.HttpRequest[]>();
  private contexts: Map<string, InstallContext> = new Map<string, InstallContext>();
  /** 正在执行目录增量下载的任务；pause 据此决定等待下载器收尾还是直接置 paused */
  private activeDownloads: Set<string> = new Set<string>();
  /** 请求暂停的任务：destroy 之后由 runDirTask 统一置为 paused */
  private pausing: Set<string> = new Set<string>();
  /** 请求取消的任务：runDirTask 识别后直接退出，不再覆盖状态/二次报错 */
  private canceling: Set<string> = new Set<string>();

  subscribe(listener: DownloadListener): void {
    this.listeners.push(listener);
  }

  unsubscribe(listener: DownloadListener): void {
    const index = this.listeners.indexOf(listener);
    if (index >= 0) {
      this.listeners.splice(index, 1);
    }
  }

  list(): DownloadTask[] {
    const out: DownloadTask[] = [];
    this.tasks.forEach((task: DownloadTask) => out.push(task));
    return out;
  }

  find(id: string): DownloadTask | undefined {
    return this.tasks.get(id);
  }

  isDownloading(id: string): boolean {
    const task = this.tasks.get(id);
    return task !== undefined &&
      (task.state === 'running' || task.state === 'paused' || task.state === 'installing');
  }

  /** 重置测速采样（继续下载/从零重下时调用） */
  private resetSpeed(task: DownloadTask): void {
    task.speedBytesPerSec = 0;
    task.speedSampleAt = 0;
    task.speedSampleBytes = task.downloadedBytes;
  }

  /** 约 500ms 采样一次速度，做简单指数平滑，避免每个 chunk 抖动。仅用于 UI 展示。 */
  private sampleSpeed(task: DownloadTask, downloaded: number): void {
    const now: number = Date.now();
    if (task.speedSampleAt === 0) {
      task.speedSampleAt = now;
      task.speedSampleBytes = downloaded;
      return;
    }
    const elapsed: number = now - task.speedSampleAt;
    if (elapsed < 500) {
      return;
    }
    const delta: number = downloaded - task.speedSampleBytes;
    if (elapsed > 0 && delta >= 0) {
      const instant: number = delta * 1000 / elapsed;
      task.speedBytesPerSec = task.speedBytesPerSec > 0
        ? task.speedBytesPerSec * 0.6 + instant * 0.4 : instant;
    }
    task.speedSampleAt = now;
    task.speedSampleBytes = downloaded;
  }

  private emit(task: DownloadTask): void {
    this.tasks.set(task.id, task);
    this.notify(task);
  }

  /** 只通知监听者、不改任务表（终态/取消场景） */
  private notify(task: DownloadTask): void {
    for (const listener of this.listeners) {
      listener(task);
    }
  }

  /** 记录任务的活跃请求（分片并发时一个任务有多个） */
  private addRequest(taskId: string, request: http.HttpRequest): void {
    const list: http.HttpRequest[] | undefined = this.requests.get(taskId);
    if (list !== undefined) {
      list.push(request);
    } else {
      this.requests.set(taskId, [request]);
    }
  }

  /** 移除单个活跃请求 */
  private removeRequest(taskId: string, request: http.HttpRequest): void {
    const list: http.HttpRequest[] | undefined = this.requests.get(taskId);
    if (list === undefined) {
      return;
    }
    const index: number = list.indexOf(request);
    if (index >= 0) {
      list.splice(index, 1);
    }
    if (list.length === 0) {
      this.requests.delete(taskId);
    }
  }

  /** 销毁任务的全部活跃请求（暂停/取消/失败收尾） */
  private destroyRequests(taskId: string): void {
    const list: http.HttpRequest[] | undefined = this.requests.get(taskId);
    this.requests.delete(taskId);
    if (list === undefined) {
      return;
    }
    for (const request of list) {
      try {
        request.destroy();
      } catch (err) {
        // ignore
      }
    }
  }

  /** 清除已结束的失败任务记录（运行中/暂停中/安装中不可清除） */
  dismiss(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined) {
      return false;
    }
    if (task.state === 'running' || task.state === 'paused' || task.state === 'installing') {
      return false;
    }
    this.tasks.delete(id);
    return true;
  }

  /** 暂停下载（仅运行中可暂停；已下载分片断点保留，可继续） */
  pause(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined || task.state !== 'running') {
      return false;
    }
    if (this.pausing.has(id)) {
      return true;
    }
    this.pausing.add(id);
    this.destroyRequests(id);
    LogService.info(TAG, `暂停下载：${task.modelName}`);
    // 若已不在目录下载器执行中（请求已结束、正在进入校验/安装），无法靠请求回调唤醒下载器，直接置 paused；
    // 否则由 runDirTask 在下载器收尾后统一置为 paused（避免调度间隙的竞态）。
    if (!this.activeDownloads.has(id)) {
      this.pausing.delete(id);
      task.state = 'paused';
      this.emit(task);
    }
    return true;
  }

  /** 继续已暂停的下载（从已下载字节处 Range 续传） */
  resume(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined || task.state !== 'paused') {
      return false;
    }
    task.state = 'running';
    task.error = '';
    this.resetSpeed(task);
    this.emit(task);
    LogService.info(TAG, `继续下载：${task.modelName}（已下载 ${formatBytes(task.downloadedBytes)}）`);
    void this.runDirTask(id);
    return true;
  }

  /** 取消下载：停止请求、删除半成品；仅运行中/已暂停可取消 */
  cancel(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined) {
      return false;
    }
    if (task.state !== 'running' && task.state !== 'paused') {
      return false;
    }
    if (task.state === 'running') {
      this.canceling.add(id);
    }
    this.pausing.delete(id);
    this.destroyRequests(id);
    task.state = 'canceled';
    task.error = '';
    // 终态：先从任务表移除再通知；已完成/已取消的任务不再堆在列表里（失败任务保留原因，可清除/重试）
    this.tasks.delete(id);
    this.notify(task);
    this.finishCanceled(id);
    LogService.info(TAG, `已取消下载：${task.modelName}`);
    return true;
  }

  /** 取消后的收尾：删除 staging 并让 installFromDir() 的 Promise 结束 */
  private finishCanceled(id: string): void {
    const ctx: InstallContext | undefined = this.contexts.get(id);
    if (ctx === undefined) {
      return;
    }
    this.contexts.delete(id);
    this.removeDir(ctx.stagingDir);
    ctx.reject(new Error('已取消'));
  }

  /** 其它进行中任务已预留、但尚未占用的磁盘空间（下载剩余字节 + 安装峰值） */
  private reservedBytesForOtherTasks(excludeId: string): number {
    let reserved: number = 0;
    this.tasks.forEach((task: DownloadTask) => {
      if (task.id === excludeId || !isActiveDownloadState(task.state)) {
        return;
      }
      const remaining: number = requiredBytes(task.totalBytes) - task.downloadedBytes;
      if (remaining > 0) {
        reserved += remaining;
      }
    });
    return reserved;
  }

  /**
   * 从 GitCode 目录增量下载并安装模型。
   * 目录内 MANIFEST.sha256 作为增量依据：本地已有且 SHA-256 一致的文件不重新下载。
   * @param hooks 可选：提交前钩子（停止旧模型）。钩子抛错时本次更新失败、旧模型保留。
   */
  async installFromDir(item: MarketModelItem, dirUrl: string, version: string, existing: ModelEntry | null,
    hooks: InstallHooks | null = null): Promise<ModelEntry> {
    const taskId: string = item.id;
    const ref: GitCodeDirRef | null = parseGitCodeDirUrl(dirUrl);
    if (ref === null) {
      return Promise.reject(new Error('模型目录地址无效'));
    }
    // 同一版本化 id 只允许一个下载/安装任务；不同版本/模型可并行下载
    for (const activeTask of this.tasks.values()) {
      if (isActiveDownloadState(activeTask.state) && activeTask.id === taskId) {
        return Promise.reject(new Error('该模型正在下载，请先等待完成或取消后再试'));
      }
    }
    // 安装目录按版本名区分，使同一社区模型的多个版本可独立共存
    const dirKey: string = version.length > 0 ? version : item.enName;
    const safeName: string = sanitize(dirKey);
    const targetDir: string = joinPath(modelStore.modelRoot(), safeName);
    const stagingDir: string = joinPath(modelStore.modelRoot(), `.installing-${sanitize(taskId)}`);
    const backupDir: string = joinPath(modelStore.modelRoot(), `.backup-${safeName}`);
    const existingDir: string = existing !== null ? targetDir : '';
    const shouldStop = (): boolean => {
      return this.pausing.has(taskId) || this.canceling.has(taskId);
    };
    let plan: DirPlanItem[];
    let totalBytes: number;
    try {
      const planned = await gitCodeDirClient.plan({
        ref: ref, stagingDir: stagingDir, existingDir: existingDir, shouldStop: shouldStop
      });
      plan = planned.plan;
      totalBytes = planned.totalBytes;
    } catch (err) {
      return Promise.reject(new Error(`读取模型目录清单失败：${errorMessage(err as Error)}`));
    }
    // 空间预检（按待下载字节 + 安装峰值；增量命中文件已在本地，不占额外空间）
    const need: number = requiredBytes(totalBytes);
    const free: number = freeBytes(modelStore.downloadRoot());
    const reserved: number = this.reservedBytesForOtherTasks(taskId);
    if (free >= 0 && free - reserved < need) {
      const available: number = Math.max(0, free - reserved);
      const message: string = `存储空间不足：安装该模型需约 ${formatBytes(need)}，当前可用 ${formatBytes(available)}`;
      LogService.error(TAG, message);
      return Promise.reject(new Error(message));
    }
    const skipped: number = plan.filter((p: DirPlanItem) => p.action === 'skip').length;
    const task: DownloadTask = {
      id: taskId,
      modelName: item.name,
      enName: item.enName,
      fileName: version,
      url: dirUrl,
      totalBytes: totalBytes,
      downloadedBytes: 0,
      state: 'running',
      error: '',
      speedBytesPerSec: 0,
      speedSampleAt: 0,
      speedSampleBytes: 0
    };
    this.emit(task);
    LogService.info(TAG, `开始目录增量下载：${item.name}（${version}，待下载 ${formatBytes(totalBytes)}，复用本地 ${skipped} 个文件）`);
    return new Promise<ModelEntry>((resolve: (entry: ModelEntry) => void, reject: (reason: Error) => void) => {
      this.contexts.set(taskId, {
        item: item,
        existing: existing,
        targetDir: targetDir,
        stagingDir: stagingDir,
        backupDir: backupDir,
        hooks: hooks,
        resolve: resolve,
        reject: reject,
        dirRef: ref,
        dirPlan: plan,
        dirVersion: version,
        stagingReady: false
      });
      void this.runDirTask(taskId);
    });
  }

  /** 目录增量安装的完整生命周期：逐文件下载 → 产物校验 → 原子替换 → 索引重建 */
  private async runDirTask(taskId: string): Promise<void> {
    const ctx: InstallContext | undefined = this.contexts.get(taskId);
    const task: DownloadTask | undefined = this.tasks.get(taskId);
    if (ctx === undefined || task === undefined) {
      return;
    }
    const dirRef: GitCodeDirRef = ctx.dirRef;
    const dirPlan: DirPlanItem[] = ctx.dirPlan;
    if (task.state === 'paused') {
      return;
    }
    this.activeDownloads.add(taskId);
    let downloadError: string = '';
    try {
      // 仅首次创建 staging；暂停后继续必须保留已下载文件与 .parts.json 断点，才能 Range 续传
      if (!ctx.stagingReady) {
        this.removeDir(ctx.stagingDir);
        try {
          if (!pathExists(ctx.stagingDir)) {
            fs.mkdirSync(ctx.stagingDir, true);
          }
        } catch (err) {
          if (!pathExists(ctx.stagingDir)) {
            throw new Error(`创建安装目录失败：${errorMessage(err as Error)}`);
          }
        }
        ctx.stagingReady = true;
      }
      await gitCodeDirClient.execute({
        ref: dirRef,
        stagingDir: ctx.stagingDir,
        existingDir: ctx.existing !== null ? ctx.targetDir : '',
        shouldStop: () => this.pausing.has(taskId) || this.canceling.has(taskId) || this.tasks.get(taskId) !== task,
        addRequest: (req: http.HttpRequest) => this.addRequest(taskId, req),
        removeRequest: (req: http.HttpRequest) => this.removeRequest(taskId, req),
        onProgress: (downloaded: number, _total: number, fileLabel: string) => {
          task.downloadedBytes = downloaded;
          this.sampleSpeed(task, downloaded);
          task.fileName = fileLabel;
          this.emit(task);
        }
      }, dirPlan);
    } catch (err) {
      downloadError = `${err}`;
    } finally {
      this.activeDownloads.delete(taskId);
      this.destroyRequests(taskId);
    }
    if (downloadError.length > 0) {
      if (this.canceling.has(taskId)) {
        this.canceling.delete(taskId);
        this.pausing.delete(taskId);
        return;
      }
      if (this.pausing.has(taskId)) {
        this.pausing.delete(taskId);
        task.state = 'paused';
        this.emit(task);
        LogService.info(TAG, `已暂停：${task.modelName}（已下载 ${formatBytes(task.downloadedBytes)}）`);
        return;
      }
      this.canceling.delete(taskId);
      this.failTask(task, ctx, `下载失败：${downloadError}`, false);
      return;
    }
    this.canceling.delete(taskId);
    this.pausing.delete(taskId);
    if (task.state !== 'running' || this.tasks.get(taskId) !== task) {
      return;
    }
    await this.commitStaging({ task: task, ctx: ctx, version: ctx.dirVersion });
  }

  /** 把任务置为失败并清理上下文（保留任务表中的失败记录供 UI 显示原因与重试/清除） */
  private failTask(task: DownloadTask, ctx: InstallContext, message: string, cleanupStaging: boolean): void {
    task.state = 'failed';
    task.error = message;
    this.emit(task);
    this.contexts.delete(task.id);
    if (cleanupStaging) {
      this.removeDir(ctx.stagingDir);
    }
    LogService.error(TAG, `下载/安装失败：${task.modelName}：${message}`);
    ctx.reject(new Error(message));
  }

  /**
   * 从 staging 目录提交为正式模型。
   * 校验产物 → 提交前钩子（停止旧模型）→ 备份旧目录 → staging 原子替换 → 重建索引；
   * 任一步失败都保留旧模型。
   */
  private async commitStaging(params: CommitParams): Promise<void> {
    const task: DownloadTask = params.task;
    const ctx: InstallContext = params.ctx;
    const taskId: string = task.id;
    const version: string = params.version;

    // 3) 产物校验（staging 目录）
    const staged: ModelEntry = modelStore.buildEntry({
      id: ctx.existing !== null ? ctx.existing.id : ctx.item.id,
      name: ctx.item.name,
      enName: ctx.item.enName,
      source: ModelSource.COMMUNITY,
      license: ctx.item.license,
      organization: ctx.item.organization,
      description: ctx.item.description,
      categories: ctx.item.categories,
      dir: ctx.stagingDir,
      version: version
    });
    const missing: string[] = [];
    if (staged.prefillOmc.length === 0) {
      missing.push('prefill 图');
    }
    if (staged.decodeOmc.length === 0) {
      missing.push('decode 图');
    }
    if (staged.metaJson.length === 0) {
      missing.push('模型配置');
    }
    if (staged.state === ModelState.ERROR || missing.length > 0) {
      const reason: string = staged.lastError.length > 0
        ? staged.lastError : `缺少 ${missing.join('、')}`;
      this.failTask(task, ctx, `安装包内容不完整或格式暂不支持（${reason}）`, true);
      return;
    }

    // 4) 提交前钩子：更新正在运行的模型时，此时才停止旧模型
    task.state = 'installing';
    this.emit(task);
    if (ctx.hooks !== null && ctx.hooks.beforeCommit !== undefined) {
      try {
        await ctx.hooks.beforeCommit();
      } catch (err) {
        const message: string = errorMessage(err as Error);
        this.failTask(task, ctx, `更新中止：${message}`, true);
        return;
      }
    }

    // 5) 备份旧目录 → staging 替换为正式目录
    let hadOld: boolean = false;
    try {
      hadOld = fs.accessSync(ctx.targetDir);
    } catch (err) {
      hadOld = false;
    }
    if (hadOld) {
      try {
        // 在正式备份当前版本前，清理任何失去对应版本的旧备份
        if (fs.accessSync(ctx.backupDir)) {
          this.removeDir(ctx.backupDir);
        }
        fs.renameSync(ctx.targetDir, ctx.backupDir);
      } catch (err) {
        this.failTask(task, ctx, `替换旧模型失败：${errorMessage(err as Error)}`, true);
        return;
      }
    }
    try {
      fs.renameSync(ctx.stagingDir, ctx.targetDir);
    } catch (err) {
      if (hadOld) {
        try {
          fs.renameSync(ctx.backupDir, ctx.targetDir);
        } catch (restoreErr) {
          LogService.error(TAG, `恢复旧模型目录失败：${baseName(ctx.targetDir)}`);
        }
      }
      this.failTask(task, ctx, `替换模型目录失败：${errorMessage(err as Error)}`, true);
      return;
    }

    // 6) 从正式目录重建条目并写索引（失败则回滚到旧目录）
    let entry: ModelEntry | null = null;
    try {
      entry = modelStore.buildEntry({
        id: ctx.existing !== null ? ctx.existing.id : ctx.item.id,
        name: ctx.item.name,
        enName: ctx.item.enName,
        source: ModelSource.COMMUNITY,
        license: ctx.item.license,
        organization: ctx.item.organization,
        description: ctx.item.description,
        categories: ctx.item.categories,
        dir: ctx.targetDir,
        version: version
      });
      if (entry.prefillOmc.length === 0 || entry.decodeOmc.length === 0 || entry.metaJson.length === 0) {
        throw new Error('安装后产物校验失败');
      }
      if (ctx.existing !== null) {
        entry.id = ctx.existing.id;
        entry.installedAt = ctx.existing.installedAt;
        entry.latestVersion = ctx.existing.latestVersion.length > 0 ? ctx.existing.latestVersion : '';
      }
      modelStore.upsert(entry);
    } catch (err) {
      LogService.error(TAG, `安装索引写入失败：${errorMessage(err as Error)}`);
      // 回滚：删除新目录，恢复旧目录；旧索引未更新
      this.removeDir(ctx.targetDir);
      if (hadOld) {
        try {
          fs.renameSync(ctx.backupDir, ctx.targetDir);
        } catch (restoreErr) {
          LogService.error(TAG, `安装失败后恢复旧模型目录失败：${baseName(ctx.targetDir)}`);
        }
      }
      this.failTask(task, ctx, `安装校验失败：${errorMessage(err as Error)}`, true);
      return;
    }

    // 7) 成功收尾：任务移出；旧版本备份保留给 AppService：
    //    - 未加载的更新：立即 discardBackup；
    //    - 已加载的更新：新版本重新加载成功后才 discardBackup；加载失败则 rollbackUpdate。
    task.state = 'done';
    task.downloadedBytes = task.totalBytes;
    this.tasks.delete(taskId);
    this.notify(task);
    this.contexts.delete(taskId);
    ctx.resolve(entry);
    LogService.info(TAG, `安装完成：${ctx.item.name}，prefill=${entry.prefillOmc}`);
  }

  /** 新版本已确认可用（或旧版本未被使用）：删除更新前的旧版本备份 */
  discardBackup(dirKey: string): void {
    const backupDir: string = joinPath(modelStore.modelRoot(), `.backup-${sanitize(dirKey)}`);
    this.removeDir(backupDir);
  }

  /**
   * 回滚一次失败的已加载更新：
   *   - 删除新版本目录，把 .backup 恢复为正式目录；
   *   - 从恢复后的目录重建旧版本条目并写回索引（保留 id/installedAt/latestVersion/version 等）。
   * @returns 恢复后的旧条目；无法恢复时返回 null（备份保留供人工/下次启动恢复）
   */
  rollbackUpdate(dirKey: string, existing: ModelEntry): ModelEntry | null {
    const safeName: string = sanitize(dirKey);
    const targetDir: string = joinPath(modelStore.modelRoot(), safeName);
    const backupDir: string = joinPath(modelStore.modelRoot(), `.backup-${safeName}`);
    let hasBackup: boolean = false;
    try {
      hasBackup = fs.accessSync(backupDir);
    } catch (err) {
      hasBackup = false;
    }
    if (!hasBackup) {
      return null;
    }
    this.removeDir(targetDir);
    try {
      fs.renameSync(backupDir, targetDir);
    } catch (err) {
      LogService.error(TAG, `回滚旧版本目录失败：${errorMessage(err as Error)}`);
      return null;
    }
    try {
      const oldEntry: ModelEntry = modelStore.buildEntry({
        id: existing.id,
        name: existing.name,
        enName: existing.enName,
        source: existing.source,
        license: existing.license,
        organization: existing.organization,
        description: existing.description,
        categories: existing.categories !== undefined ? existing.categories : [],
        dir: targetDir,
        version: existing.version
      });
      oldEntry.id = existing.id;
      oldEntry.installedAt = existing.installedAt;
      oldEntry.latestVersion = existing.latestVersion;
      modelStore.upsert(oldEntry);
      LogService.info(TAG, `已回滚到旧版本：${existing.name}（${existing.version}）`);
      return oldEntry;
    } catch (err) {
      LogService.error(TAG, `回滚后重建索引失败：${errorMessage(err as Error)}`);
      return null;
    }
  }

  /** 递归删除目录（rmdirSync 只能删空目录，非空暂存目录会残留并导致下次 mkdirSync 报 File exists） */
  private removeDir(path: string): void {
    try {
      if (!pathExists(path)) {
        return;
      }
      if (!fs.statSync(path).isDirectory()) {
        fs.unlinkSync(path);
        return;
      }
      const names: string[] = fs.listFileSync(path);
      for (const name of names) {
        this.removeDir(joinPath(path, name));
      }
      fs.rmdirSync(path);
    } catch (err) {
      LogService.warn(TAG, `清理目录失败：${path}`);
    }
  }
}

export const downloadManager: DownloadManager = new DownloadManager();
