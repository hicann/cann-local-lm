/*
 * infiniLLM推理器 — GitCode 目录增量下载客户端
 *
 * 目录下载通道：
 *   1. 拉取仓库目录树 logs_tree（免登录，分页 + 递归子目录，含准确字节数与 LFS OID）；
 *   2. 拉取目录根 MANIFEST.sha256（<sha256>  <相对路径>）补全每个文件的 SHA-256；
 *      MANIFEST 不可用时降级用目录树的 LFS OID 作为清单（普通文件走传输层字节校验）；
 *   3. 用 LFS OID 一次性向 LFS batch 换取 CDN 链接（普通文件不在结果中，走 web-api blob raw 通道）；
 *   4. 对本地已安装目录中 SHA-256 一致的文件本地拷贝、跳过下载；
 *   5. 其余文件按相对路径逐一下载到 staging：LFS 大文件 512 MiB 分片并发 + Range 断点续传，
 *      普通小文件流式下载；签名过期（403）时刷新 batch 链接；
 *   6. 全部通过后由 DownloadManager 走统一的产物校验与提交。
 *
 * 增量效果：后期仅微调个别权重时，只重新下载变化的文件，不动其余几十 GB 权重。
 */

import { http } from '@kit.NetworkKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { cryptoFramework } from '@kit.CryptoArchitectureKit';
import {
  DirFileEntry, DirLfsInfo, DirPlanItem, DirTreeStats, GitCodeDirRef,
  GitCodeTreeItem, GitCodeTreePage, checksumManifestCandidates, gitCodeBlobRawUrl,
  gitCodeLfsBatchBody, gitCodeLfsBatchUrl, gitCodeRawFileUrl, gitCodeTreeApiUrl,
  isSha256Hex, manifestFromTreeItems, parseGitCodeLfsBatch, parseGitCodeTreePage,
  parseManifestSha256, planGitCodeIncremental, treeStatsFromItems
} from '../model/GitCodeDir';
import { util } from '@kit.ArkTS';
import { LogService } from './LogService';

const TAG: string = 'GitCodeDir';

/** 分片并发下载参数（与 DownloadManager 保持一致） */
const CHUNK_SIZE: number = 512 * 1024 * 1024;
const MAX_CONCURRENCY: number = 6;
const CHUNK_MAX_RETRIES: number = 3;
const STALL_TIMEOUT_MS: number = 12000;
const STALL_CHECK_MS: number = 2000;
const MAX_REDIRECTS: number = 3;
const ERR_STOPPED: string = 'download_stopped';
const CONNECT_TIMEOUT_MS: number = 30000;
const HASH_CHUNK: number = 4 * 1024 * 1024;

/** 单个文件的断点清单 */
interface ChunkRecord {
  start: number;
  end: number;
  downloaded: number;
}

interface PartsManifest {
  size: number;
  sha: string;
  chunkSize: number;
  chunks: ChunkRecord[];
}

interface ChunkState {
  index: number;
  start: number;
  end: number;
  downloaded: number;
  status: string; // 'pending' | 'running' | 'done'
  retries: number;
  request: http.HttpRequest | null;
  fd: number;
  attemptSeq: number;
  redirects: number;
  lastDataAt: number;
  stallTimer: number;
}

export interface GitCodeDirDownloadParams {
  ref: GitCodeDirRef;
  /** 暂存目录（下载产物落在此，全部成功后由 DownloadManager 提交） */
  stagingDir: string;
  /** 已安装旧模型目录（用于增量比对与本地拷贝）；首次安装传空串 */
  existingDir: string;
  /** 进度回调：已处理字节、待下载总字节、当前文件名 */
  onProgress?: (downloaded: number, total: number, fileLabel: string) => void;
  /** 中止检测（暂停/取消） */
  shouldStop?: () => boolean;
  /** 注册在途请求（供暂停/取消销毁连接） */
  addRequest?: (request: http.HttpRequest) => void;
  /** 注销在途请求 */
  removeRequest?: (request: http.HttpRequest) => void;
}

export interface GitCodeDirDownloadResult {
  totalFiles: number;
  downloadedFiles: number;
  copiedFiles: number;
  downloadBytes: number;
}

/** 增量规划结果：文件计划与待下载字节总数 */
export interface GitCodeDirPlan {
  plan: DirPlanItem[];
  totalBytes: number;
}

function joinPath(a: string, b: string): string {
  return a.endsWith('/') ? a + b : a + '/' + b;
}

function dirOf(path: string): string {
  const idx: number = path.lastIndexOf('/');
  return idx >= 0 ? path.substring(0, idx) : '';
}

function baseName(path: string): string {
  const idx: number = path.lastIndexOf('/');
  return idx >= 0 ? path.substring(idx + 1) : path;
}

function errorMessage(err: BusinessError | Error): string {
  return err.message !== undefined && err.message.length > 0 ? err.message : `${err}`;
}

/** 只取 URL 的 host，用于定位 403 来自哪个域名（不带签名参数） */
function urlHost(url: string): string {
  const m: RegExpMatchArray | null = url.match(/^https?:\/\/([^/?#]+)/i);
  return m !== null ? m[1] : 'unknown';
}

function dirExists(path: string): boolean {
  try {
    return fs.accessSync(path) && fs.statSync(path).isDirectory();
  } catch (err) {
    return false;
  }
}

/** 幂等创建父目录：HarmonyOS 的 mkdirSync 对已存在目录会抛 EEXIST（File exists），必须先判存在 */
function ensureParentDir(path: string): void {
  const parent: string = dirOf(path);
  if (parent.length === 0 || dirExists(parent)) {
    return;
  }
  try {
    fs.mkdirSync(parent, true);
  } catch (err) {
    // 并发/竞态下目录可能刚被创建；只要最终已存在就视为成功，否则继续抛出真实错误
    if (!dirExists(parent)) {
      throw new Error(`创建目录失败（${parent}）：${errorMessage(err as Error)}`);
    }
  }
}

/** 计算文件 SHA-256（返回 64 位小写十六进制） */
export async function gitCodeFileSha256(path: string): Promise<string> {
  const md = cryptoFramework.createMd('SHA256');
  const file: fs.File = fs.openSync(path, fs.OpenMode.READ_ONLY);
  try {
    const size: number = fs.statSync(path).size;
    const buffer = new ArrayBuffer(HASH_CHUNK);
    let offset: number = 0;
    // fs.readSync 不保证一次读满 buffer（短读），必须以实际文件大小为终点，不能凭 readLen < HASH_CHUNK 提前退出
    while (offset < size) {
      const readLen: number = fs.readSync(file.fd, buffer, { offset: offset });
      if (readLen <= 0) {
        break;
      }
      await md.update({ data: new Uint8Array(buffer, 0, readLen) });
      offset += readLen;
    }
    if (offset !== size) {
      throw new Error(`哈希读取不完整（${offset}/${size} 字节）`);
    }
    const digest = await md.digest();
    let hex: string = '';
    for (let i = 0; i < digest.data.length; i++) {
      const value: number = digest.data[i];
      hex += (value < 16 ? '0' : '') + value.toString(16);
    }
    return hex;
  } finally {
    fs.closeSync(file.fd);
  }
}

function removeFile(path: string): void {
  try {
    fs.unlinkSync(path);
  } catch (err) {
    // 文件不存在时忽略
  }
}

function partsPath(path: string): string {
  return path + '.parts.json';
}

function readManifest(path: string): PartsManifest | null {
  try {
    const obj: Object = JSON.parse(fs.readTextSync(path)) as Object;
    const record: Record<string, Object> = obj as Record<string, Object>;
    const size: number = record['size'] as number;
    const sha: string = record['sha'] as string;
    const chunkSize: number = record['chunkSize'] as number;
    const rawChunks: Object = record['chunks'] as Object;
    if (typeof size !== 'number' || typeof sha !== 'string' || typeof chunkSize !== 'number' ||
      !Array.isArray(rawChunks)) {
      return null;
    }
    const chunks: ChunkRecord[] = [];
    for (const raw of rawChunks as Object[]) {
      const item: Record<string, Object> = raw as Record<string, Object>;
      const start: number = item['start'] as number;
      const end: number = item['end'] as number;
      const downloaded: number = item['downloaded'] as number;
      if (typeof start !== 'number' || typeof end !== 'number' || typeof downloaded !== 'number') {
        return null;
      }
      chunks.push({ start: start, end: end, downloaded: downloaded });
    }
    return { size: size, sha: sha, chunkSize: chunkSize, chunks: chunks };
  } catch (err) {
    return null;
  }
}

function writeManifest(path: string, manifest: PartsManifest): void {
  const temp: string = path + '.tmp';
  try {
    const file = fs.openSync(temp, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
    try {
      fs.writeSync(file.fd, JSON.stringify(manifest));
    } finally {
      fs.closeSync(file.fd);
    }
    try {
      fs.renameSync(temp, path);
    } catch (renameErr) {
      if (fs.accessSync(path)) {
        fs.unlinkSync(path);
      }
      fs.renameSync(temp, path);
    }
  } catch (err) {
    LogService.warn(TAG, `写入分片断点失败：${baseName(path)}`);
  }
}

function buildManifest(size: number, sha: string): PartsManifest {
  const chunks: ChunkRecord[] = [];
  let start: number = 0;
  while (start < size) {
    const end: number = Math.min(start + CHUNK_SIZE - 1, size - 1);
    chunks.push({ start: start, end: end, downloaded: 0 });
    start = end + 1;
  }
  return { size: size, sha: sha, chunkSize: CHUNK_SIZE, chunks: chunks };
}

function manifestMatches(manifest: PartsManifest, path: string, size: number, sha: string): boolean {
  if (manifest.size !== size || manifest.chunkSize !== CHUNK_SIZE || manifest.chunks.length === 0) {
    return false;
  }
  if (sha.length > 0 && manifest.sha !== sha) {
    return false;
  }
  let expectedStart: number = 0;
  let total: number = 0;
  for (const chunk of manifest.chunks) {
    const span: number = chunk.end - chunk.start + 1;
    if (span <= 0 || span > CHUNK_SIZE || chunk.start !== expectedStart ||
      chunk.downloaded < 0 || chunk.downloaded > span) {
      return false;
    }
    expectedStart = chunk.end + 1;
    total += chunk.downloaded;
  }
  if (expectedStart !== size) {
    return false;
  }
  let fileSize: number = -1;
  try {
    fileSize = fs.statSync(path).size;
  } catch (err) {
    return false;
  }
  return fileSize >= total && fileSize <= size;
}

/** 本地文件拷贝（增量命中时用，避免重新下载未变化的权重） */
async function copyLocalFile(src: string, dest: string): Promise<void> {
  const inFile: fs.File = fs.openSync(src, fs.OpenMode.READ_ONLY);
  const outFile: fs.File = fs.openSync(dest, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
  try {
    const buffer = new ArrayBuffer(HASH_CHUNK);
    while (true) {
      const readLen: number = fs.readSync(inFile.fd, buffer);
      if (readLen <= 0) {
        break;
      }
      fs.writeSync(outFile.fd, buffer, { length: readLen });
    }
  } finally {
    fs.closeSync(inFile.fd);
    fs.closeSync(outFile.fd);
  }
}

function redirectLocation(header: Object): string {
  try {
    const record: Record<string, Object> = JSON.parse(JSON.stringify(header)) as Record<string, Object>;
    const value: Object = record['location'];
    if (value !== undefined && typeof value === 'string') {
      return value as string;
    }
  } catch (err) {
    // 无法解析响应头时按“没有重定向”处理
  }
  return '';
}

export class GitCodeDirClient {
  /** 拉取 logs_tree 单页（偶发抖动重试 2 次） */
  private async fetchTreePage(ref: GitCodeDirRef, subPath: string, page: number): Promise<GitCodeTreePage> {
    const url: string = gitCodeTreeApiUrl(ref, subPath, page);
    let lastErr: string = '';
    for (let attempt: number = 0; attempt < 3; attempt++) {
      const request = http.createHttp();
      try {
        const response = await request.request(url, {
          method: http.RequestMethod.GET,
          connectTimeout: CONNECT_TIMEOUT_MS,
          readTimeout: 30000,
          expectDataType: http.HttpDataType.STRING
        });
        if (response.responseCode !== 200) {
          throw new Error(`拉取目录树失败：HTTP ${response.responseCode}（${urlHost(url)}）`);
        }
        const parsed: GitCodeTreePage | null = parseGitCodeTreePage(response.result as string);
        if (parsed === null) {
          throw new Error('目录树响应格式错误');
        }
        return parsed;
      } catch (err) {
        lastErr = errorMessage(err as Error);
        LogService.warn(TAG, `拉取目录树失败，重试 ${attempt + 1}/2：${lastErr}`);
      } finally {
        request.destroy();
      }
    }
    throw new Error(`拉取目录树失败：${lastErr}`);
  }

  /** 分页 + 递归拉取目录树全部条目（含目录项），免登录 */
  async fetchTreeEntries(ref: GitCodeDirRef): Promise<GitCodeTreeItem[]> {
    const out: GitCodeTreeItem[] = [];
    const seen: Set<string> = new Set<string>();
    const queue: string[] = [''];
    const prefix: string = `${ref.dir}/`;
    while (queue.length > 0) {
      const subPath: string | undefined = queue.shift();
      if (subPath === undefined) {
        break;
      }
      let page: number = 1;
      let pageCount: number = 1;
      while (page <= pageCount && page <= 20) {
        const parsed: GitCodeTreePage = await this.fetchTreePage(ref, subPath, page);
        pageCount = parsed.pageCount > 0 ? parsed.pageCount : 1;
        for (const item of parsed.content) {
          if (seen.has(item.path)) {
            continue;
          }
          seen.add(item.path);
          out.push(item);
          if (item.category === 'dir' && item.path.startsWith(prefix)) {
            queue.push(item.path.substring(prefix.length));
          }
        }
        page++;
      }
    }
    return out;
  }

  /** 从目录树动态发现校验清单并拉取其文本（偶发抖动重试；不写死文件名） */
  async fetchManifestText(ref: GitCodeDirRef, treeItems: GitCodeTreeItem[] = []): Promise<string> {
    // 从 logs_tree 动态识别清单文件（如 MANIFEST.sha256、SHA256SUMS.txt 等），避免硬编码文件名。
    // 每个候选优先用 blobId 走 web-api blob raw（raw.gitcode.com 对 .txt 等会 403），再回退 raw 通道。
    const manifestItems: GitCodeTreeItem[] = checksumManifestCandidates(treeItems, ref);
    const candidates: string[] = [];
    for (const item of manifestItems) {
      if (item.blobId.length > 0) {
        candidates.push(gitCodeBlobRawUrl(ref, item.blobId, item.name));
      }
      candidates.push(gitCodeRawFileUrl(ref, item.name));
    }
    if (candidates.length === 0) {
      throw new Error('目录树中未发现 SHA-256 校验清单');
    }
    let lastErr: string = '';
    for (const url of candidates) {
      for (let attempt: number = 0; attempt < 3; attempt++) {
        const request = http.createHttp();
        try {
          const response = await request.request(url, {
            method: http.RequestMethod.GET,
            connectTimeout: CONNECT_TIMEOUT_MS,
            readTimeout: 30000,
            expectDataType: http.HttpDataType.ARRAY_BUFFER
          });
          if (response.responseCode !== 200) {
            throw new Error(`拉取模型清单失败：HTTP ${response.responseCode}`);
          }
          const decoder: util.TextDecoder = util.TextDecoder.create('utf-8');
          const text: string = decoder.decodeToString(new Uint8Array(response.result as ArrayBuffer));
          // 校验确实是可解析的 SHA-256 清单，避免把 200 的错误页当成清单
          if (parseManifestSha256(text).length > 0) {
            return text;
          }
          throw new Error('清单内容为空或格式错误');
        } catch (err) {
          lastErr = errorMessage(err as Error);
          LogService.warn(TAG, `拉取模型清单失败，重试 ${attempt + 1}/3：${lastErr}`);
        } finally {
          request.destroy();
        }
      }
    }
    throw new Error(`拉取模型清单失败：${lastErr}`);
  }

  /** 批量换取 LFS 下载链接与大小（普通文件不在结果中，走 raw 通道；偶发抖动重试 2 次） */
  async fetchLfsHrefs(ref: GitCodeDirRef, entries: DirFileEntry[]): Promise<Map<string, DirLfsInfo>> {
    if (entries.length === 0) {
      return new Map<string, DirLfsInfo>();
    }
    const body: string = gitCodeLfsBatchBody(entries);
    let lastErr: string = '';
    for (let attempt: number = 0; attempt < 3; attempt++) {
      const request = http.createHttp();
      try {
        const response = await request.request(gitCodeLfsBatchUrl(ref), {
          method: http.RequestMethod.POST,
          header: {
            'Accept': 'application/vnd.git-lfs+json',
            'Content-Type': 'application/vnd.git-lfs+json'
          },
          extraData: body,
          connectTimeout: CONNECT_TIMEOUT_MS,
          readTimeout: 30000,
          expectDataType: http.HttpDataType.STRING
        });
        if (response.responseCode !== 200) {
          throw new Error(`换取 LFS 下载链接失败：HTTP ${response.responseCode}`);
        }
        return parseGitCodeLfsBatch(response.result as string);
      } catch (err) {
        lastErr = errorMessage(err as Error);
        LogService.warn(TAG, `换取 LFS 下载链接失败，重试 ${attempt + 1}/2：${lastErr}`);
      } finally {
        request.destroy();
      }
    }
    throw new Error(`换取 LFS 下载链接失败：${lastErr}`);
  }

  /**
   * 规划增量下载：以 logs_tree 拉目录树、MANIFEST 补全 SHA-256、批量换 LFS 链接、比对旧目录。
   * 返回完整计划与待下载字节总数，供 DownloadManager 做空间预检与任务进度初始化。
   */
  async plan(params: GitCodeDirDownloadParams): Promise<GitCodeDirPlan> {
    // 1. 以 logs_tree 为权威目录清单（免登录、含准确字节数与 LFS OID）
    let treeItems: GitCodeTreeItem[] = [];
    try {
      treeItems = await this.fetchTreeEntries(params.ref);
    } catch (err) {
      LogService.warn(TAG, `拉取目录树失败，回退校验清单通道：${errorMessage(err as Error)}`);
    }
    const treeStats: DirTreeStats = treeStatsFromItems(treeItems, params.ref);
    // 2. 从目录树动态发现校验清单并拉取，补全每个文件的内容 SHA-256（普通文件的唯一哈希来源）；
    //    失败时降级用目录树的 LFS OID 作为清单，普通文件走传输层字节校验
    let manifest: DirFileEntry[] = [];
    try {
      const manifestText: string = await this.fetchManifestText(params.ref, treeItems);
      manifest = parseManifestSha256(manifestText);
    } catch (err) {
      LogService.warn(TAG, `拉取 MANIFEST 失败，降级使用目录树清单：${errorMessage(err as Error)}`);
    }
    const merged: DirFileEntry[] = manifest.slice();
    const byPath: Map<string, DirFileEntry> = new Map<string, DirFileEntry>();
    for (const entry of merged) {
      byPath.set(entry.relPath, entry);
    }
    if (treeItems.length > 0) {
      for (const entry of manifestFromTreeItems(treeItems, params.ref)) {
        const existing: DirFileEntry | undefined = byPath.get(entry.relPath);
        if (existing === undefined) {
          merged.push(entry);
          byPath.set(entry.relPath, entry);
        } else if (existing.sha256.length === 0 && entry.sha256.length > 0) {
          existing.sha256 = entry.sha256;
        }
      }
    }
    if (merged.length === 0) {
      throw new Error('模型清单为空或格式错误');
    }
    const lfsByOid: Map<string, DirLfsInfo> = await this.fetchLfsHrefs(params.ref, merged);
    // 目录树明确标记为 LFS 的 OID 必须都拿到 CDN 链接：一旦漏掉，降级走 raw 会命中
    // 「暂不支持预览」403（子目录权重在 raw 上不可直下）。这里补一次定向 batch，仍缺失则直接报错。
    const treeLfsOids: Set<string> = new Set<string>();
    for (const item of treeItems) {
      if (item.category === 'lfs' && item.lfsOidSha256.length > 0) {
        treeLfsOids.add(item.lfsOidSha256.toLowerCase());
      }
    }
    const missingOids: DirFileEntry[] = [];
    for (const oid of treeLfsOids) {
      if (lfsByOid.get(oid) === undefined) {
        missingOids.push({ sha256: oid, relPath: '' });
      }
    }
    if (missingOids.length > 0) {
      const extra: Map<string, DirLfsInfo> = await this.fetchLfsHrefs(params.ref, missingOids);
      for (const oid of treeLfsOids) {
        if (lfsByOid.get(oid) === undefined) {
          const info: DirLfsInfo | undefined = extra.get(oid);
          if (info !== undefined) {
            lfsByOid.set(oid, info);
          }
        }
      }
    }
    for (const oid of treeLfsOids) {
      if (lfsByOid.get(oid) === undefined) {
        throw new Error(`LFS 下载链接缺失（${oid.substring(0, 12)}），请稍后重试`);
      }
    }
    const localSha: Map<string, string> = new Map<string, string>();
    if (params.existingDir.length > 0) {
      for (const entry of merged) {
        if (entry.sha256.length === 0) {
          continue;
        }
        const oldPath: string = joinPath(params.existingDir, entry.relPath);
        try {
          if (fs.statSync(oldPath).isFile()) {
            localSha.set(entry.relPath, await gitCodeFileSha256(oldPath));
          }
        } catch (err) {
          // 旧文件缺失或损坏：不纳入本地缓存，按增量规划重新下载
        }
      }
    }
    const plan: DirPlanItem[] = planGitCodeIncremental(merged, localSha, lfsByOid, params.ref, treeStats);
    let totalBytes: number = 0;
    for (const item of plan) {
      if (item.action !== 'download') {
        continue;
      }
      // 目录树通常已给出准确字节数；仅当缺失时才用 HEAD 补探测
      if (item.size <= 0) {
        item.size = await this.probeSize(item.url);
      }
      totalBytes += item.size;
    }
    const result: GitCodeDirPlan = { plan: plan, totalBytes: totalBytes };
    return result;
  }

  /** HEAD 读取文件大小；失败返回 0 */
  private async probeSize(url: string): Promise<number> {
    const request = http.createHttp();
    try {
      const response = await request.request(url, {
        method: http.RequestMethod.HEAD,
        connectTimeout: CONNECT_TIMEOUT_MS,
        readTimeout: 15000
      });
      const header: Record<string, Object> = JSON.parse(JSON.stringify(response.header)) as Record<string, Object>;
      const value: Object | undefined = header['Content-Length'] !== undefined
        ? header['Content-Length'] : header['content-length'];
      // ArkTS 的 response.header 可能把 Content-Length 解析为 number 或 string，两种都要接受；
      // 否则 size 退化为 0 会让 LFS 大文件从分片断点下载降为整文件流式下载，极易中途失败。
      if (typeof value === 'number') {
        return value > 0 ? value : 0;
      }
      if (typeof value === 'string') {
        return Number(value) || 0;
      }
      return 0;
    } catch (err) {
      return 0;
    } finally {
      request.destroy();
    }
  }

  /** 读取待下载文件当前已落盘字节：分片文件取断点清单之和，小文件取实际大小 */
  private onDiskBytes(item: DirPlanItem, targetPath: string): number {
    if (item.lfs && item.size > CHUNK_SIZE) {
      const manifest: PartsManifest | null = readManifest(partsPath(targetPath));
      if (manifest !== null && manifestMatches(manifest, targetPath, item.size, item.entry.sha256)) {
        let total: number = 0;
        for (const chunk of manifest.chunks) {
          total += chunk.downloaded;
        }
        return total;
      }
      return 0;
    }
    try {
      const size: number = fs.statSync(targetPath).size;
      return item.size > 0 && size > item.size ? 0 : size;
    } catch (err) {
      return 0;
    }
  }

  /** 执行增量计划：本地拷贝命中文件 + 下载变化文件，全部校验 SHA-256 */
  async execute(params: GitCodeDirDownloadParams, plan: DirPlanItem[]): Promise<GitCodeDirDownloadResult> {
    let downloadedFiles: number = 0;
    let copiedFiles: number = 0;
    // 进度以 staging 中真实落盘字节为基线：暂停后继续不会归零，文件重下也不会重复累计
    let downloadBytes: number = 0;
    const fileBytes: Map<string, number> = new Map<string, number>();
    for (const item of plan) {
      if (item.action !== 'download') {
        continue;
      }
      const bytes: number = this.onDiskBytes(item, joinPath(params.stagingDir, item.entry.relPath));
      fileBytes.set(item.entry.relPath, bytes);
      downloadBytes += bytes;
    }
    for (const item of plan) {
      if (params.shouldStop !== undefined && params.shouldStop()) {
        throw new Error(ERR_STOPPED);
      }
      const targetPath: string = joinPath(params.stagingDir, item.entry.relPath);
      ensureParentDir(targetPath);
      if (item.action === 'skip') {
        const oldPath: string = joinPath(params.existingDir, item.entry.relPath);
        try {
          await copyLocalFile(oldPath, targetPath);
          copiedFiles++;
        } catch (err) {
          throw new Error(`拷贝本地文件失败（${item.entry.relPath}）：${errorMessage(err as Error)}`);
        }
        continue;
      }
      await this.downloadOne(item, targetPath, params, (absBytes: number) => {
        const known: number | undefined = fileBytes.get(item.entry.relPath);
        const prev: number = known !== undefined ? known : 0;
        const delta: number = absBytes - prev;
        if (delta === 0) {
          return;
        }
        downloadBytes += delta;
        fileBytes.set(item.entry.relPath, absBytes);
        if (params.onProgress !== undefined) {
          params.onProgress(downloadBytes, -1, item.entry.relPath);
        }
      });
      downloadedFiles++;
    }
    return {
      totalFiles: plan.length,
      downloadedFiles: downloadedFiles,
      copiedFiles: copiedFiles,
      downloadBytes: downloadBytes
    };
  }

  /**
   * 下载单个文件：LFS 大文件分片并发，普通文件流式下载。
   * 校验规则：
   *   1. 权威 SHA-256（来自 MANIFEST.sha256 或目录树 LFS OID）存在时：
   *      断点文件先按 SHA-256 校验，命中即跳过；下载完成后逐文件校验 SHA-256，
   *      传输偶发错包/截断导致不匹配时整文件重下，最多 2 次（共 3 次尝试）；
   *   2. MANIFEST 降级导致无 SHA-256 时：按目录树准确字节数校验文件大小，
   *      保证绝不静默写入不完整文件。
   */
  private async downloadOne(item: DirPlanItem, targetPath: string, params: GitCodeDirDownloadParams,
    onBytes: (absBytes: number) => void): Promise<void> {
    const expectedSha: string = isSha256Hex(item.entry.sha256) ? item.entry.sha256.toLowerCase() : '';
    // 断点续传：已存在的完整文件先校验，命中则跳过下载
    if (expectedSha.length > 0 || item.size > 0) {
      try {
        if (fs.statSync(targetPath).isFile() &&
          (item.size <= 0 || fs.statSync(targetPath).size === item.size)) {
          const ok: boolean = expectedSha.length > 0
            ? (await gitCodeFileSha256(targetPath)) === expectedSha
            : true;
          if (ok) {
            return;
          }
        }
      } catch (err) {
        // 文件不存在或读取失败：按增量规划重新下载
      }
    }
    // 注意：此处不能删除 targetPath / .parts.json，暂停后继续需要复用已下载分片与断点清单；
    // 分片下载器会自动校验断点是否匹配，流式下载器会自行截断重写。
    // plan 阶段 HEAD 探测偶发失败会让 size=0；LFS 大文件再探测一次，避免退化为整文件流式下载
    if (item.lfs && item.size <= 0) {
      const probed: number = await this.probeSize(item.url);
      if (probed > 0) {
        item.size = probed;
      }
    }
    const expectedSize: number = item.size;
    const maxAttempts: number = 3;
    let lastSha: string = '';
    let lastSize: number = 0;
    for (let attempt: number = 0; attempt < maxAttempts; attempt++) {
      // 仅在校验失败后的整文件重下时清空断点；首次尝试保留暂停前的分片断点
      if (attempt > 0) {
        removeFile(targetPath);
        removeFile(partsPath(targetPath));
      }
      if (item.lfs && item.size > CHUNK_SIZE) {
        await this.downloadChunked(item, targetPath, params, onBytes);
      } else {
        await this.downloadStream(item, targetPath, params, onBytes);
      }
      lastSize = fs.statSync(targetPath).size;
      lastSha = expectedSha.length > 0 ? await gitCodeFileSha256(targetPath) : '';
      const sizeOk: boolean = expectedSize <= 0 || lastSize === expectedSize;
      const shaOk: boolean = expectedSha.length === 0 || lastSha === expectedSha;
      if (sizeOk && shaOk) {
        return;
      }
      LogService.warn(TAG, `文件校验不匹配，重下 ${attempt + 1}/${maxAttempts - 1}：${item.entry.relPath}，` +
        `size=${lastSize}/${expectedSize}，sha=${lastSha}`);
    }
    removeFile(targetPath);
    removeFile(partsPath(targetPath));
    if (expectedSha.length > 0) {
      throw new Error(`文件校验失败（${item.entry.relPath}）：SHA-256 不匹配（期望 ${expectedSha}，实际 ${lastSha}，大小 ${lastSize} 字节）`);
    }
    throw new Error(`文件校验失败（${item.entry.relPath}）：大小不匹配（期望 ${expectedSize}，实际 ${lastSize} 字节）`);
  }

  /** 小文件流式下载（requestInStream，避免 response.result 占内存） */
  private async downloadStream(item: DirPlanItem, targetPath: string, params: GitCodeDirDownloadParams,
    onBytes: (absBytes: number) => void): Promise<void> {
    let href: string = item.url;
    let refreshes: number = 0;
    let rawRetries: number = 0;
    while (true) {
      const request = http.createHttp();
      if (params.addRequest !== undefined) {
        params.addRequest(request);
      }
      const fd: number = fs.openSync(targetPath, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC).fd;
      let failed: string = '';
      try {
        await new Promise<void>((resolve: () => void, reject: (msg: string) => void) => {
          let bytes: number = 0;
          request.on('dataReceive', (data: ArrayBuffer) => {
            if (data.byteLength > 0) {
              try {
                const wrote: number = fs.writeSync(fd, data, { offset: bytes });
                if (wrote !== data.byteLength) {
                  reject(`写入不完整（${wrote}/${data.byteLength} 字节）`);
                  return;
                }
              } catch (writeErr) {
                reject(`写入失败：${errorMessage(writeErr as Error)}`);
                return;
              }
              bytes += data.byteLength;
              onBytes(bytes);
            }
          });
          request.requestInStream(href, {
            method: http.RequestMethod.GET,
            connectTimeout: CONNECT_TIMEOUT_MS,
            readTimeout: 60000,
            usingCache: false,
            usingProtocol: http.HttpProtocol.HTTP1_1
          }, (err: BusinessError, code: number) => {
            // 签名过期(401/403)优先按状态码上报，避免被 err.message 吞掉导致无法触发刷新
            if (code === 401 || code === 403) {
              reject(`HTTP ${code}`);
              return;
            }
            if (err !== undefined && err !== null && err.code !== 0) {
              reject(errorMessage(err));
              return;
            }
            if (code !== 200) {
              reject(`HTTP ${code}`);
              return;
            }
            // 已知大小时被截断会静默写出半截文件且 SHA 必然不符：直接判为不完整，触发重下
            if (item.size > 0 && bytes !== item.size) {
              reject(`下载不完整（${bytes}/${item.size} 字节）`);
              return;
            }
            resolve();
          });
        });
        break;
      } catch (err) {
        failed = `${err}`;
        if (failed === ERR_STOPPED) {
          throw new Error(ERR_STOPPED);
        }
        if (item.lfs && refreshes < 4 && (failed.indexOf('403') >= 0 || failed.indexOf('401') >= 0)) {
          refreshes++;
          href = await this.refreshOneHref(params.ref, item.entry);
          removeFile(targetPath);
          continue;
        }
        // raw 通道偶发 403/401/超时多为链路抖动，重试最多 3 次（不刷新链接）
        if (!item.lfs && rawRetries < 3 && (failed.indexOf('403') >= 0 || failed.indexOf('401') >= 0 ||
          failed.indexOf('timeout') >= 0 || failed.indexOf('socket') >= 0 || failed.indexOf('连接') >= 0)) {
          rawRetries++;
          LogService.warn(TAG, `raw 文件下载失败，重试 ${rawRetries}/3：${item.entry.relPath}（${failed}）`);
          removeFile(targetPath);
          continue;
        }
        throw new Error(`下载失败（${item.entry.relPath}，${urlHost(href)}）：${failed}`);
      } finally {
        fs.closeSync(fd);
        if (params.removeRequest !== undefined) {
          params.removeRequest(request);
        }
        request.destroy();
      }
    }
  }

  /** LFS 大文件分片并发下载（512 MiB/片，6 并发，Range 断点续传 + 403 刷新签名） */
  private async downloadChunked(item: DirPlanItem, targetPath: string, params: GitCodeDirDownloadParams,
    onBytes: (absBytes: number) => void): Promise<void> {
    const parts: string = partsPath(targetPath);
    const manifest: PartsManifest | null = readManifest(parts);
    let records: ChunkRecord[] | null = null;
    if (manifest !== null && manifestMatches(manifest, targetPath, item.size, item.entry.sha256)) {
      records = manifest.chunks;
    } else {
      removeFile(targetPath);
      removeFile(parts);
      const fresh: PartsManifest = buildManifest(item.size, item.entry.sha256);
      const file = fs.openSync(targetPath, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
      fs.closeSync(file.fd);
      writeManifest(parts, fresh);
      records = fresh.chunks;
    }
    const chunks: ChunkState[] = [];
    for (let i: number = 0; i < records.length; i++) {
      const rec: ChunkRecord = records[i];
      chunks.push({
        index: i, start: rec.start, end: rec.end, downloaded: rec.downloaded,
        status: rec.downloaded === rec.end - rec.start + 1 ? 'done' : 'pending',
        retries: 0, request: null, fd: -1, attemptSeq: 0, redirects: 0, lastDataAt: 0, stallTimer: -1
      });
    }
    let downloadedTotal: number = 0;
    for (const chunk of chunks) {
      downloadedTotal += chunk.downloaded;
    }
    return new Promise<void>((resolve: () => void, reject: (msg: string) => void) => {
      let running: number = 0;
      let settled: boolean = false;
      let href: string = item.url;
      let lastRefreshAt: number = Date.now();
      let refreshes: number = 0;
      const isStopped = (): boolean => {
        return params.shouldStop !== undefined && params.shouldStop();
      };
      const saveManifest = (): void => {
        const out: ChunkRecord[] = [];
        for (const chunk of chunks) {
          out.push({ start: chunk.start, end: chunk.end, downloaded: chunk.downloaded });
        }
        writeManifest(parts, { size: item.size, sha: item.entry.sha256, chunkSize: CHUNK_SIZE, chunks: out });
      };
      const closeFd = (chunk: ChunkState): void => {
        if (chunk.fd >= 0) {
          const fd: number = chunk.fd;
          chunk.fd = -1;
          try {
            fs.closeSync(fd);
          } catch (err) {
            // ignore
          }
        }
      };
      const clearTimer = (chunk: ChunkState): void => {
        if (chunk.stallTimer >= 0) {
          clearInterval(chunk.stallTimer);
          chunk.stallTimer = -1;
        }
      };
      const abortChunk = (chunk: ChunkState): void => {
        chunk.attemptSeq++;
        clearTimer(chunk);
        closeFd(chunk);
        const req: http.HttpRequest | null = chunk.request;
        chunk.request = null;
        if (req !== null) {
          if (params.removeRequest !== undefined) {
            params.removeRequest(req);
          }
          try {
            req.destroy();
          } catch (err) {
            // ignore
          }
        }
      };
      const finish = (err: string): void => {
        if (settled) {
          return;
        }
        settled = true;
        for (const chunk of chunks) {
          abortChunk(chunk);
        }
        saveManifest();
        if (err.length > 0) {
          reject(err);
        } else {
          resolve();
        }
      };
      const refreshHref = async (): Promise<void> => {
        if (refreshes >= 4) {
          throw new Error(`刷新下载链接失败（${urlHost(href)}，已刷新 4 次仍 403）`);
        }
        refreshes++;
        href = await this.refreshOneHref(params.ref, item.entry);
        lastRefreshAt = Date.now();
      };
      const retryChunk = (chunk: ChunkState, reason: string): void => {
        if (settled) {
          return;
        }
        if (isStopped()) {
          finish(ERR_STOPPED);
          return;
        }
        chunk.retries++;
        if (chunk.retries > CHUNK_MAX_RETRIES) {
          finish(`分片 ${chunk.index + 1}/${chunks.length} 下载失败：${reason}`);
          return;
        }
        chunk.status = 'pending';
        saveManifest();
        running--;
        schedule();
      };
      const startAttempt = (chunk: ChunkState, targetUrl: string, withRange: boolean,
        allowRedirect: boolean): void => {
        const attempt: number = ++chunk.attemptSeq;
        chunk.lastDataAt = Date.now();
        const request = http.createHttp();
        chunk.request = request;
        if (params.addRequest !== undefined) {
          params.addRequest(request);
        }
        try {
          chunk.fd = fs.openSync(targetPath, fs.OpenMode.READ_WRITE).fd;
        } catch (err) {
          abortChunk(chunk);
          retryChunk(chunk, `打开下载文件失败：${JSON.stringify(err)}`);
          return;
        }
        const options: http.HttpRequestOptions = {
          method: http.RequestMethod.GET,
          connectTimeout: 30000,
          readTimeout: 0,
          usingCache: false,
          usingProtocol: http.HttpProtocol.HTTP1_1
        };
        let rangeHeader: string = '';
        if (withRange) {
          const header: Record<string, string> = {};
          const from: number = chunk.start + chunk.downloaded;
          rangeHeader = `bytes=${from}-${chunk.end}`;
          header['Range'] = rangeHeader;
          options.header = header;
        }
        const span: number = chunk.end - chunk.start + 1;
        chunk.stallTimer = setInterval(() => {
          if (attempt !== chunk.attemptSeq || settled) {
            return;
          }
          if (isStopped()) {
            finish(ERR_STOPPED);
            return;
          }
          if (Date.now() - chunk.lastDataAt <= STALL_TIMEOUT_MS) {
            return;
          }
          abortChunk(chunk);
          retryChunk(chunk, '链路无数据');
        }, STALL_CHECK_MS);
        request.on('dataReceive', (data: ArrayBuffer) => {
          if (attempt !== chunk.attemptSeq || settled || isStopped() ||
            chunk.request !== request || chunk.fd < 0) {
            return;
          }
          chunk.lastDataAt = Date.now();
          if (chunk.downloaded + data.byteLength > span) {
            abortChunk(chunk);
            retryChunk(chunk, '数据超出分片范围');
            return;
          }
          const offset: number = chunk.start + chunk.downloaded;
          try {
            const wrote: number = fs.writeSync(chunk.fd, data, { offset: offset });
            if (wrote !== data.byteLength) {
              abortChunk(chunk);
              retryChunk(chunk, '写入不完整');
              return;
            }
          } catch (err) {
            abortChunk(chunk);
            retryChunk(chunk, '写入失败');
            return;
          }
          chunk.downloaded += data.byteLength;
          downloadedTotal += data.byteLength;
          onBytes(downloadedTotal);
        });
        if (allowRedirect) {
          request.on('headersReceive', (header: Object) => {
            if (attempt !== chunk.attemptSeq || settled) {
              return;
            }
            const location: string = redirectLocation(header);
            if (location.length === 0) {
              return;
            }
            if (chunk.redirects < MAX_REDIRECTS) {
              chunk.redirects++;
              abortChunk(chunk);
              startAttempt(chunk, location, true, false);
              return;
            }
            abortChunk(chunk);
            retryChunk(chunk, '重定向过多');
          });
        }
        request.on('dataReceiveProgress', () => {
          if (attempt === chunk.attemptSeq && chunk.request === request) {
            chunk.lastDataAt = Date.now();
          }
        });
        void request.requestInStream(targetUrl, options, (err: BusinessError, code: number) => {
          if (attempt !== chunk.attemptSeq) {
            return;
          }
          abortChunk(chunk);
          if (settled) {
            return;
          }
          if (isStopped()) {
            finish(ERR_STOPPED);
            return;
          }
          if (code === 403 || code === 401) {
            // LFS 签名过期：刷新 URL 后重试该片（不消耗重试次数）
            void refreshHref().then(() => {
              if (!settled && !isStopped()) {
                chunk.status = 'pending';
                running--;
                schedule();
              }
            }).catch((refreshErr: Error) => {
              retryChunk(chunk, `刷新下载链接失败：${refreshErr.message}`);
            });
            return;
          }
          if (err !== undefined && err !== null && err.code !== 0) {
            retryChunk(chunk, err.message);
            return;
          }
          if (code !== 206) {
            retryChunk(chunk, `HTTP ${code}（期望 206）`);
            return;
          }
          if (chunk.downloaded !== span) {
            retryChunk(chunk, `分片不完整（${chunk.downloaded}/${span}）`);
            return;
          }
          chunk.status = 'done';
          saveManifest();
          running--;
          schedule();
        });
      };
      const schedule = (): void => {
        if (settled) {
          return;
        }
        if (isStopped()) {
          finish(ERR_STOPPED);
          return;
        }
        // LFS 签名约 10 分钟过期，超过 8 分钟主动刷新一次（不占用 403 刷新次数）
        if (Date.now() - lastRefreshAt > 8 * 60 * 1000) {
          void this.refreshOneHref(params.ref, item.entry).then((fresh: string) => {
            href = fresh;
            lastRefreshAt = Date.now();
            schedule();
          }).catch(() => {
            // 刷新失败时继续使用原链接，403 会再次触发刷新
            scheduleLoop();
          });
          return;
        }
        scheduleLoop();
      };
      const scheduleLoop = (): void => {
        let allDone: boolean = true;
        for (const chunk of chunks) {
          if (chunk.status !== 'done') {
            allDone = false;
            break;
          }
        }
        if (allDone) {
          finish('');
          return;
        }
        while (running < MAX_CONCURRENCY) {
          let next: ChunkState | null = null;
          for (const chunk of chunks) {
            if (chunk.status === 'pending') {
              next = chunk;
              break;
            }
          }
          if (next === null) {
            break;
          }
          running++;
          const chosen: ChunkState = next;
          chosen.status = 'running';
          chosen.retries = 0;
          chosen.redirects = 0;
          startAttempt(chosen, href, true, true);
        }
      };
      schedule();
    });
  }

  /** 对单个 OID 重新请求 batch 换取新签名链接 */
  private async refreshOneHref(ref: GitCodeDirRef, entry: DirFileEntry): Promise<string> {
    const fresh: Map<string, DirLfsInfo> = await this.fetchLfsHrefs(ref, [entry]);
    const info: DirLfsInfo | undefined = fresh.get(entry.sha256);
    if (info === undefined || info.href.length === 0) {
      throw new Error('刷新 LFS 下载链接失败');
    }
    return info.href;
  }
}
