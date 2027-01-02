/*
 * infiniLLM推理器 — GitCode 目录清单与增量规划（纯逻辑）
 *
 * 新下载策略：以 GitCode 仓库目录为模型版本，下载目录内全部文件（含子目录）。
 * 目录清单以仓库树接口 logs_tree 为准（免登录、含每个文件的准确字节数与 category），
 * MANIFEST.sha256 提供每个文件的 SHA-256 用于完整性校验与增量比对：
 * 本地已有且 SHA-256 一致的文件直接跳过，只有新增/变化的文件才下载。
 *
 * 目录示例：
 *   https://gitcode.com/openharmony-models/Qwen4-35B-A3B/tree/master/Qwen4-35B-A3B-X90-MegaKernel-20261229-1920
 *
 * 下载通道：
 *   - 普通文件：https://web-api.gitcode.com/api/v2/projects/{owner}%2F{repo}/repository/blobs/{blobId}/raw?file_name={name}
 *     （按 Git blob SHA-1 原样取二进制；raw.gitcode.com 对 .omc 等文件返回 403「暂不支持预览」）
 *   - LFS 大文件：POST https://gitcode.com/{owner}/{repo}.git/info/lfs/objects/batch
 *     返回带 auth_key 的 CDN 链接（约 10 分钟过期），支持 Range / 206 断点续传；
 *     MANIFEST 中的 sha256 即 LFS OID，可直接用于批量换取下载链接与完整性校验。
 */

/** 默认目录地址（写死配置；后续可由配置/社区接口覆盖） */
export const GITCODE_QWEN4_DIR_URL: string =
  'https://gitcode.com/openharmony-models/Qwen4-35B-A3B/tree/master/Qwen4-35B-A3B-X90-MegaKernel-20261229-1920';

/** 默认清单文件名（仅作参考；实际清单由 checksumManifestCandidates 从目录树动态发现，不写死） */
export const GITCODE_MANIFEST_NAME: string = 'MANIFEST.sha256';

/** GitCode 仓库目录树接口基地址（免登录，返回文件/目录/准确字节数/LFS OID） */
export const GITCODE_TREE_API_BASE: string = 'https://web-api.gitcode.com/api/v2/projects';

/** LFS 下载链接默认有效期（秒）；到期前需重新请求 batch 刷新 */
export const GITCODE_LFS_TTL_SECONDS: number = 600;

export interface GitCodeDirRef {
  owner: string;
  repo: string;
  branch: string;
  /** 不含首尾斜杠的目录路径，可含多级 */
  dir: string;
}

/** MANIFEST.sha256 中的一行：sha256 与相对路径 */
export interface DirFileEntry {
  /** 64 位小写十六进制；同时是 LFS OID */
  sha256: string;
  /** 相对模型目录的路径，统一用 '/' 分隔，不含前导 '/' */
  relPath: string;
}

/** 单个文件的增量动作 */
export interface DirPlanItem {
  entry: DirFileEntry;
  /** 'download' 或 'skip' */
  action: string;
  /** action='download' 时的下载地址；LFS 优先用 CDN，非 LFS 用 raw */
  url: string;
  /** 是否 LFS 对象 */
  lfs: boolean;
  /** 文件字节数（LFS 来自 batch；raw 小文件为 0，下载时按实际字节校验 SHA-256） */
  size: number;
}

/** LFS batch 请求体中的单个对象 */
export interface LfsBatchObject {
  oid: string;
}

/** LFS batch 请求体 */
export interface LfsBatchBody {
  operation: string;
  transfers: string[];
  objects: LfsBatchObject[];
}

/** 解析 GitCode 目录地址；非 tree 链接或格式不符返回 null */
export function parseGitCodeDirUrl(raw: string): GitCodeDirRef | null {
  let url: string = raw.trim();
  const q: number = url.indexOf('?');
  if (q >= 0) {
    url = url.substring(0, q);
  }
  const h: number = url.indexOf('#');
  if (h >= 0) {
    url = url.substring(0, h);
  }
  url = url.replace(/\/+$/, '');
  const prefix: string = 'https://gitcode.com/';
  if (!url.startsWith(prefix)) {
    return null;
  }
  const rest: string = url.substring(prefix.length);
  const parts: string[] = rest.split('/').filter((s: string) => s.length > 0);
  // gitcode.com/{owner}/{repo}/tree/{branch}/{dir...}
  if (parts.length < 5 || parts[2] !== 'tree') {
    return null;
  }
  const owner: string = parts[0];
  const repo: string = parts[1];
  const branch: string = parts[3];
  const dir: string = parts.slice(4).join('/');
  if (owner.length === 0 || repo.length === 0 || branch.length === 0 || dir.length === 0) {
    return null;
  }
  return { owner: owner, repo: repo, branch: branch, dir: dir };
}

/** 64 位十六进制校验 */
export function isSha256Hex(value: string): boolean {
  if (value.length !== 64) {
    return false;
  }
  for (let i = 0; i < value.length; i++) {
    const c: string = value.charAt(i);
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
      return false;
    }
  }
  return true;
}

/** 相对路径合法性：禁止绝对路径、空段、'.'/'..' 与反斜杠 */
export function isSafeRelPath(path: string): boolean {
  if (path.length === 0 || path.startsWith('/') || path.indexOf('\\') >= 0) {
    return false;
  }
  const segments: string[] = path.split('/');
  for (const seg of segments) {
    if (seg.length === 0 || seg === '.' || seg === '..') {
      return false;
    }
  }
  return true;
}

/**
 * 解析 MANIFEST.sha256（每行 "<sha256>  <相对路径>"）。
 * 忽略空行与注释行；非法 sha256 或不安全路径的行直接跳过，避免污染增量比对。
 */
export function parseManifestSha256(text: string): DirFileEntry[] {
  const out: DirFileEntry[] = [];
  const seen: Set<string> = new Set<string>();
  const lines: string[] = text.split(/\r?\n/);
  for (const rawLine of lines) {
    const line: string = rawLine.trim();
    if (line.length === 0 || line.startsWith('#')) {
      continue;
    }
    const m: RegExpMatchArray | null = line.match(/^([0-9a-fA-F]{64})\s+(.+)$/);
    if (m === null) {
      continue;
    }
    const sha: string = m[1].toLowerCase();
    const relPath: string = m[2].trim();
    if (!isSha256Hex(sha) || !isSafeRelPath(relPath) || seen.has(relPath)) {
      continue;
    }
    seen.add(relPath);
    out.push({ sha256: sha, relPath: relPath });
  }
  return out;
}

/** logs_tree 响应中的单个条目（category: 'dir' | 'file' | 'lfs'） */
export interface GitCodeTreeItem {
  name: string;
  /** 仓库内完整路径（含 ref.dir 前缀），统一 '/' 分隔 */
  path: string;
  category: string;
  /** 文件字节数；接口返回字符串或数字，解析后统一为 number */
  size: number;
  md5: string;
  /** LFS 对象的 SHA-256 OID；普通文件为空串 */
  lfsOidSha256: string;
  /** Git blob SHA-1（普通文件用于 blob raw 下载通道） */
  blobId: string;
}

/** logs_tree 单页响应 */
export interface GitCodeTreePage {
  pageNum: number;
  pageSize: number;
  total: number;
  pageCount: number;
  content: GitCodeTreeItem[];
}

/** 从目录树提取的准确文件大小与 blob 标识（相对路径 -> 值） */
export interface DirTreeStats {
  sizeByPath: Map<string, number>;
  blobIdByPath: Map<string, string>;
}

/** 构造仓库目录树接口地址：subPath 为相对 ref.dir 的子目录路径（根目录传空串） */
export function gitCodeTreeApiUrl(ref: GitCodeDirRef, subPath: string, page: number): string {
  const project: string = `${ref.owner}%2F${ref.repo}`;
  const fullPath: string = subPath.length > 0 ? `${ref.dir}/${subPath}` : ref.dir;
  const query: string = `per_page=100&ref=${encodeURIComponent(ref.branch)}&path=${encodeURIComponent(fullPath)}&page=${page}&__s=aihub`;
  return `${GITCODE_TREE_API_BASE}/${project}/repository/logs_tree?${query}`;
}

/** 接口中的数字字段可能是 number 或字符串，统一转非负整数 */
function treeNumber(value: Object): number {
  if (typeof value === 'number') {
    return value > 0 ? value : 0;
  }
  if (typeof value === 'string') {
    const n: number = Number(value);
    return Number.isFinite(n) && n > 0 ? n : 0;
  }
  return 0;
}

/** 解析 logs_tree 单页响应；格式不符返回 null */
export function parseGitCodeTreePage(body: string): GitCodeTreePage | null {
  try {
    const parsed: Object = JSON.parse(body) as Object;
    const record: Record<string, Object> = parsed as Record<string, Object>;
    const rawContent: Object = record['content'];
    if (!Array.isArray(rawContent)) {
      return null;
    }
    const content: GitCodeTreeItem[] = [];
    for (const raw of rawContent as Object[]) {
      const item: Record<string, Object> = raw as Record<string, Object>;
      const name: string = typeof item['name'] === 'string' ? item['name'] as string : '';
      const path: string = typeof item['path'] === 'string' ? item['path'] as string : '';
      const category: string = typeof item['category'] === 'string' ? item['category'] as string : '';
      const md5: string = typeof item['md5'] === 'string' ? item['md5'] as string : '';
      const lfsOid: string = typeof item['lfs_oid_sha256'] === 'string' ? item['lfs_oid_sha256'] as string : '';
      const blobId: string = typeof item['blob_id'] === 'string' ? item['blob_id'] as string : '';
      if (name.length > 0 && path.length > 0 && category.length > 0) {
        content.push({
          name: name, path: path, category: category, size: treeNumber(item['size']),
          md5: md5, lfsOidSha256: lfsOid, blobId: blobId
        });
      }
    }
    return {
      pageNum: treeNumber(record['page_num']),
      pageSize: treeNumber(record['page_size']),
      total: treeNumber(record['total']),
      pageCount: treeNumber(record['page_count']),
      content: content
    };
  } catch (err) {
    return null;
  }
}

/** 校验清单文件的合理大小上限（8 MiB；清单为文本，远小于此值） */
const CHECKSUM_MANIFEST_MAX_BYTES: number = 8 * 1024 * 1024;

/**
 * 判断一个 logs_tree 条目是否为 SHA-256 校验清单文件（动态识别，不写死文件名）。
 * 条件：目录根下的普通小文件（非 LFS、非目录），文件名含 sha256 / checksum / manifest 特征。
 * 兼容 MANIFEST.sha256、SHA256SUMS.txt、SHA256SUMS、checksums.sha256 等命名。
 */
export function isChecksumManifestItem(item: GitCodeTreeItem, ref: GitCodeDirRef): boolean {
  if (item.category !== 'file' || item.size <= 0 || item.size > CHECKSUM_MANIFEST_MAX_BYTES) {
    return false;
  }
  const prefix: string = `${ref.dir}/`;
  if (!item.path.startsWith(prefix)) {
    return false;
  }
  const relPath: string = item.path.substring(prefix.length);
  // 仅目录根下的清单，避免把子目录同名文件误判
  if (!isSafeRelPath(relPath) || relPath.includes('/')) {
    return false;
  }
  const lower: string = item.name.toLowerCase();
  // 排除单产物伴生校验文件（*.omc.sha256 / *.bin.sha256）及 JSON 元数据（如 v0.2.0_manifest.json）
  if (lower.endsWith('.json') || lower.endsWith('.omc.sha256') || lower.endsWith('.bin.sha256') ||
    lower.endsWith('.weight.sha256')) {
    return false;
  }
  return lower.includes('sha256') || lower.includes('checksum') || lower.includes('manifest');
}

/**
 * 从目录树动态发现全部校验清单候选，按可信度排序（含 sha256 优先，其次体积小的）。
 * 调用方依次尝试，直到某个候选返回可解析的清单；避免依赖任何写死的文件名。
 */
export function checksumManifestCandidates(items: GitCodeTreeItem[], ref: GitCodeDirRef): GitCodeTreeItem[] {
  const out: GitCodeTreeItem[] = [];
  for (const item of items) {
    if (isChecksumManifestItem(item, ref)) {
      out.push(item);
    }
  }
  out.sort((a: GitCodeTreeItem, b: GitCodeTreeItem): number => {
    const aSha: number = a.name.toLowerCase().includes('sha256') ? 0 : 1;
    const bSha: number = b.name.toLowerCase().includes('sha256') ? 0 : 1;
    if (aSha !== bSha) {
      return aSha - bSha;
    }
    if (a.size !== b.size) {
      return a.size - b.size;
    }
    return a.name < b.name ? -1 : (a.name > b.name ? 1 : 0);
  });
  return out;
}

/**
 * 由 logs_tree 条目生成文件清单（相对路径 + LFS OID）。
 * 目录项与动态识别出的校验清单文件自身忽略；非 LFS 文件 sha256 留空，由清单补全。
 */
export function manifestFromTreeItems(items: GitCodeTreeItem[], ref: GitCodeDirRef): DirFileEntry[] {
  const prefix: string = `${ref.dir}/`;
  const out: DirFileEntry[] = [];
  const seen: Set<string> = new Set<string>();
  for (const item of items) {
    if (item.category === 'dir' || !item.path.startsWith(prefix)) {
      continue;
    }
    const relPath: string = item.path.substring(prefix.length);
    if (!isSafeRelPath(relPath) || seen.has(relPath) || isChecksumManifestItem(item, ref)) {
      continue;
    }
    seen.add(relPath);
    const sha: string = item.category === 'lfs' && isSha256Hex(item.lfsOidSha256)
      ? item.lfsOidSha256.toLowerCase() : '';
    out.push({ sha256: sha, relPath: relPath });
  }
  return out;
}

/** 由 logs_tree 条目提取每个文件的准确字节数与 blob 标识 */
export function treeStatsFromItems(items: GitCodeTreeItem[], ref: GitCodeDirRef): DirTreeStats {
  const prefix: string = `${ref.dir}/`;
  const sizeByPath: Map<string, number> = new Map<string, number>();
  const blobIdByPath: Map<string, string> = new Map<string, string>();
  for (const item of items) {
    if (item.category === 'dir' || !item.path.startsWith(prefix)) {
      continue;
    }
    const relPath: string = item.path.substring(prefix.length);
    if (!isSafeRelPath(relPath)) {
      continue;
    }
    sizeByPath.set(relPath, item.size);
    if (item.blobId.length > 0) {
      blobIdByPath.set(relPath, item.blobId);
    }
  }
  return { sizeByPath: sizeByPath, blobIdByPath: blobIdByPath };
}

/** 普通文件的 raw 下载地址（raw.gitcode.com 对 .omc 等二进制返回 403「暂不支持预览」，仅作兜底） */
export function gitCodeRawFileUrl(ref: GitCodeDirRef, relPath: string): string {
  return `https://raw.gitcode.com/${ref.owner}/${ref.repo}/raw/${ref.branch}/${ref.dir}/${relPath}`;
}

/**
 * 普通文件的 blob raw 下载地址：走 web-api 按 Git blob SHA-1 原样取二进制字节，
 * 避开 raw.gitcode.com 对 .omc 等二进制文件的 403「暂不支持预览」拦截。
 * file_name 取文件名（basename），实测与大小、SHA-256 完全一致。
 */
export function gitCodeBlobRawUrl(ref: GitCodeDirRef, blobId: string, fileName: string): string {
  const project: string = `${ref.owner}%2F${ref.repo}`;
  return `${GITCODE_TREE_API_BASE}/${project}/repository/blobs/${blobId}/raw?file_name=${encodeURIComponent(fileName)}`;
}

/** LFS 批量换取下载链接的 endpoint */
export function gitCodeLfsBatchUrl(ref: GitCodeDirRef): string {
  return `https://gitcode.com/${ref.owner}/${ref.repo}.git/info/lfs/objects/batch`;
}

/** 构造 LFS batch 请求体（sha256 即 OID；跳过空/非法 OID，避免非 LFS 文件污染请求） */
export function gitCodeLfsBatchBody(entries: DirFileEntry[]): string {
  const objects: LfsBatchObject[] = [];
  const seen: Set<string> = new Set<string>();
  for (const entry of entries) {
    if (!isSha256Hex(entry.sha256) || seen.has(entry.sha256)) {
      continue;
    }
    seen.add(entry.sha256);
    const obj: LfsBatchObject = { oid: entry.sha256 };
    objects.push(obj);
  }
  const body: LfsBatchBody = { operation: 'download', transfers: ['basic'], objects: objects };
  return JSON.stringify(body);
}

/** LFS 对象的下载信息：带签名 CDN 链接（约 10 分钟有效）与文件字节数 */
export interface DirLfsInfo {
  href: string;
  size: number;
}

/**
 * 解析 LFS batch 响应，返回 oid -> { href, size }。
 * 非 LFS 对象会带 error(404) 且 href 为空，不纳入结果（交由 raw 通道下载）。
 */
export function parseGitCodeLfsBatch(body: string): Map<string, DirLfsInfo> {
  const result: Map<string, DirLfsInfo> = new Map<string, DirLfsInfo>();
  const parsed: Object = JSON.parse(body) as Object;
  const objects: Object[] = (parsed as Record<string, Object>)['objects'] as Object[];
  if (!Array.isArray(objects)) {
    return result;
  }
  for (const item of objects) {
    const obj: Record<string, Object> = item as Record<string, Object>;
    const oid: string = typeof obj['oid'] === 'string' ? (obj['oid'] as string).toLowerCase() : '';
    if (!isSha256Hex(oid)) {
      continue;
    }
    if (obj['error'] !== undefined && obj['error'] !== null) {
      continue;
    }
    const actions: Record<string, Object> | undefined = obj['actions'] as Record<string, Object> | undefined;
    const download: Record<string, Object> | undefined =
      actions !== undefined && actions !== null ? (actions['download'] as Record<string, Object>) : undefined;
    const href: string = download !== undefined && download !== null && typeof download['href'] === 'string'
      ? download['href'] as string : '';
    if (href.length > 0) {
      const size: number = typeof obj['size'] === 'number' ? obj['size'] as number : 0;
      result.set(oid, { href: href, size: size });
    }
  }
  return result;
}

/**
 * 按本地已有文件的 SHA-256 规划增量下载。
 * localShaByPath: 相对路径 -> 本地文件 SHA-256；缺失或不一致则下载。
 * lfsByOid: LFS batch 得到的 oid -> { href, size }；没有则走 raw 通道。
 * treeStats: 可选，来自 logs_tree 的准确字节数（免去 HEAD 探测）与 blob 标识（普通文件走 blob raw 通道）。
 * 同一 sha256 的多个文件共享同一条 LFS 链接（如重复的 SubGraph 权值）。
 */
export function planGitCodeIncremental(manifest: DirFileEntry[], localShaByPath: Map<string, string>,
  lfsByOid: Map<string, DirLfsInfo>, ref: GitCodeDirRef, treeStats?: DirTreeStats): DirPlanItem[] {
  const plan: DirPlanItem[] = [];
  for (const entry of manifest) {
    const local: string | undefined = localShaByPath.get(entry.relPath);
    if (entry.sha256.length > 0 && local !== undefined && local.toLowerCase() === entry.sha256) {
      plan.push({ entry: entry, action: 'skip', url: '', lfs: false, size: 0 });
      continue;
    }
    const info: DirLfsInfo | undefined = lfsByOid.get(entry.sha256);
    const treeSize: number | undefined = treeStats !== undefined
      ? treeStats.sizeByPath.get(entry.relPath) : undefined;
    const size: number = treeSize !== undefined && treeSize > 0
      ? treeSize : (info !== undefined ? info.size : 0);
    if (info !== undefined && info.href.length > 0) {
      plan.push({ entry: entry, action: 'download', url: info.href, lfs: true, size: size });
    } else {
      const blobId: string | undefined = treeStats !== undefined
        ? treeStats.blobIdByPath.get(entry.relPath) : undefined;
      const sep: number = entry.relPath.lastIndexOf('/');
      const fileName: string = sep >= 0 ? entry.relPath.substring(sep + 1) : entry.relPath;
      const url: string = blobId !== undefined && blobId.length > 0
        ? gitCodeBlobRawUrl(ref, blobId, fileName)
        : gitCodeRawFileUrl(ref, entry.relPath);
      plan.push({ entry: entry, action: 'download', url: url, lfs: false, size: size });
    }
  }
  return plan;
}

/** 版本名取目录最后一段（如 Qwen4-35B-A3B-X90-MegaKernel-20261229-1920） */
export function gitCodeDirVersion(ref: GitCodeDirRef): string {
  const idx: number = ref.dir.lastIndexOf('/');
  return idx >= 0 ? ref.dir.substring(idx + 1) : ref.dir;
}

/** 一个可独立下载/安装的 GitCode 版本（拍平后每个版本在社区列表独立成行） */
export interface GitCodeDirVariant {
  dirUrl: string;
  dirVersion: string;
}

/**
 * 写死配置：启用 GitCode 目录增量下载的模型（enName -> 版本列表）。
 * 每个版本拍平为一个独立社区条目，拥有独立的版本化 id 与安装目录；
 * 命中者下载/更新走目录增量通道，其余模型不展示。
 * 后续新增版本只需在此追加一条。
 */
const GITCODE_DIR_VARIANTS_BY_EN_NAME: Record<string, GitCodeDirVariant[]> = {
  'Qwen4-35B-A3B': [
    {
      dirUrl: 'https://gitcode.com/openharmony-models/Qwen4-35B-A3B/tree/master/Qwen4-35B-A3B-X90-EdgeMoE-v0.2.0-HighPerf-LowMem-20261231',
      dirVersion: 'Qwen4-35B-A3B-X90-EdgeMoE-v0.2.0-HighPerf-LowMem-20261231'
    },
    {
      dirUrl: 'https://gitcode.com/openharmony-models/Qwen4-35B-A3B/tree/master/Qwen4-35B-A3B',
      dirVersion: 'Qwen4-35B-A3B'
    }
  ]
};

/** 查询模型在 GitCode 上可拍平的全部版本；未配置返回空数组 */
export function gitCodeDirVariantsForModel(enName: string): GitCodeDirVariant[] {
  const list: GitCodeDirVariant[] | undefined = GITCODE_DIR_VARIANTS_BY_EN_NAME[enName];
  return list !== undefined ? list : [];
}

/** 查询模型是否配置了 GitCode 目录增量通道；未配置返回空串（取首个版本地址） */
export function gitCodeDirUrlForModel(enName: string): string {
  const list: GitCodeDirVariant[] = gitCodeDirVariantsForModel(enName);
  return list.length > 0 ? list[0].dirUrl : '';
}

/** 查询模型在 GitCode 上可展示的版本名列表；未配置返回空数组 */
export function gitCodeDirVersionNamesForModel(enName: string): string[] {
  const out: string[] = [];
  for (const v of gitCodeDirVariantsForModel(enName)) {
    out.push(v.dirVersion);
  }
  return out;
}

/** 拍平后每个版本的稳定 id：社区模型 id + 版本名，保证两版本互不覆盖 */
export function gitCodeVersionedId(itemId: string, dirVersion: string): string {
  return `${itemId}::${dirVersion}`;
}
