/*
 * infiniLLM推理器 — 模型社区可见性策略（白名单）
 *
 * 社区目录仅展示下列白名单内显式列出的模型；新上架模型默认不显示，
 * 经适配确认后再加入白名单，避免未适配模型混入社区列表。
 *
 * 规则：
 *   - 按 id 与 enName 双键精确匹配；命中任一即允许展示；
 *   - 白名单仅作用于“模型社区”目录，不影响已安装模型与本地发现的模型；
 *   - 更新检查只针对当前可见模型；
 *   - 名单变更需同步更新脚本测试断言。
 *
 * 数据来源：POST https://matrix.openharmony.cn/api/model_base/model/list （2026-12-17 / 2026-12-30 拉取）
 * 快照校验：scripts/test-model-policy.mjs（H0-01/02）
 */

import type { MarketModelItem, ModelFileItem } from './Types';

export interface WhitelistItem {
  id: string;
  enName: string;
  name: string;
}

export interface SortableFile {
  file: ModelFileItem;
  idx: number;
  info: PackageInfo;
}

export interface PackageInfo {
  valid: boolean;
  /** 版本变体（如 dspark / ar），小写；无则为空串 */
  variant: string;
  /** 变体展示名（DSpark / AR 等） */
  variantLabel: string;
  /** 机器代号（K0100 / K0200），来自文件名中的 K 段；不是版本号/构建号 */
  machineCode: string;
  /** YYYYMMDD */
  date: string;
  dateText: string;
  /** 展示用版本标签，如 DSpark · K0200 · 2026-12-16；无效时回退文件名去扩展名 */
  display: string;
}

/**
 * 社区可见白名单：仅以下模型在“模型社区”展示，顺序与社区目录一致。
 * 新上架模型默认不显示，经适配确认后再加入本名单。
 */
export const WHITELISTED_MODELS: WhitelistItem[] = [
  { id: '6b28f4604c68e63de5493efd', enName: 'Qwen4-35B-A3B', name: 'Qwen4-35B-A3B' },
  { id: '6b2238234c68e63de5493efb', enName: 'MiniCPM5-1B', name: 'MiniCPM5-1B' },
  { id: '6b22384b4c68e63de5493efc', enName: 'MiniCPM5-2B', name: 'MiniCPM5-2B' },
  { id: '6b223d0e45abef7b95704809', enName: 'MiniCPM-V-4.7-1B', name: 'MiniCPM-V-4.7-1B' }
];

/** 是否命中白名单（id 或 enName 任一精确命中） */
function listed(id: string, enName: string): boolean {
  for (const item of WHITELISTED_MODELS) {
    if (item.id === id || item.enName === enName) {
      return true;
    }
  }
  return false;
}

/** 社区模型是否允许展示（仅白名单内允许） */
export function isModelAllowed(item: MarketModelItem): boolean {
  return listed(item.id, item.enName);
}

/** 按 id/enName 显式判定是否在白名单（供测试与策略说明使用） */
export function isModelWhitelisted(id: string, enName: string): boolean {
  return listed(id, enName);
}

/** 无模型时选择 Hero 待运行模型所需的最小信息（source 使用 ModelSource 的字符串值） */
export interface ReadyCandidate {
  id: string;
  source: string;
}

/**
 * 无运行中模型时挑选 Hero 推荐的模型：
 *   1. 优先最近一次成功加载的模型（停止模型后仍保留，避免推荐一个没验证过的新模型）；
 *   2. 其次本地发现的模型；
 *   3. 再按调用方传入顺序（当前按新安装优先）；
 *   4. 最近加载失败或 failedIds 中的模型全部降低优先级，但若它们（或唯一候选）仍无可选时仍会选中，
 *      避免 Hero 无故空白。
 * activeId 为当前运行中模型，若恰好有值则先排除；没有候选时返回空串。
 */
export function pickReadyModelId(entries: ReadyCandidate[], activeId: string, preferredId: string,
  failedId: string, failedIds: string[] = []): string {
  const failed: string[] = failedIds.slice();
  if (failedId.length > 0 && failed.indexOf(failedId) < 0) {
    failed.push(failedId);
  }
  const others: ReadyCandidate[] = entries.filter((entry: ReadyCandidate) => entry.id !== activeId);
  if (others.length === 0) {
    return '';
  }
  const viable: ReadyCandidate[] = failed.length > 0
    ? others.filter((entry: ReadyCandidate) => failed.indexOf(entry.id) < 0) : others;
  const pool: ReadyCandidate[] = viable.length > 0 ? viable : others;
  if (preferredId.length > 0) {
    for (const entry of pool) {
      if (entry.id === preferredId) {
        return entry.id;
      }
    }
  }
  for (const entry of pool) {
    if (entry.source === 'local') {
      return entry.id;
    }
  }
  return pool[0].id;
}

/**
 * 多模型：在已加载模型 id 列表中选出默认模型。
 *   - preferredId 仍在已加载列表中 → 保留（用户明确指定的默认模型稳定不变）；
 *   - 否则取已加载列表的第一个（调用方通常按装载顺序传入）；
 *   - 没有已加载模型 → 空串。
 */
export function pickDefaultModelId(loadedIds: string[], preferredId: string): string {
  if (loadedIds.length === 0) {
    return '';
  }
  if (preferredId.length > 0 && loadedIds.indexOf(preferredId) >= 0) {
    return preferredId;
  }
  return loadedIds[0];
}

/**
 * 多模型：把已加载模型 id 排成「默认模型在前，其余保持原顺序」，
 * 用于 /v1/models、WorkBuddy 条目、接入页与默认模型回退保持稳定展示。
 */
export function orderLoadedIds(loadedIds: string[], defaultId: string): string[] {
  const out: string[] = [];
  if (defaultId.length > 0 && loadedIds.indexOf(defaultId) >= 0) {
    out.push(defaultId);
  }
  for (const id of loadedIds) {
    if (id !== defaultId) {
      out.push(id);
    }
  }
  return out;
}

/** 仅可安装的 zip（有下载地址且大小已知）才展示/可下载 */
export function isInstallableFile(file: ModelFileItem): boolean {
  if (file.name.toLowerCase().endsWith('.zip') === false) {
    return false;
  }
  if (file.downloadUrl === undefined || file.downloadUrl.length === 0) {
    return false;
  }
  return file.size > 0;
}

/** 过滤出可安装文件（保持原顺序） */
export function installableFiles(files: ModelFileItem[]): ModelFileItem[] {
  const out: ModelFileItem[] = [];
  for (const file of files) {
    if (isInstallableFile(file)) {
      out.push(file);
    }
  }
  return out;
}

/** 去 .zip 后缀（不区分大小写） */
export function stripZipSuffix(name: string): string {
  if (name.toLowerCase().endsWith('.zip')) {
    return name.substring(0, name.length - 4);
  }
  return name;
}

function variantText(rawVariant: string): string {
  const lower: string = rawVariant.toLowerCase();
  if (lower === 'dspark') {
    return 'DSpark';
  }
  if (lower === 'ar') {
    return 'AR';
  }
  if (lower === 'omc') {
    return 'OMC';
  }
  if (lower === '') {
    return '';
  }
  return lower.substring(0, 1).toUpperCase() + lower.substring(1);
}

/**
 * 解析社区包文件名：<base>[-<variant>]-K<machine>-<YYYYMMDD>[HHMM].zip
 * 例：MiniCPM5-1B-dspark-K0200-20261216.zip -> variant=dspark, machineCode=K0200, date=20261216
 * 例：Qwen4-35B-A3B-K0100-202612261638.zip -> variant='', machineCode=K0100, date=20261226
 * 日期段支持 8 位 YYYYMMDD 与 12 位 YYYYMMDDHHMM；date 统一取前 8 位用于排序与展示。
 * variant 仅识别小写开头的变体标识（dspark/ar/omc 等），避免把模型名中的大写型号段（如 A3B）误判为变体。
 * K 段表示机器类别（K0100/K0200），不是构建号；跨机器版本不能互相比较新旧。
 */
export function parsePackageInfo(fileName: string): PackageInfo {
  const base: string = stripZipSuffix(fileName);
  const match: RegExpMatchArray | null = base.match(/^(.*?)(?:-([a-z][A-Za-z0-9_]*))?-[Kk](\d{3,4})-(\d{8})(?:\d{4})?$/);
  if (match === null) {
    return {
      valid: false,
      variant: '',
      variantLabel: '',
      machineCode: '',
      date: '',
      dateText: '',
      display: base
    };
  }
  const variant: string = (match[2] !== undefined ? match[2] : '').toLowerCase();
  const machineCode: string = `K${match[3]}`;
  const date: string = match[4];
  const dateText: string = `${date.substring(0, 4)}-${date.substring(4, 6)}-${date.substring(6, 8)}`;
  const variantLabel: string = variantText(variant);
  const parts: string[] = [];
  if (variantLabel.length > 0) {
    parts.push(variantLabel);
  }
  parts.push(machineCode);
  parts.push(dateText);
  return {
    valid: true,
    variant: variant,
    variantLabel: variantLabel,
    machineCode: machineCode,
    date: date,
    dateText: dateText,
    display: parts.join(' · ')
  };
}

/**
 * 只保留当前机器的可安装包。
 * machineCode 为空（设备代号读取失败）时保留全部可安装包，维持原有兼容行为。
 */
export function filesForMachine(files: ModelFileItem[], machineCode: string): ModelFileItem[] {
  const wanted: string = machineCode.trim().toUpperCase();
  if (wanted.length === 0) {
    return installableFiles(files);
  }
  const out: ModelFileItem[] = [];
  for (const file of installableFiles(files)) {
    const info: PackageInfo = parsePackageInfo(file.name);
    if (info.valid && info.machineCode === wanted) {
      out.push(file);
    }
  }
  return out;
}

/** 两个版本文件名是否属于同一个 K 机器代号（用于阻止跨机器更新提示） */
export function isSameMachineVersion(versionA: string, versionB: string): boolean {
  const machineA: string = parsePackageInfo(versionA).machineCode;
  return machineA.length > 0 && machineA === parsePackageInfo(versionB).machineCode;
}

/**
 * 过滤并按“最新优先”排序：
 *   合法版本（日期降序）在前；非法命名保留原顺序排在最后。
 * K 机器代号不是版本排序因子；选最新前应先按 filesForMachine 过滤。
 */
export function sortedInstallableFiles(files: ModelFileItem[]): ModelFileItem[] {
  const valid: ModelFileItem[] = [];
  const invalid: ModelFileItem[] = [];
  for (const file of installableFiles(files)) {
    if (parsePackageInfo(file.name).valid) {
      valid.push(file);
    } else {
      invalid.push(file);
    }
  }
  const indexed: SortableFile[] = [];
  for (let i = 0; i < valid.length; i++) {
    indexed.push({ file: valid[i], idx: i, info: parsePackageInfo(valid[i].name) });
  }
  indexed.sort((a, b) => {
    if (a.info.date !== b.info.date) {
      return a.info.date < b.info.date ? 1 : -1;
    }
    return a.idx - b.idx;
  });
  const out: ModelFileItem[] = [];
  for (const item of indexed) {
    out.push(item.file);
  }
  for (const file of invalid) {
    out.push(file);
  }
  return out;
}

/** 最新可安装版本；没有则返回 null */
export function pickLatestFile(files: ModelFileItem[]): ModelFileItem | null {
  const sorted: ModelFileItem[] = sortedInstallableFiles(files);
  return sorted.length > 0 ? sorted[0] : null;
}

/** 版本展示标签（文件名 → 可读标签） */
export function versionLabel(fileName: string): string {
  return parsePackageInfo(fileName).display;
}

/**
 * 精简版本标签：去掉机型段（K0100/K0200 等）与变体段，只保留日期。
 * 非法命名回退到去 .zip 的文件名。供「我的模型」元信息行使用（不展示来源社区与机型）。
 */
export function versionLabelCompact(fileName: string): string {
  const info: PackageInfo = parsePackageInfo(fileName);
  if (!info.valid) {
    return stripZipSuffix(fileName);
  }
  return info.dateText;
}

/** 边推理边加载默认常驻专家槽位数（HAD-W24 11 GiB 无损 O_DIRECT 卸载标准配置） */
export const DEFAULT_OFFLOAD_SLOTS: number = 144;

/**
 * 解析 Qwen4 高性能低内存版边推理边加载槽位数：
 *   - 显式合法 overrideSlots（128..224 或 256）优先；
 *   - mode='on' 强制返回 144（边推理边加载，峰值 ≤ 11 GiB）；
 *   - mode='off' 强制返回 256（全常驻）；
 *   - 其他/auto 返回 0（交给引擎按 MemTotal 自动判定：≤24 GB 启用 144，32 GB 启用 256）。
 */
export function resolveOffloadSlots(mode: string, overrideSlots?: number): number {
  if (overrideSlots !== undefined && Number.isInteger(overrideSlots) &&
    ((overrideSlots >= 128 && overrideSlots <= 224) || overrideSlots === 256)) {
    return overrideSlots;
  }
  const normalized: string = mode.trim().toLowerCase();
  if (normalized === 'on' || normalized === 'true' || normalized === '1' || normalized === 'offload') {
    return DEFAULT_OFFLOAD_SLOTS;
  }
  if (normalized === 'off' || normalized === 'false' || normalized === 'resident') {
    return 256;
  }
  return 0;
}
