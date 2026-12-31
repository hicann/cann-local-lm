/*
 * infiniLLM推理器 — 模型包布局识别（纯逻辑，便于 host 单测）
 *
 * 社区 zip 解压后可能存在多种目录形态：
 *   1. 产物文件直接位于模型目录（平铺）；
 *   2. 解压后多套一层或多层版本目录（如 MiniCPM-V4.7-1B-K0200-20261214/）；
 *   3. 引擎原生布局（prefill/prefill.omc + decode/decode.omc）。
 * 这里统一找出真正包含产物的“包根目录”，ModelStore 后续所有相对路径
 * （api_config / omc / 权重 / tokenizer / meta）都按包根解析，避免路径错位。
 *
 * 通过注入的 LayoutFs 访问文件系统，不在本文件依赖任何 ArkTS 文件 API。
 */

export interface LayoutFs {
  exists(path: string): boolean;
  isDir(path: string): boolean;
  list(path: string): string[];
}

/** 最多向下找几层（防极端目录结构导致启动时长时间遍历） */
export const MAX_LAYOUT_DEPTH: number = 4;

function joinPath(dir: string, name: string): string {
  if (dir.endsWith('/')) {
    return dir + name;
  }
  return dir + '/' + name;
}

function hasFile(fs: LayoutFs, dir: string, name: string): boolean {
  return fs.exists(joinPath(dir, name));
}

function baseName(path: string): string {
  const index = path.lastIndexOf('/');
  return index >= 0 ? path.substring(index + 1) : path;
}

/**
 * 从 .omc 列表中挑出 prefill/decode 图：
 *   - 显式 prefill.omc / decode.omc / model.omc 优先，忽略目录遍历顺序；
 *   - dspark 的 *_spec.omc 视为 decode；
 *   - vision / mtp_ / draft_ 图与 prefill_* 扩展档位图不抢占主图；
 *   - 无 decode.omc / model.omc 时，若存在 verify_s4.omc（或 verify_*.omc）则回退其作为 decode/verify 图；
 *   - 其它名字按出现顺序兜底；只有一个 .omc 时双图位同指。
 */
export function pickOmcPair(omcs: string[]): string[] {
  if (omcs.length === 0) {
    return ['', ''];
  }
  let prefill = '';
  let decode = '';
  let modelPath = '';
  let verifyS4 = '';
  let verifyOther = '';
  let fallbackPrefill = '';
  for (const path of omcs) {
    const name = baseName(path).toLowerCase();
    if (name === 'prefill.omc') {
      if (prefill.length === 0) {
        prefill = path;
      }
    } else if (name === 'decode.omc') {
      if (decode.length === 0) {
        decode = path;
      }
    } else if (name.indexOf('_spec') >= 0) {
      if (decode.length === 0) {
        decode = path;
      }
    } else if (name === 'verify_s4.omc') {
      if (verifyS4.length === 0) {
        verifyS4 = path;
      }
    } else if (name.indexOf('verify') === 0) {
      if (verifyOther.length === 0) {
        verifyOther = path;
      }
    } else if (name.indexOf('vision') === 0 || name.indexOf('mtp_') === 0 || name.indexOf('draft_') === 0) {
      // 视觉 / MTP 草稿图不参与语言模型 prefill/decode 配对
    } else if (name.indexOf('prefill') === 0) {
      // prefill_s128.omc / prefill_s512_mrope.omc 等多档位图仅在缺少 prefill.omc 时兜底，不充当 decode
      if (fallbackPrefill.length === 0) {
        fallbackPrefill = path;
      }
    } else if (name === 'model.omc') {
      if (modelPath.length === 0) {
        modelPath = path;
      }
    } else if (fallbackPrefill.length === 0) {
      fallbackPrefill = path;
    }
  }
  const verifyFallback = verifyS4.length > 0 ? verifyS4 : verifyOther;
  if (prefill.length === 0) {
    prefill = fallbackPrefill.length > 0 ? fallbackPrefill : (modelPath.length > 0 ? modelPath : decode);
  }
  if (decode.length === 0) {
    decode = modelPath.length > 0 ? modelPath : (verifyFallback.length > 0 ? verifyFallback : prefill);
  }
  return [prefill, decode];
}

/**
 * 该目录本身是否是一个模型包根：
 *   - 自描述入口 api_config.json 或 dspark 的 runner.json；
 *   - 平铺的 prefill.omc + decode.omc（或纯 MTP3 的 prefill.omc + verify_s4.omc）；
 *   - 引擎原生 prefill/prefill.omc + decode/decode.omc；
 *   - 兜底：目录内直接存在任意 .omc（单图简单产物）。
 */
export function isPackageRoot(fs: LayoutFs, dir: string): boolean {
  if (hasFile(fs, dir, 'api_config.json') || hasFile(fs, dir, 'runner.json')) {
    return true;
  }
  if (hasFile(fs, dir, 'prefill.omc') && (hasFile(fs, dir, 'decode.omc') || hasFile(fs, dir, 'verify_s4.omc'))) {
    return true;
  }
  if (hasFile(fs, dir, 'prefill/prefill.omc') && hasFile(fs, dir, 'decode/decode.omc')) {
    return true;
  }
  for (const name of fs.list(dir)) {
    if (name.toLowerCase().endsWith('.omc') && !fs.isDir(joinPath(dir, name))) {
      return true;
    }
  }
  return false;
}

function collectPackageRoots(fs: LayoutFs, dir: string, depth: number, out: string[]): void {
  if (depth > MAX_LAYOUT_DEPTH || out.length > 1) {
    return;
  }
  if (isPackageRoot(fs, dir)) {
    out.push(dir);
    return;
  }
  if (depth === MAX_LAYOUT_DEPTH) {
    return;
  }
  for (const name of fs.list(dir)) {
    if (name.length === 0 || name.charAt(0) === '.') {
      continue;
    }
    const child = joinPath(dir, name);
    if (!fs.isDir(child)) {
      continue;
    }
    collectPackageRoots(fs, child, depth + 1, out);
  }
}

/**
 * 返回 dir 下唯一的模型包根。
 *   - dir 本身就是包根 → 直接返回 dir；
 *   - dir 下恰好有一个（可嵌套的）包根 → 返回该包根；
 *   - 找不到或多个候选 → 原样返回 dir（交给 buildEntry 的旧兜底逻辑，
 *     不静默挑一个可能选错的目录）。
 */
export function findLayoutRoot(fs: LayoutFs, dir: string): string {
  const out: string[] = [];
  collectPackageRoots(fs, dir, 0, out);
  return out.length === 1 ? out[0] : dir;
}

/** 模型 meta 里与工作区大小相关的字段（仅取用到的子集） */
interface MetaContextSection {
  max_io_tokens?: number;
  kv_cache_max_len?: number;
}

interface MetaContextFile {
  model_config?: MetaContextSection;
}

/**
 * 从模型 meta JSON 文本读取上下文总预算（输入 + 输出共用的 token 上限）。
 * 优先取 model_config.max_io_tokens（引擎的请求总预算闸）；
 * 缺省时回落到 kv_cache_max_len（KV 容量）。都无法读取时返回 0，由调用方兜底。
 */
export function contextBudgetFromMetaText(metaText: string): number {
  if (metaText.length === 0) {
    return 0;
  }
  let meta: MetaContextFile;
  try {
    meta = JSON.parse(metaText) as MetaContextFile;
  } catch (err) {
    return 0;
  }
  const config: MetaContextSection | undefined = meta.model_config;
  if (config === undefined || config === null) {
    return 0;
  }
  const io: number | undefined = config.max_io_tokens;
  if (io !== undefined && io > 0) {
    return io;
  }
  const kv: number | undefined = config.kv_cache_max_len;
  if (kv !== undefined && kv > 0) {
    return kv;
  }
  return 0;
}

/** 标准交付包类型（非 Legacy） */
export const PACKAGE_KIND_MINICPM5: string = 'minicpm5';
export const PACKAGE_KIND_V47: string = 'v47';
export const PACKAGE_KIND_LEGACY: string = 'legacy';

/** 视觉塔资产探测结果（同时兼容 Qwen4 子目录/下划线布局与 MiniCPM-V4.7 布局） */
export interface VisionAssets {
  visionOmc: string;
  visionWeightDir: string;
  hasVision: boolean;
}

/** 标准交付包（MiniCPM5 / V4.7）布局探测结果；目录名不参与判定 */
export interface PackageProbe {
  kind: string;
  root: string;
  metaJson: string;
  prefillOmc: string;
  decodeOmc: string;
  visionOmc: string;
  languageWeightDir: string;
  visionWeightDir: string;
  embeddingWeights: string;
  tokenizerPath: string;
  tokenizerType: string;
  chatTemplatePath: string;
  constantsDir: string;
  hasVision: boolean;
  /** 是否按共享权值方式装载（minicpm-bench v7：CHS MiniCPM5 的 meta.json 包为 true） */
  sharedWeight: boolean;
}

function emptyProbe(dir: string): PackageProbe {
  return {
    kind: PACKAGE_KIND_LEGACY,
    root: dir,
    metaJson: '',
    prefillOmc: '',
    decodeOmc: '',
    visionOmc: '',
    languageWeightDir: '',
    visionWeightDir: '',
    embeddingWeights: '',
    tokenizerPath: '',
    tokenizerType: '',
    chatTemplatePath: '',
    constantsDir: '',
    hasVision: false,
    sharedWeight: false
  };
}

function dirHasWeightFile(fs: LayoutFs, dir: string): boolean {
  if (!fs.isDir(dir)) {
    return false;
  }
  for (const name of fs.list(dir)) {
    const lower = name.toLowerCase();
    if (lower.endsWith('.weight') && !fs.isDir(joinPath(dir, name))) {
      return true;
    }
  }
  return false;
}

function findConfigByPrefix(fs: LayoutFs, dir: string, prefix: string, suffix: string): string {
  const names: string[] = fs.list(dir).slice().sort();
  for (const name of names) {
    const lower = name.toLowerCase();
    const full = joinPath(dir, name);
    if (lower.indexOf(prefix) === 0 && lower.endsWith(suffix) && !fs.isDir(full)) {
      return full;
    }
  }
  return '';
}

/**
 * 探测模型包根目录中的视觉塔资产（兼容 Qwen4 与 MiniCPM-V4.7）：
 *   1. Qwen4 子目录布局：<dir>/vision/vision.omc（可选伴生 <dir>/vision/weight/*.weight）；
 *   2. 根目录布局：<dir>/vision.omc + <dir>/vision_weight/*.weight（Qwen4）
 *      或 <dir>/vision.omc + <dir>/vision-weight/*.weight（MiniCPM-V4.7）。
 * 根目录 <dir>/vision.omc 缺少权重目录时保持 hasVision=false（保留 V4.7 完整性校验）。
 */
export function probeVisionAssets(fs: LayoutFs, dir: string): VisionAssets {
  const subOmc: string = joinPath(dir, 'vision/vision.omc');
  if (fs.exists(subOmc) && !fs.isDir(subOmc)) {
    const subWeight: string = joinPath(dir, 'vision/weight');
    const hasSubWeight: boolean = dirHasWeightFile(fs, subWeight);
    return {
      visionOmc: subOmc,
      visionWeightDir: hasSubWeight ? subWeight : '',
      hasVision: true
    };
  }
  const rootOmc: string = joinPath(dir, 'vision.omc');
  if (fs.exists(rootOmc) && !fs.isDir(rootOmc)) {
    const underscoreWeight: string = joinPath(dir, 'vision_weight');
    if (dirHasWeightFile(fs, underscoreWeight)) {
      return {
        visionOmc: rootOmc,
        visionWeightDir: underscoreWeight,
        hasVision: true
      };
    }
    const dashWeight: string = joinPath(dir, 'vision-weight');
    if (dirHasWeightFile(fs, dashWeight)) {
      return {
        visionOmc: rootOmc,
        visionWeightDir: dashWeight,
        hasVision: true
      };
    }
    return {
      visionOmc: rootOmc,
      visionWeightDir: '',
      hasVision: false
    };
  }
  return {
    visionOmc: '',
    visionWeightDir: '',
    hasVision: false
  };
}

/**
 * 探测标准交付包（MiniCPM5 / V4.7）布局：
 *   - 仅依据实际配置与文件，不依赖模型目录名；
 *   - MiniCPM5：prefill.omc + decode.omc + language-weight/*.weight
 *     + meta.json（CHS）或 minicpm5_*.json（CPro）；
 *   - V4.7：prefill.omc + decode.omc + minicpm_v4_7.json
 *     + language-weight/*.weight + vision.omc / vision-weight / 独立 embedding；
 *   - 含 api_config.json / runner.json / model.json 等 Legacy 入口时返回 LEGACY
 *     （同时填充 vision 子目录/视觉资产探测结果，供 Qwen4 等扁平原生包复用），
 *     由 ModelStore 保留既有识别逻辑；
 *   - 其余不完整目录返回 LEGACY（字段为空）。
 */
export function probePackage(fs: LayoutFs, dir: string): PackageProbe {
  const probe: PackageProbe = emptyProbe(dir);
  // Legacy 自描述入口优先，避免抢占旧布局；仍顺带探测 Qwen4 等包的视觉资产
  if (hasFile(fs, dir, 'api_config.json') || hasFile(fs, dir, 'runner.json') ||
    hasFile(fs, dir, 'model.json')) {
    const vision: VisionAssets = probeVisionAssets(fs, dir);
    probe.visionOmc = vision.visionOmc;
    probe.visionWeightDir = vision.visionWeightDir;
    probe.hasVision = vision.hasVision;
    return probe;
  }
  const prefill = joinPath(dir, 'prefill.omc');
  const decode = joinPath(dir, 'decode.omc');
  const languageWeightDir = joinPath(dir, 'language-weight');
  if (!fs.exists(prefill) || !fs.exists(decode) || !dirHasWeightFile(fs, languageWeightDir)) {
    return probe;
  }
  let kind = '';
  let metaJson = '';
  const v47Meta = joinPath(dir, 'minicpm_v4_7.json');
  if (fs.exists(v47Meta)) {
    kind = PACKAGE_KIND_V47;
    metaJson = v47Meta;
  } else {
    const knownConfigs: string[] = [
      joinPath(dir, 'minicpm5_1b.json'),
      joinPath(dir, 'minicpm5_2b.json')
    ];
    for (const candidate of knownConfigs) {
      if (metaJson.length === 0 && fs.exists(candidate)) {
        metaJson = candidate;
      }
    }
    if (metaJson.length === 0) {
      metaJson = findConfigByPrefix(fs, dir, 'minicpm5_', '.json');
    }
    if (metaJson.length === 0) {
      const chsMeta = joinPath(dir, 'meta.json');
      if (fs.exists(chsMeta)) {
        metaJson = chsMeta;
      }
    }
    if (metaJson.length > 0) {
      kind = PACKAGE_KIND_MINICPM5;
    }
  }
  if (kind.length === 0 || metaJson.length === 0) {
    return probe;
  }
  probe.kind = kind;
  probe.metaJson = metaJson;
  probe.prefillOmc = prefill;
  probe.decodeOmc = decode;
  probe.languageWeightDir = languageWeightDir;
  const vision: VisionAssets = probeVisionAssets(fs, dir);
  probe.visionOmc = vision.visionOmc;
  probe.visionWeightDir = vision.visionWeightDir;
  probe.hasVision = vision.hasVision;
  const embedding = joinPath(dir, 'minicpm_v4_7.embedding_weights');
  if (kind === PACKAGE_KIND_V47 && fs.exists(embedding)) {
    probe.embeddingWeights = embedding;
  }
  const tokenizer = joinPath(dir, 'tokenizer.json');
  if (fs.exists(tokenizer)) {
    probe.tokenizerPath = tokenizer;
  }
  const template = joinPath(dir, 'chat_template.jinja');
  if (fs.exists(template)) {
    probe.chatTemplatePath = template;
  }
  const constants = joinPath(dir, 'constants');
  if (fs.isDir(constants)) {
    probe.constantsDir = constants;
  }
  // 与 minicpm-bench v7 运行参数一致：MiniCPM5 走独立 MiniCPM 分词，V4.7 走 Qwen
  probe.tokenizerType = kind === PACKAGE_KIND_V47 ? 'Qwen' : 'MiniCPM';
  // minicpm-bench v7：带 meta.json 的 MiniCPM5 包开启 prefill/decode 共享权值绑定
  probe.sharedWeight = kind === PACKAGE_KIND_MINICPM5 &&
    baseName(metaJson).toLowerCase() === 'meta.json';
  return probe;
}
