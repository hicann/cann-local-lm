/*
 * infiniLLM推理器 — 模型库（index.json + 磁盘扫描 + 产物识别）
 *
 * 产物识别规则：
 *   1. api_config.json 是产物入口描述（modelPath / weightDir / tokenizerPath / tokenizerType …）；
 *   2. 扁平布局下的 *_spec.omc 视为 decode 图，其余为 prefill 图；仅一个 .omc 时双图位同指；
 *   3. meta 优先取与 prefill 同名的 .json；
 *   4. 外置权重目录含 SubGraph_*.weight 时，prefill/decode 权重都指向该目录；
 *   5. tokenizer 取 api_config.tokenizerPath 或 dir/tokenizer.json，tokenizerType 整数经映射表转字符串。
 *
 * 约束：解压后不得重命名/搬动伴生文件（引擎按相对路径引用）。
 */

import { fileIo as fs } from '@kit.CoreFileKit';
import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { ModelEntry, ModelSource, ModelState, SelfTestState } from '../model/Types';
import { DIR_MODELS, ENABLE_MINICPM_SPECULATIVE, FILE_MODEL_INDEX } from '../model/Constants';
import {
  findLayoutRoot, LayoutFs, PackageProbe, pickOmcPair, probePackage, probeVisionAssets, VisionAssets,
  PACKAGE_KIND_LEGACY, PACKAGE_KIND_V47
} from '../model/ModelLayout';
import cannlmcore from 'libcannlmcore.so';
import { LogService } from './LogService';
import { matchesPlatform } from './Platform';

const TAG: string = 'ModelStore';
const PLATFORM_REJECT_REASON: string = '模型包目标平台与当前设备不匹配或平台证据不足，已拒绝';

/** api_config.json（社区产物自带，仅取用与集成相关的子集） */
interface ApiConfig {
  modelPath?: string;
  prefillModelPath?: string;
  modelConfigPath?: string;
  embeddingPath?: string;
  weightDir?: string;
  tokenizerType?: number | string;
  tokenizerPath?: string;
  stopSeq?: string[];
  temperature?: number;
  topK?: number;
  topP?: number;
  maxGenTokens?: number;
  repetitionPenalty?: number;
  chatTemplate?: string;
}

/** dspark 投机解码产物的 runner.json（相对路径按产物目录解析） */
interface DsparkRunner {
  prefill_omc?: string;
  prefill_weight?: string;
  target_omc?: string;
  target_weight?: string;
  verify_omc?: string;
  verify_weight?: string;
  meta_json?: string;
  draft_omc?: string;
  draft_weight?: string;
  context_omc?: string;
  context_weight?: string;
  context_prefill_omc?: string;
  markov_w1?: string;
  markov_w2?: string;
  tokenizer?: string;
  dspark_config_json?: string;
  shared_weight?: boolean;
  speculative?: boolean;
}

interface DsparkJsonConfig {
  verify_len?: number;
}

interface DsparkConfigFile {
  config?: DsparkJsonConfig;
  verify_len?: number;
}

/** 目录扫描结果（内部用） */
interface ScanResult {
  omcs: string[];
  jsons: string[];
  weightDirs: string[];
  totalSize: number;
  hasTokenizer: boolean;
}

function joinPath(a: string, b: string): string {
  if (a.endsWith('/')) {
    return a + b;
  }
  return a + '/' + b;
}

function baseName(path: string): string {
  const index = path.lastIndexOf('/');
  return index >= 0 ? path.substring(index + 1) : path;
}

function stripExt(name: string, ext: string): string {
  if (name.toLowerCase().endsWith(ext)) {
    return name.substring(0, name.length - ext.length);
  }
  return name;
}

function readJson<T>(path: string): T | null {
  try {
    if (!fs.accessSync(path)) {
      return null;
    }
    return JSON.parse(fs.readTextSync(path)) as T;
  } catch (err) {
    return null;
  }
}

function readTextFile(path: string): string {
  try {
    if (path.length === 0 || !fs.accessSync(path)) {
      return '';
    }
    return fs.readTextSync(path);
  } catch (err) {
    return '';
  }
}

/** 平台过滤：以 service/Platform.matchesPlatform 为唯一判定入口，异常按不通过处理 */
function platformAllowed(entry: ModelEntry): boolean {
  try {
    return matchesPlatform(entry);
  } catch (err) {
    LogService.warn(TAG, `平台判定异常，按不兼容处理：${entry.name}`);
    return false;
  }
}

/** buildEntry 平台门禁已判定的拒绝标记，避免重复扫描 OMC */
function isPlatformRejected(entry: ModelEntry): boolean {
  return entry.state === ModelState.ERROR && entry.lastError === PLATFORM_REJECT_REASON;
}

/** ModelLayout 使用的文件系统适配（模型目录布局识别） */
class FsLayoutAdapter implements LayoutFs {
  exists(path: string): boolean {
    try {
      return fs.accessSync(path);
    } catch (err) {
      return false;
    }
  }

  isDir(path: string): boolean {
    try {
      return fs.statSync(path).isDirectory();
    } catch (err) {
      return false;
    }
  }

  list(path: string): string[] {
    try {
      return fs.listFileSync(path);
    } catch (err) {
      return [];
    }
  }
}

const layoutFs: LayoutFs = new FsLayoutAdapter();

function fileExists(path: string): boolean {
  if (path.length === 0) {
    return false;
  }
  return layoutFs.exists(path);
}

function pathWithin(path: string, root: string): boolean {
  if (path.length === 0 || root.length === 0) {
    return false;
  }
  if (root.endsWith('/')) {
    return path.startsWith(root);
  }
  return path === root || path.startsWith(root + '/');
}

/**
 * api_config 的 tokenizerType 枚举没有权威定义（社区包 4、6 都见过），只作兜底。
 * 真正判算法以 tokenizer.json 结构为准，见 resolveTokenizerType。
 */
export function mapTokenizerType(code: number | string | undefined): string {
  if (code === undefined) {
    return 'BPE';
  }
  if (typeof code === 'string') {
    if (code.length > 0) {
      return code;
    }
    return 'BPE';
  }
  switch (code) {
    case 0:
      return 'BPE';
    case 1:
      return 'SPM';
    case 2:
      return 'Qwen';
    case 4:
      return 'BPE';
    default:
      return 'BPE';
  }
}

/** 探测 tokenizer.json 头部字节数（ByteLevel 声明在 pre_tokenizer/decoder 段，实测 < 100KB） */
const TOKENIZER_PROBE_BYTES: number = 512 * 1024;

/**
 * 按 tokenizer.json 的实际结构选择引擎算法：
 * 引擎的 BPETokenizer 只处理无字节映射的字面量 BPE（gemma4 系）；
 * 词表带 ByteLevel 预切分/解码（Qwen、MiniCPM、DeepSeek 等）必须交给 Qwen 算法，
 * 否则 ByteLevel 字节会被当普通字符分词，prompt 变成另一句话（表现为答非所问/乱码）。
 * PR319 起引擎提供独立的 MiniCPM 预切分算法：产物声明 MiniCPM 时原样使用，不再降级到 Qwen。
 */
function resolveTokenizerType(tokenizerPath: string, fallback: string): string {
  if (fallback === 'MiniCPM') {
    return fallback;
  }
  if (tokenizerPath.length === 0) {
    return fallback.length > 0 ? fallback : 'BPE';
  }
  try {
    const head: string = fs.readTextSync(tokenizerPath, { offset: 0, length: TOKENIZER_PROBE_BYTES });
    if (head.indexOf('"ByteLevel"') >= 0) {
      return 'Qwen';
    }
  } catch (err) {
    // 探测失败退回 api_config / 默认值
  }
  return fallback.length > 0 ? fallback : 'BPE';
}

export class ModelStore {
  private root: string = '';
  private indexFile: string = '';
  private models: ModelEntry[] = [];

  async init(context: common.Context): Promise<void> {
    this.root = joinPath(context.filesDir, DIR_MODELS);
    this.indexFile = joinPath(this.root, FILE_MODEL_INDEX);
    this.ensureDir(this.root);
    this.ensureDir(joinPath(this.root, 'downloads'));
    this.cleanupInterruptedInstalls();
    this.load();
    this.discoverLocalModels();
  }

  modelRoot(): string {
    return this.root;
  }

  downloadRoot(): string {
    return joinPath(this.root, 'downloads');
  }

  list(): ModelEntry[] {
    return this.models;
  }

  find(id: string): ModelEntry | undefined {
    for (const item of this.models) {
      if (item.id === id) {
        return item;
      }
    }
    return undefined;
  }

  findByName(name: string): ModelEntry | undefined {
    for (const item of this.models) {
      if (item.name === name || item.enName === name || item.id === name) {
        return item;
      }
    }
    return undefined;
  }

  /** 重新探测条目的标准包布局（供服务层解析 V4.7 vision / embedding 等附加资产） */
  probeLayout(entry: ModelEntry): PackageProbe {
    const root: string = entry.packageRoot !== undefined ? entry.packageRoot : entry.dir;
    return probePackage(layoutFs, root);
  }

  /**
   * 社区最新版本同步：仅当版本变化时写盘（保持版本徽标与更新判定一致）。
   * @returns 是否发生变化
   */
  setLatestVersion(id: string, latestVersion: string): boolean {
    const item = this.find(id);
    if (item === undefined) {
      return false;
    }
    const next: string = latestVersion.length > 0 ? latestVersion : '';
    if (item.latestVersion === next) {
      return false;
    }
    item.latestVersion = next;
    this.persist();
    return true;
  }

  /** 回写社区分类标签（老索引一次性回填；已有时不重复写盘） */
  setCategories(id: string, categories: string[]): boolean {
    const item = this.find(id);
    if (item === undefined || categories.length === 0) {
      return false;
    }
    const current: string[] = item.categories !== undefined ? item.categories : [];
    let same: boolean = current.length === categories.length;
    if (same) {
      for (let i: number = 0; i < current.length; i++) {
        if (current[i] !== categories[i]) {
          same = false;
          break;
        }
      }
    }
    if (same) {
      return false;
    }
    item.categories = categories;
    this.persist();
    return true;
  }

  /**
   * 安装/更新中断后的恢复：
   *   - 清理 .installing-* 暂存目录；
   *   - .backup-<safeName>：若正式目录缺失则恢复（崩溃发生在“备份后、替换前”），否则删除旧备份。
   * 在 load()/discoverLocalModels() 之前执行，避免残留目录被误识别或占用空间。
   */
  cleanupInterruptedInstalls(): void {
    let names: string[] = [];
    try {
      names = fs.listFileSync(this.root);
    } catch (err) {
      return;
    }
    for (const name of names) {
      const dir = joinPath(this.root, name);
      if (name.indexOf('.installing-') === 0) {
        LogService.info(TAG, `清理未完成的安装暂存目录：${name}`);
        this.deleteDir(dir);
        continue;
      }
      if (name.indexOf('.backup-') === 0) {
        const targetName = name.substring('.backup-'.length);
        const targetDir = joinPath(this.root, targetName);
        let targetExists = false;
        try {
          targetExists = fs.accessSync(targetDir);
        } catch (err) {
          targetExists = false;
        }
        if (!targetExists) {
          try {
            fs.renameSync(dir, targetDir);
            LogService.info(TAG, `已恢复更新中断前的模型目录：${targetName}`);
          } catch (err) {
            LogService.error(TAG, `恢复模型备份失败：${targetName}`);
          }
        } else {
          LogService.info(TAG, `清理旧模型备份：${name}`);
          this.deleteDir(dir);
        }
      }
    }
    // 下载任务只存在于当前进程内（应用重启后不恢复），启动时清理上次遗留的半成品 zip
    const downloads: string = joinPath(this.root, 'downloads');
    try {
      const files: string[] = fs.listFileSync(downloads);
      for (const file of files) {
        const full: string = joinPath(downloads, file);
        try {
          if (fs.statSync(full).isDirectory()) {
            this.deleteDir(full);
          } else {
            fs.unlinkSync(full);
            LogService.info(TAG, `清理未完成的下载文件：${file}`);
          }
        } catch (err) {
          // 单个文件清理失败不阻塞启动
        }
      }
    } catch (err) {
      // downloads 目录不可读时忽略
    }
  }

  /**
   * 对话自检结果写回索引（历史兼容保留，新应用不再自动调用；不按模型名特判）。
   */
  setSelfTestResult(id: string, state: string, reason: string, version: string): void {
    const item = this.find(id);
    if (item === undefined) {
      return;
    }
    item.selfTestState = state;
    item.selfTestReason = reason;
    item.selfTestAt = Date.now();
    item.selfTestVersion = version;
    this.persist();
  }

  upsert(entry: ModelEntry): void {
    // 平台过滤先于按 id 去重/写入，禁止异平台或平台证据不足的条目进入索引
    if (isPlatformRejected(entry) || !platformAllowed(entry)) {
      LogService.warn(TAG, `拒绝写入与当前设备平台不匹配（或证据不足）的模型：${entry.name}`);
      return;
    }
    const index = this.models.findIndex((item: ModelEntry) => item.id === entry.id);
    if (index >= 0) {
      this.models[index] = entry;
    } else {
      this.models.push(entry);
    }
    this.persist();
  }

  remove(id: string): boolean {
    const index = this.models.findIndex((item: ModelEntry) => item.id === id);
    if (index < 0) {
      return false;
    }
    const entry = this.models[index];
    this.models.splice(index, 1);
    this.deleteDir(entry.dir);
    this.persist();
    return true;
  }

  totalBytes(): number {
    let total = 0;
    for (const item of this.models) {
      total += item.size;
    }
    return total;
  }

  /** 由已解压目录生成模型条目：按 §5.4 规则识别引擎产物，并做平台过滤 */
  buildEntry(params: BuildEntryParams): ModelEntry {
    const entry: ModelEntry = this.buildEntryCore(params);
    this.applyPlatformGate(entry);
    return entry;
  }

  /** 平台门禁：异平台或平台证据冲突/不足的产物标记为错误，不会被注册或加载 */
  private applyPlatformGate(entry: ModelEntry): void {
    if (platformAllowed(entry)) {
      return;
    }
    entry.state = ModelState.ERROR;
    entry.lastError = PLATFORM_REJECT_REASON;
    LogService.warn(TAG, `拒绝模型「${entry.name}」：${PLATFORM_REJECT_REASON}`);
  }

  private buildEntryCore(params: BuildEntryParams): ModelEntry {
    const packageRoot: string = findLayoutRoot(layoutFs, params.dir);
    const scan = this.scanDir(packageRoot);
    const apiConfig = readJson<ApiConfig>(joinPath(packageRoot, 'api_config.json'));

    const entry: ModelEntry = {
      id: params.id,
      name: params.name,
      enName: params.enName,
      source: params.source,
      license: params.license,
      organization: params.organization,
      description: params.description,
      categories: params.categories !== undefined ? params.categories : [],
      dir: params.dir,
      packageRoot: packageRoot,
      size: scan.totalSize,
      version: params.version,
      installedAt: Date.now(),
      updateAt: Date.now(),
      latestVersion: '',
      prefillOmc: '',
      decodeOmc: '',
      prefillWeight: '',
      decodeWeight: '',
      metaJson: '',
      tokenizerPath: '',
      tokenizerType: mapTokenizerType(apiConfig !== null ? apiConfig.tokenizerType : undefined),
      visionOmc: '',
      visionWeight: '',
      hasVision: false,
      chatTemplate: apiConfig !== null && apiConfig.chatTemplate !== undefined ? apiConfig.chatTemplate : '',
      stopStrings: apiConfig !== null && apiConfig.stopSeq !== undefined ? apiConfig.stopSeq : [],
      temperature: apiConfig !== null && apiConfig.temperature !== undefined ? apiConfig.temperature : 0.8,
      topK: apiConfig !== null && apiConfig.topK !== undefined ? apiConfig.topK : 40,
      topP: apiConfig !== null && apiConfig.topP !== undefined ? apiConfig.topP : 0.9,
      maxTokens: apiConfig !== null && apiConfig.maxGenTokens !== undefined ? apiConfig.maxGenTokens : 512,
      repetitionPenalty: apiConfig !== null && apiConfig.repetitionPenalty !== undefined
        ? apiConfig.repetitionPenalty : 1.1,
      hasModelDefaults: apiConfig !== null,
      compat: 'unknown',
      selfTestState: SelfTestState.UNKNOWN,
      selfTestReason: '',
      selfTestAt: 0,
      selfTestVersion: '',
      state: ModelState.NOT_LOADED,
      lastError: ''
    };

    // 1.3 标准交付包（MiniCPM5 / V4.7）：
    //     按实际配置与文件识别（不依赖目录名），语言权重 language-weight 与
    //     视觉权重 vision-weight 分离；V4.7 另含独立 embedding、vision.omc 与 constants/。
    //     包内相对路径（embedding_weights / tokenizer_file）由引擎按 meta 所在目录解析，
    //     因此保留原始 meta 文件，不额外改写 engine_meta.json。
    const probe: PackageProbe = probePackage(layoutFs, packageRoot);
    if (probe.kind !== PACKAGE_KIND_LEGACY) {
      entry.prefillOmc = probe.prefillOmc;
      entry.decodeOmc = probe.decodeOmc;
      entry.prefillWeight = probe.languageWeightDir;
      entry.decodeWeight = probe.languageWeightDir;
      entry.metaJson = probe.metaJson;
      entry.tokenizerPath = probe.tokenizerPath;
      entry.tokenizerType = probe.tokenizerType;
      entry.visionOmc = probe.visionOmc;
      entry.visionWeight = probe.visionWeightDir;
      entry.hasVision = probe.hasVision;
      if (probe.chatTemplatePath.length > 0) {
        const template: string = readTextFile(probe.chatTemplatePath);
        if (template.length > 0) {
          entry.chatTemplate = template;
        }
      }
      if (probe.kind === PACKAGE_KIND_V47 && !probe.hasVision) {
        LogService.warn(TAG, `${params.name} 为 V4.7 布局但缺少 vision.omc 或 vision-weight，多模态不可用`);
      }
      const missing: string[] = [];
      if (entry.prefillOmc.length === 0) {
        missing.push('prefill .omc');
      }
      if (entry.decodeOmc.length === 0) {
        missing.push('decode .omc');
      }
      if (entry.metaJson.length === 0) {
        missing.push('meta json');
      }
      if (entry.prefillWeight.length === 0) {
        missing.push('language-weight');
      }
      if (missing.length > 0) {
        entry.state = ModelState.ERROR;
        entry.lastError = `产物不完整，缺少：${missing.join('、')}`;
        LogService.warn(TAG, `${params.name} 产物不完整：${missing.join('、')}`);
      }
      entry.compat = detectCompat(entry.prefillOmc);
      return entry;
    }

    // 1.4 dspark 投机解码布局（runner.json 声明全部图/权重/配置相对路径）：
    //     prefill.omc + model.omc + verify.omc + draft/ + context/ + markov_w1/w2 + meta.json
    const runner = readJson<DsparkRunner>(joinPath(packageRoot, 'runner.json'));
    if (runner !== null && runner.speculative === true && runner.verify_omc !== undefined &&
      runner.verify_omc.length > 0 && runner.prefill_omc !== undefined && runner.target_omc !== undefined) {
      entry.prefillOmc = absolutize(packageRoot, runner.prefill_omc);
      entry.decodeOmc = absolutize(packageRoot, runner.target_omc);
      entry.prefillWeight = absolutize(packageRoot, runner.prefill_weight);
      entry.decodeWeight = absolutize(packageRoot, runner.target_weight);
      entry.metaJson = absolutize(packageRoot, runner.meta_json);
      entry.tokenizerPath = absolutize(packageRoot, runner.tokenizer);
      // MiniCPM 系列投机解码开关（默认关闭；dspark 布局仍按 runner.json 识别目标图）
      const lowerName: string = params.name.toLowerCase();
      const isMiniCPM: boolean = lowerName.indexOf('minicpm') >= 0 ||
        params.enName.toLowerCase().indexOf('minicpm') >= 0;
      const enableSpec: boolean = !isMiniCPM || ENABLE_MINICPM_SPECULATIVE;
      if (enableSpec) {
        entry.specVerifyOmc = absolutize(packageRoot, runner.verify_omc);
        entry.specVerifyWeight = absolutize(packageRoot, runner.verify_weight);
        entry.specDraftOmc = absolutize(packageRoot, runner.draft_omc);
        entry.specDraftWeight = absolutize(packageRoot, runner.draft_weight);
        entry.specContextOmc = absolutize(packageRoot, runner.context_omc);
        entry.specContextWeight = absolutize(packageRoot, runner.context_weight);
        entry.specContextPrefillOmc = absolutize(packageRoot, runner.context_prefill_omc);
        entry.specMarkovW1 = absolutize(packageRoot, runner.markov_w1);
        entry.specMarkovW2 = absolutize(packageRoot, runner.markov_w2);
        entry.specConfigJson = absolutize(packageRoot, runner.dspark_config_json);
        const dsparkConfig = readJson<DsparkConfigFile>(joinPath(packageRoot, 'dspark.json'));
        const verifyLen: number = dsparkConfig !== null && dsparkConfig.config !== undefined &&
          dsparkConfig.config.verify_len !== undefined ? dsparkConfig.config.verify_len : 0;
        entry.specVerifyLen = verifyLen;
      }
      // 注意：runner.shared_weight 描述的是产物内部权重目录复用关系，
      // 不等同于引擎 C API 的 isEnableSharedWeight（设备侧共享权值绑定）。
      // 该标志继续沿用 gemma4 名称判定，避免误触发 runtime 的共享权值加载路径。
      entry.metaJson = normalizeSectionMetaPaths(packageRoot, entry.metaJson);
      entry.tokenizerType = resolveTokenizerType(entry.tokenizerPath, entry.tokenizerType);
      entry.compat = detectCompat(entry.prefillOmc);
      return entry;
    }

    // 1.5 引擎原生布局（cann-local-lm 官方部署形态）：
    //     prefill/prefill.omc + prefill/weight/、decode/decode.omc + decode/weight/、
    //     根目录 model.json（已是分段 meta）、tokenizer.json、testcase.json。
    const nativePrefill = joinPath(packageRoot, 'prefill/prefill.omc');
    const nativeDecode = joinPath(packageRoot, 'decode/decode.omc');
    const nativeMeta = joinPath(packageRoot, 'model.json');
    if (fs.accessSync(nativePrefill) && fs.accessSync(nativeDecode)) {
      entry.prefillOmc = nativePrefill;
      entry.decodeOmc = nativeDecode;
      entry.prefillWeight = fs.accessSync(joinPath(packageRoot, 'prefill/weight'))
        ? joinPath(packageRoot, 'prefill/weight') : '';
      entry.decodeWeight = fs.accessSync(joinPath(packageRoot, 'decode/weight'))
        ? joinPath(packageRoot, 'decode/weight') : '';
      if (fs.accessSync(nativeMeta)) {
        entry.metaJson = nativeMeta;
      }
      const nativeTokenizer = joinPath(packageRoot, 'tokenizer.json');
      if (fs.accessSync(nativeTokenizer)) {
        entry.tokenizerPath = nativeTokenizer;
      }
      const testcase = readJson<TestCaseConfig>(joinPath(packageRoot, 'testcase.json'));
      if (testcase !== null) {
        if (testcase.tokenizer_type !== undefined && testcase.tokenizer_type.length > 0) {
          entry.tokenizerType = testcase.tokenizer_type;
        }
        const first = testcase.sentences !== undefined && testcase.sentences.length > 0
          ? testcase.sentences[0] : undefined;
        if (first !== undefined) {
          entry.stopStrings = first.stopSeq !== undefined ? first.stopSeq : [];
          entry.temperature = first.temperature !== undefined ? first.temperature : entry.temperature;
          entry.topK = first.topK !== undefined ? first.topK : entry.topK;
          entry.topP = first.topP !== undefined ? first.topP : entry.topP;
          entry.maxTokens = first.maxGenTokens !== undefined ? first.maxGenTokens : entry.maxTokens;
          entry.repetitionPenalty = first.repetitionPenalty !== undefined
            ? first.repetitionPenalty : entry.repetitionPenalty;
        }
        entry.hasModelDefaults = true;
      }
      entry.tokenizerType = resolveTokenizerType(entry.tokenizerPath, entry.tokenizerType);
      this.applyVisionAssets(entry, packageRoot);
      entry.compat = detectCompat(entry.prefillOmc);
      return entry;
    }

    // 1.6 引擎原生「平铺」布局（含 20261219 纯 MTP3 无 decode.omc 形态）：
    //     prefill.omc + (decode.omc 或 verify_s4.omc) + weight/{weight_0.weight, SubGraph_*.weight} + model.json + tokenizer.json
    const flatPrefill = joinPath(packageRoot, 'prefill.omc');
    const flatDecode = joinPath(packageRoot, 'decode.omc');
    const flatVerifyS4 = joinPath(packageRoot, 'verify_s4.omc');
    const flatMeta = joinPath(packageRoot, 'model.json');
    const hasFlatDecode = fs.accessSync(flatDecode);
    const hasFlatVerifyS4 = fs.accessSync(flatVerifyS4);
    if (fs.accessSync(flatPrefill) && (hasFlatDecode || hasFlatVerifyS4) && fs.accessSync(flatMeta)) {
      entry.prefillOmc = flatPrefill;
      entry.decodeOmc = hasFlatDecode ? flatDecode : flatVerifyS4;
      // 可选：prefill_weight/ 与 decode_weight/ 分离部署（共享权值包按图拆目录）
      const pfw = joinPath(packageRoot, 'prefill_weight');
      const dsw = joinPath(packageRoot, 'decode_weight');
      const flatWeight = joinPath(packageRoot, 'weight');
      const fallbackWeight = fs.accessSync(flatWeight) ? flatWeight
        : (scan.weightDirs.length > 0 ? scan.weightDirs[0] : packageRoot);
      entry.prefillWeight = fs.accessSync(pfw) ? pfw : fallbackWeight;
      entry.decodeWeight = fs.accessSync(dsw) ? dsw : fallbackWeight;
      entry.metaJson = flatMeta;
      const flatTokenizer = joinPath(packageRoot, 'tokenizer.json');
      if (fs.accessSync(flatTokenizer)) {
        entry.tokenizerPath = flatTokenizer;
      }
      // meta 内的相对路径（embedding/tokenizer）改写为绝对路径（保留 tokenizer_config 全部字段含 special_tokens），
      // 否则引擎按进程工作目录解析会找不到文件；写盘失败时保持原 metaJson。
      const flatMetaRaw = readJson<Record<string, Object>>(flatMeta);
      if (flatMetaRaw !== null) {
        const rewritten: Record<string, Object> | null = rewriteSectionMetaRecord(
          flatMetaRaw,
          packageRoot,
          entry.tokenizerPath
        );
        if (rewritten !== null) {
          // Keep the flat MTP package intact. Only the derived paths belong to the app.
          const normalizedPath = hasFlatVerifyS4 && !hasFlatDecode
            ? joinPath(this.root, '.engine_meta_' + encodeURIComponent(entry.id) + '.json')
            : joinPath(packageRoot, 'engine_meta.json');
          if (writeJson(normalizedPath, rewritten)) {
            entry.metaJson = normalizedPath;
          }
        }
      }
      this.logFlatNativeCompanionAssets(packageRoot, params.name);
      // 仅在存在 api_config.json 或 testcase.json 显式默认参数时才置 hasModelDefaults=true，
      // 避免 Qwen4 等无默认配置的扁平目录屏蔽设置页参数（HAP-18）。
      if (!entry.hasModelDefaults) {
        const flatTestcase = readJson<TestCaseConfig>(joinPath(packageRoot, 'testcase.json'));
        if (flatTestcase !== null) {
          if (flatTestcase.tokenizer_type !== undefined && flatTestcase.tokenizer_type.length > 0) {
            entry.tokenizerType = flatTestcase.tokenizer_type;
          }
          const first = flatTestcase.sentences !== undefined && flatTestcase.sentences.length > 0
            ? flatTestcase.sentences[0] : undefined;
          if (first !== undefined) {
            entry.stopStrings = first.stopSeq !== undefined ? first.stopSeq : [];
            entry.temperature = first.temperature !== undefined ? first.temperature : entry.temperature;
            entry.topK = first.topK !== undefined ? first.topK : entry.topK;
            entry.topP = first.topP !== undefined ? first.topP : entry.topP;
            entry.maxTokens = first.maxGenTokens !== undefined ? first.maxGenTokens : entry.maxTokens;
            entry.repetitionPenalty = first.repetitionPenalty !== undefined
              ? first.repetitionPenalty : entry.repetitionPenalty;
            entry.hasModelDefaults = true;
          }
        }
      }
      entry.tokenizerType = resolveTokenizerType(entry.tokenizerPath, entry.tokenizerType);
      this.applyVisionAssets(entry, packageRoot);
      entry.compat = detectCompat(entry.prefillOmc);
      return entry;
    }

    // 2. prefill / decode 图（优先显式 prefill.omc/decode.omc，避免按目录遍历顺序误配）
    const pair: string[] = pickOmcPair(scan.omcs);
    let prefill: string = pair[0];
    let decode: string = pair[1];
    // api_config.prefillModelPath / modelPath 优先级最高（产物自描述）
    if (apiConfig !== null && apiConfig.prefillModelPath !== undefined && apiConfig.prefillModelPath.length > 0) {
      const declaredPrefill = joinPath(packageRoot, baseName(apiConfig.prefillModelPath));
      if (fs.accessSync(declaredPrefill)) {
        prefill = declaredPrefill;
      }
    }
    if (apiConfig !== null && apiConfig.modelPath !== undefined && apiConfig.modelPath.length > 0) {
      const declared = joinPath(packageRoot, baseName(apiConfig.modelPath));
      if (fs.accessSync(declared)) {
        // 有 prefillModelPath 时：modelPath 就是 decode 图（如 MiniCPM 包）
        const hasPrefillDecl = apiConfig.prefillModelPath !== undefined && apiConfig.prefillModelPath.length > 0;
        if (hasPrefillDecl || baseName(declared).toLowerCase().indexOf('_spec') >= 0) {
          decode = declared;
        } else {
          prefill = declared;
        }
      }
    }
    if (prefill.length === 0 && decode.length === 0 && scan.omcs.length > 0) {
      prefill = scan.omcs[0];
    }
    if (prefill.length === 0) {
      prefill = decode;
    }
    if (decode.length === 0) {
      decode = prefill;
    }
    entry.prefillOmc = prefill;
    entry.decodeOmc = decode;

    // 3. meta json：与 prefill 同名 → api_config.modelPath 同名 → 含 prefill_len 的唯一 json
    entry.metaJson = this.pickMeta(prefill, packageRoot, scan, apiConfig);
    if (apiConfig !== null && apiConfig.modelConfigPath !== undefined && apiConfig.modelConfigPath.length > 0) {
      const declaredMeta = joinPath(packageRoot, baseName(apiConfig.modelConfigPath));
      if (fs.accessSync(declaredMeta)) {
        entry.metaJson = declaredMeta;
      }
    }
    if (apiConfig !== null && entry.metaJson.length > 0) {
      entry.metaJson = normalizeEngineMeta(packageRoot, entry.metaJson, joinPath(packageRoot, 'api_config.json'));
    }
    // 分段 meta 但路径是相对路径（MiniCPM 等包）：改写为绝对路径，否则引擎按进程 cwd 解析失败
    entry.metaJson = normalizeSectionMetaPaths(packageRoot, entry.metaJson);

    // 4. 外置权重目录（api_config.weightDir 优先）
    entry.prefillWeight = scan.weightDirs.length > 0 ? scan.weightDirs[0] : '';
    entry.decodeWeight = entry.prefillWeight;
    if (apiConfig !== null && apiConfig.weightDir !== undefined && apiConfig.weightDir.length > 0) {
      const declaredWeight = joinPath(packageRoot, baseName(apiConfig.weightDir));
      if (fs.accessSync(declaredWeight)) {
        entry.prefillWeight = declaredWeight;
        entry.decodeWeight = declaredWeight;
      }
    }

    // 5. tokenizer
    if (apiConfig !== null && apiConfig.tokenizerPath !== undefined && apiConfig.tokenizerPath.length > 0) {
      const declared = joinPath(packageRoot, baseName(apiConfig.tokenizerPath));
      if (fs.accessSync(declared)) {
        entry.tokenizerPath = declared;
      }
    }
    if (entry.tokenizerPath.length === 0) {
      const guess = joinPath(packageRoot, 'tokenizer.json');
      if (fs.accessSync(guess)) {
        entry.tokenizerPath = guess;
      }
    }

    // 6. 完整性兜底
    const missing: string[] = [];
    if (entry.prefillOmc.length === 0) {
      missing.push('prefill .omc');
    }
    if (entry.decodeOmc.length === 0) {
      missing.push('decode .omc');
    }
    if (entry.metaJson.length === 0) {
      missing.push('meta json');
    }
    entry.tokenizerType = resolveTokenizerType(entry.tokenizerPath, entry.tokenizerType);
    this.applyVisionAssets(entry, packageRoot);
    entry.compat = detectCompat(entry.prefillOmc);
    if (missing.length > 0) {
      entry.state = ModelState.ERROR;
      entry.lastError = `产物不完整，缺少：${missing.join('、')}`;
      LogService.warn(TAG, `${params.name} 产物不完整：${missing.join('、')}`);
    }
    return entry;
  }

  private pickMeta(prefillOmc: string, dir: string, scan: ScanResult, apiConfig: ApiConfig | null): string {
    if (prefillOmc.length > 0) {
      const sameName = joinPath(dir, stripExt(baseName(prefillOmc), '.omc') + '.json');
      if (fs.accessSync(sameName)) {
        return sameName;
      }
    }
    if (apiConfig !== null && apiConfig.modelPath !== undefined) {
      const candidate = joinPath(dir, stripExt(baseName(apiConfig.modelPath), '.omc') + '.json');
      if (fs.accessSync(candidate)) {
        return candidate;
      }
    }
    for (const json of scan.jsons) {
      if (baseName(json).toLowerCase() === 'api_config.json') {
        continue;
      }
      try {
        const text = fs.readTextSync(json);
        if (text.indexOf('prefill_len') >= 0) {
          return json;
        }
      } catch (err) {
        continue;
      }
    }
    return '';
  }

  // ── 内部实现 ─────────────────────────────────────────────────────────────

  private load(): void {
    if (!fs.accessSync(this.indexFile)) {
      this.models = [];
      return;
    }
    try {
      const raw = fs.readTextSync(this.indexFile);
      const parsed = JSON.parse(raw) as ModelEntry[];
      const list: ModelEntry[] = [];
      let migrated = false;
      for (const item of parsed) {
        if (!fs.accessSync(item.dir)) {
          continue;
        }
        item.state = ModelState.NOT_LOADED;
        item.lastError = '';
        // 分类标签字段：老索引没有 → 补空数组（社区列表加载后一次性回填并持久化）
        if (item.categories === undefined) {
          item.categories = [];
          migrated = true;
        }
        // 能力自检字段：老索引没有 → 补默认值；进程重启时检查态落回未检（不持久化中间态）
        if (item.selfTestState === undefined || item.selfTestState.length === 0 ||
          item.selfTestState === SelfTestState.CHECKING) {
          item.selfTestState = SelfTestState.UNKNOWN;
          item.selfTestReason = item.selfTestReason !== undefined ? item.selfTestReason : '';
          item.selfTestAt = item.selfTestAt !== undefined ? item.selfTestAt : 0;
          item.selfTestVersion = item.selfTestVersion !== undefined ? item.selfTestVersion : '';
          migrated = true;
        }
        if (item.compat === undefined || item.compat.length === 0) {
          item.compat = detectCompat(item.prefillOmc);
          migrated = true;
        }
        // 修复引擎原生布局（prefill/prefill.omc + decode/decode.omc）的产物路径：
        // 早期版本把 decode 误存成 prefill，会导致 decode 用错图。
        const nativePrefill = joinPath(item.dir, 'prefill/prefill.omc');
        const nativeDecode = joinPath(item.dir, 'decode/decode.omc');
        if (fs.accessSync(nativePrefill) && fs.accessSync(nativeDecode) &&
          (item.prefillOmc !== nativePrefill || item.decodeOmc !== nativeDecode)) {
          item.prefillOmc = nativePrefill;
          item.decodeOmc = nativeDecode;
          const nativePrefillWeight = joinPath(item.dir, 'prefill/weight');
          if (fs.accessSync(nativePrefillWeight)) {
            item.prefillWeight = nativePrefillWeight;
          }
          const nativeDecodeWeight = joinPath(item.dir, 'decode/weight');
          if (fs.accessSync(nativeDecodeWeight)) {
            item.decodeWeight = nativeDecodeWeight;
          }
          const nativeMeta = joinPath(item.dir, 'model.json');
          if (fs.accessSync(nativeMeta)) {
            item.metaJson = nativeMeta;
          }
          item.compat = detectCompat(item.prefillOmc);
          migrated = true;
        }
        // 迁移：识别真实产物根（兼容 zip 多套一层目录的旧安装，以及旧安装逻辑
        // 写错的 tokenizer / prefill / decode / meta 路径）。只对可疑条目重建，避免每次启动全量扫描。
        const layoutRoot: string = findLayoutRoot(layoutFs, item.dir);
        let entry: ModelEntry = item;
        let rebuilt: boolean = false;
        if (this.entryNeedsRefresh(item, layoutRoot)) {
          entry = this.buildEntry({
            id: item.id,
            name: item.name,
            enName: item.enName,
            source: item.source,
            license: item.license,
            organization: item.organization,
            description: item.description,
            dir: item.dir,
            version: item.version,
            categories: item.categories
          });
          entry.installedAt = item.installedAt;
          entry.latestVersion = item.latestVersion;
          rebuilt = true;
          migrated = true;
        } else {
          if (item.packageRoot === undefined || item.packageRoot !== layoutRoot) {
            item.packageRoot = layoutRoot;
            migrated = true;
          }
          // 迁移：老索引按 api_config 枚举存下的 tokenizerType 可能与词表实际结构不符
          // （如 ByteLevel 词表被记成 BPE），按 tokenizer.json 重新判定
          const detectedType: string = resolveTokenizerType(item.tokenizerPath, item.tokenizerType);
          if (detectedType !== item.tokenizerType) {
            item.tokenizerType = detectedType;
            migrated = true;
          }
        }
        // 缓存恢复平台过滤：先过滤再去重/注册，异平台或平台证据不足的缓存条目直接剔除
        // rebuilt 条目已由 buildEntry 的平台门禁判定，不再重复检查
        const rejected: boolean = rebuilt ? isPlatformRejected(entry) : !platformAllowed(entry);
        if (rejected) {
          LogService.warn(TAG, `已剔除与当前设备平台不匹配（或证据不足）的缓存模型：${item.name}`);
          migrated = true;
          continue;
        }
        list.push(entry);
      }
      // 平台过滤后再按 id 去重（保留首次出现的条目），避免旧索引重复项影响选模
      const seenIds: Set<string> = new Set<string>();
      const deduped: ModelEntry[] = [];
      for (const entry of list) {
        if (seenIds.has(entry.id)) {
          LogService.warn(TAG, `已忽略重复的缓存模型条目：${entry.id}`);
          migrated = true;
          continue;
        }
        seenIds.add(entry.id);
        deduped.push(entry);
      }
      this.models = deduped;
      if (migrated) {
        this.persist();
        LogService.info(TAG, '模型索引已迁移（平台过滤 / 兼容性判定 / 原生布局路径修复）');
      }
    } catch (err) {
      LogService.error(TAG, `模型索引解析失败：${JSON.stringify(err)}`);
      this.models = [];
    }
  }

  /**
   * 索引条目是否需要用当前版本重新识别：
   *   - 实际包根与索引记录不一致（旧版本把 zip 顶层版本目录当成模型根）；
   *   - 关键产物不存在或不在包根内（旧安装把 prefill/decode/meta/tokenizer 写错）；
   *   - 包内有 tokenizer.json 但索引没记住，或记录的 tokenizer 路径失效；
   *   - prefill 与 decode 同指一张图，但包内明明有独立的 prefill.omc/decode.omc；
   *   - meta 不是引擎可用的分段结构（历史扁平 HF meta）；
   *   - 旧索引缺少 chatTemplate 字段。
   * 正常条目只做文件存在性判断，不会触发重建。
   */
  private entryNeedsRefresh(item: ModelEntry, layoutRoot: string): boolean {
    const knownRoot: string = item.packageRoot !== undefined ? item.packageRoot : item.dir;
    if (knownRoot !== layoutRoot) {
      return true;
    }
    // 标准交付包（MiniCPM5 / V4.7）：缓存字段必须与当前布局探测一致，
    // 避免旧索引把视觉权重当语言权重或沿用错误分词类型。
    const probe: PackageProbe = probePackage(layoutFs, layoutRoot);
    if (probe.kind !== PACKAGE_KIND_LEGACY) {
      return !this.probeEntryMatches(item, probe);
    }
    if (item.chatTemplate === undefined) {
      return true;
    }
    if (item.prefillOmc === undefined || item.decodeOmc === undefined || item.metaJson === undefined ||
      item.tokenizerPath === undefined) {
      return true;
    }
    if (!fileExists(item.prefillOmc) || !fileExists(item.decodeOmc) || !fileExists(item.metaJson)) {
      return true;
    }
    if (!pathWithin(item.prefillOmc, layoutRoot) || !pathWithin(item.decodeOmc, layoutRoot) ||
      !pathWithin(item.metaJson, layoutRoot)) {
      return true;
    }
    const rootTokenizer: string = joinPath(layoutRoot, 'tokenizer.json');
    if (fileExists(rootTokenizer) &&
      (item.tokenizerPath.length === 0 || !fileExists(item.tokenizerPath))) {
      return true;
    }
    if (item.tokenizerPath.length > 0 && !fileExists(item.tokenizerPath)) {
      return true;
    }
    // 有 api_config 的包，meta 必须是引擎可用的分段结构；旧索引可能仍指向扁平 HF meta
    const apiCfgPath: string = joinPath(layoutRoot, 'api_config.json');
    if (fileExists(apiCfgPath) && !isSectionedMetaFile(item.metaJson)) {
      return true;
    }
    // 旧安装逻辑在缺少 api_config 时按目录遍历顺序把 decode.omc 误配成 prefill
    if (item.prefillOmc === item.decodeOmc && fileExists(joinPath(layoutRoot, 'prefill.omc')) &&
      (fileExists(joinPath(layoutRoot, 'decode.omc')) || fileExists(joinPath(layoutRoot, 'verify_s4.omc')))) {
      return true;
    }
    // 旧索引在扁平原生布局（如 Qwen4 weight/）下可能误把 prefillWeight 指到包根
    const flatWeightDir: string = joinPath(layoutRoot, 'weight');
    if (fileExists(flatWeightDir) && !fileExists(joinPath(layoutRoot, 'prefill_weight')) &&
      item.prefillWeight !== flatWeightDir) {
      return true;
    }
    // 扁平原生包若曾漏写 tokenizer_file，且包内有 tokenizer.json，则需刷新 engine_meta.json
    if (fileExists(rootTokenizer)) {
      const metaObj = readJson<EngineMeta>(item.metaJson);
      if (metaObj !== null && metaObj.tokenizer_config !== undefined) {
        const metaTok: string | undefined = metaObj.tokenizer_config.tokenizer_file;
        if (metaTok === undefined || metaTok.length === 0) {
          return true;
        }
      }
    }
    const visionProbe: VisionAssets = probeVisionAssets(layoutFs, layoutRoot);
    const itemHasVision: boolean = item.hasVision === true;
    const itemVisionOmc: string = item.visionOmc !== undefined ? item.visionOmc : '';
    const itemVisionWeight: string = item.visionWeight !== undefined ? item.visionWeight : '';
    if (itemHasVision !== visionProbe.hasVision ||
      itemVisionOmc !== visionProbe.visionOmc ||
      itemVisionWeight !== visionProbe.visionWeightDir) {
      return true;
    }
    return false;
  }

  private applyVisionAssets(entry: ModelEntry, packageRoot: string): void {
    const vision: VisionAssets = probeVisionAssets(layoutFs, packageRoot);
    entry.visionOmc = vision.visionOmc;
    entry.visionWeight = vision.visionWeightDir;
    entry.hasVision = vision.hasVision;
  }

  private logFlatNativeCompanionAssets(packageRoot: string, modelName: string): void {
    const vision: VisionAssets = probeVisionAssets(layoutFs, packageRoot);
    if (vision.hasVision) {
      LogService.info(TAG, `${modelName} 检测到视觉塔资产（omc=${vision.visionOmc}, weight=${vision.visionWeightDir}）`);
    }
    const hasVerifyS4 = fileExists(joinPath(packageRoot, 'verify_s4.omc'));
    const hasMtpDraft = fileExists(joinPath(packageRoot, 'mtp_draft.omc'));
    const hasDraftPrefill = fileExists(joinPath(packageRoot, 'draft_prefill.omc'));
    const hasRotary = fileExists(joinPath(packageRoot, 'rotary.bin'));
    const hasPleMeta = fileExists(joinPath(packageRoot, 'ple_meta.json')) ||
      fileExists(joinPath(packageRoot, 'ple/ple_meta.json'));
    if (hasVerifyS4 && hasMtpDraft && hasDraftPrefill) {
      if (hasRotary) {
        LogService.info(TAG, `${modelName} 检测到完整 MTP3 投机资产（verify_s4 + mtp_draft + draft_prefill + rotary.bin）`);
      } else {
        LogService.warn(TAG, `${modelName} 检测到 MTP3 图但缺少 rotary.bin，引擎将回退自回归模式`);
      }
    }
    if (fileExists(joinPath(packageRoot, 'embeddings.lut12.bin')) && !hasPleMeta) {
      LogService.warn(TAG, `${modelName} 检测到 embeddings.lut12.bin 但缺少 ple_meta.json`);
    }
  }

  /** 标准交付包缓存字段与当前布局探测结果是否一致 */
  private probeEntryMatches(item: ModelEntry, probe: PackageProbe): boolean {
    if (item.prefillOmc !== probe.prefillOmc || item.decodeOmc !== probe.decodeOmc ||
      item.metaJson !== probe.metaJson) {
      return false;
    }
    if (item.prefillWeight !== probe.languageWeightDir || item.decodeWeight !== probe.languageWeightDir) {
      return false;
    }
    if (item.tokenizerPath !== probe.tokenizerPath || item.tokenizerType !== probe.tokenizerType) {
      return false;
    }
    if (probe.chatTemplatePath.length > 0 &&
      (item.chatTemplate === undefined || item.chatTemplate.length === 0)) {
      return false;
    }
    const itemHasVision: boolean = item.hasVision === true;
    const itemVisionOmc: string = item.visionOmc !== undefined ? item.visionOmc : '';
    const itemVisionWeight: string = item.visionWeight !== undefined ? item.visionWeight : '';
    if (itemHasVision !== probe.hasVision ||
      itemVisionOmc !== probe.visionOmc ||
      itemVisionWeight !== probe.visionWeightDir) {
      return false;
    }
    return true;
  }

  private persist(): void {
    try {
      const plain: ModelEntry[] = [];
      for (const item of this.models) {
        const copy: ModelEntry = JSON.parse(JSON.stringify(item)) as ModelEntry;
        copy.state = ModelState.NOT_LOADED;
        copy.lastError = '';
        plain.push(copy);
      }
      const temp = this.indexFile + '.tmp';
      const file = fs.openSync(temp, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
      try {
        fs.writeSync(file.fd, JSON.stringify(plain));
      } finally {
        fs.closeSync(file.fd);
      }
      // 原子替换优先：rename 直接覆盖旧索引，避免旧实现 unlink 与 rename 之间的崩溃窗口丢索引；
      // 若目标平台不允许覆盖已存在文件，再回退到旧流程。
      try {
        fs.renameSync(temp, this.indexFile);
      } catch (renameErr) {
        if (fs.accessSync(this.indexFile)) {
          fs.unlinkSync(this.indexFile);
        }
        fs.renameSync(temp, this.indexFile);
      }
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.error(TAG, `模型索引写入失败：${error.message}`);
    }
  }

  /** 自动发现：models/ 下未登记的目录，若含 .omc 即按本地导入登记 */
  private discoverLocalModels(): void {
    let names: string[] = [];
    try {
      names = fs.listFileSync(this.root);
    } catch (err) {
      return;
    }
    let changed = false;
    for (const name of names) {
      if (name === 'downloads' || name === 'index.json' || name.indexOf('.') === 0) {
        continue;
      }
      const dir = joinPath(this.root, name);
      let isDir = false;
      try {
        isDir = fs.statSync(dir).isDirectory();
      } catch (err) {
        continue;
      }
      if (!isDir) {
        continue;
      }
      let registered = false;
      for (const item of this.models) {
        if (item.dir === dir) {
          registered = true;
          break;
        }
      }
      if (registered) {
        continue;
      }
      const entry = this.buildEntry({
        id: 'local-' + name,
        name: name,
        enName: name,
        source: ModelSource.LOCAL,
        license: '',
        organization: '本地导入',
        description: '自动发现于模型目录',
        dir: dir,
        version: 'local'
      });
      // 先过滤平台再注册/去重：同名双平台包共存时，异平台目录不得占用登记位
      // buildEntry 已完成平台门禁判定，这里按拒绝标记跳过，不重复扫描 OMC
      if (isPlatformRejected(entry)) {
        LogService.info(TAG, `跳过与当前设备平台不匹配（或证据不足）的本地目录：${name}`);
        continue;
      }
      if (entry.prefillOmc.length > 0 && entry.decodeOmc.length > 0 && entry.metaJson.length > 0 &&
        entry.state !== ModelState.ERROR) {
        this.models.push(entry);
        changed = true;
        LogService.info(TAG, `发现本地模型：${name}`);
      }
    }
    if (changed) {
      this.persist();
    }
  }

  private scanDir(dir: string): ScanResult {
    const result: ScanResult = {
      omcs: [],
      jsons: [],
      weightDirs: [],
      totalSize: 0,
      hasTokenizer: false
    };
    this.walk(dir, result, 0);
    // 若同时存在根目录 weight/ 与 vision/weight/ 等子目录权重，保证主 LLM 根目录 weight/ 排在首位
    const rootWeightDir: string = joinPath(dir, 'weight');
    if (result.weightDirs.indexOf(rootWeightDir) < 0 && layoutFs.isDir(rootWeightDir)) {
      result.weightDirs.push(rootWeightDir);
    }
    const preferred: string[] = [joinPath(dir, 'language-weight'), rootWeightDir];
    const ordered: string[] = [];
    for (const candidate of preferred) {
      if (result.weightDirs.indexOf(candidate) >= 0 && ordered.indexOf(candidate) < 0) {
        ordered.push(candidate);
      }
    }
    for (const candidate of result.weightDirs) {
      if (ordered.indexOf(candidate) < 0) {
        ordered.push(candidate);
      }
    }
    result.weightDirs = ordered;
    return result;
  }

  private walk(dir: string, result: ScanResult, depth: number): void {
    if (depth > 3) {
      return;
    }
    let names: string[] = [];
    try {
      names = fs.listFileSync(dir);
    } catch (err) {
      return;
    }
    for (const name of names) {
      const full = joinPath(dir, name);
      let isDir = false;
      let size = 0;
      try {
        const st = fs.statSync(full);
        isDir = st.isDirectory();
        size = st.size;
      } catch (err) {
        continue;
      }
      if (isDir) {
        this.walk(full, result, depth + 1);
        continue;
      }
      result.totalSize += size;
      const lower = name.toLowerCase();
      if (lower.endsWith('.omc')) {
        result.omcs.push(full);
      } else if (lower.endsWith('.json')) {
        result.jsons.push(full);
      } else if (lower === 'tokenizer.json') {
        result.hasTokenizer = true;
      } else if ((lower.indexOf('subgraph_') === 0 || lower === 'weight_0.weight') && lower.endsWith('.weight')) {
        const parent = dir;
        if (result.weightDirs.indexOf(parent) < 0) {
          result.weightDirs.push(parent);
        }
      }
    }
  }

  private ensureDir(path: string): void {
    if (!fs.accessSync(path)) {
      fs.mkdirSync(path, true);
    }
  }

  private deleteDir(path: string): void {
    try {
      if (!fs.accessSync(path)) {
        return;
      }
      if (!fs.statSync(path).isDirectory()) {
        fs.unlinkSync(path);
        return;
      }
      const names: string[] = fs.listFileSync(path);
      for (const name of names) {
        this.deleteDir(joinPath(path, name));
      }
      fs.rmdirSync(path);
    } catch (err) {
      LogService.error(TAG, `删除模型目录失败：${JSON.stringify(err)}`);
    }
  }
}

/** buildEntry 入参 */
export interface BuildEntryParams {
  id: string;
  name: string;
  enName: string;
  source: ModelSource;
  license: string;
  organization: string;
  description: string;
  dir: string;
  version: string;
  /** 社区分类标签；不传（本地导入/旧索引迁移）时落空数组 */
  categories?: string[];
}

export const modelStore: ModelStore = new ModelStore();

// ─────────────────────────────────────────────────────────────────────────────
// meta 归一化（集成适配层，不修改引擎）
//
// 社区 zip 自带的 meta 是扁平 HF 风格（hidden_size / prefill_len / embedding_weights…），
// 而引擎要求 model_config / embedding_config / tokenizer_config 分段结构。
// 这里在安装后生成 engine_meta.json，字段来源：
//   - 模型结构：扁平 meta
//   - 采样与初始长度：api_config.json
//   - 部署常量：与 converter 的 gen_model_json.py 保持一致的固定值
// ─────────────────────────────────────────────────────────────────────────────

interface TestCaseSentence {
  prompt?: string;
  topK?: number;
  topP?: number;
  temperature?: number;
  maxGenTokens?: number;
  repetitionPenalty?: number;
  stopSeq?: string[];
}

interface TestCaseConfig {
  tokenizer_type?: string;
  tokenizer_path?: string;
  sentences?: TestCaseSentence[];
}

interface FlatMeta {
  hidden_size?: number;
  max_io_tokens?: number;
  model_type?: string;
  num_hidden_layers?: number;
  pad_token_id?: number;
  vocab_size?: number;
  prefill_len?: number;
  kv_cache_max_len?: number;
  num_attention_kv_heads?: number;
  num_attention_head_dims?: number;
  bos_token_id?: number;
  eos_token_id?: number;
  embedding_weights?: string;
  embedding_dequant_scale?: string;
  embedding_input_type?: string;
}

interface ModelConfigSection {
  hidden_size: number;
  max_io_tokens: number;
  model_type: string;
  num_hidden_layers: number;
  pad_token_id: number;
  kv_cache_max_len: number;
  vocab_size: number;
  vocab_align_size: number;
  prefill_len: number[];
  decode_len: number[];
  kv_cache_format: string;
  num_attention_kv_heads: number;
  num_attention_head_dims: number;
  batch_num: number;
  kv_cache_type: string;
  sliding_window: number;
  sliding_window_head_dim: number;
  init_token_len: number;
}

interface EmbeddingConfigSection {
  embedding_weights?: string;
  embedding_dequant_scale?: string;
  embedding_quant_mode?: string;
  embedding_load_mode?: string;
  embedding_type?: string;
  embedding_scale_type?: string;
  token_identity_type?: string;
  token_identity_scale_type?: string;
}

interface TokenizerConfigSection {
  tokenizer_file?: string;
  bos_token_id: number;
  eos_token_id: number;
  bos_token?: string;
  eos_token?: string;
  add_bos?: boolean;
  add_eos?: boolean;
}

interface EngineMeta {
  model_config: ModelConfigSection;
  embedding_config: EmbeddingConfigSection;
  tokenizer_config: TokenizerConfigSection;
}

/** 是否引擎可用的分段 meta（model_config / embedding_config / tokenizer_config 三段齐全） */
function isSectionedMetaFile(path: string): boolean {
  const meta = readJson<EngineMeta>(path);
  if (meta === null) {
    return false;
  }
  return meta.model_config !== undefined && meta.model_config !== null &&
    meta.embedding_config !== undefined && meta.embedding_config !== null &&
    meta.tokenizer_config !== undefined && meta.tokenizer_config !== null;
}

/** 相对路径 → 绝对路径（空串保持空） */
function absolutize(dir: string, path: string | undefined): string {
  if (path === undefined || path.length === 0 || path.startsWith('/')) {
    return path !== undefined ? path : '';
  }
  return joinPath(dir, path);
}

/** 浅拷贝 JSON 对象记录，保留全部未知键（含 special_tokens 等） */
function cloneJsonRecord(src: Record<string, Object>): Record<string, Object> {
  const copy: Record<string, Object> = {};
  const keys: string[] = Object.keys(src);
  for (const key of keys) {
    const val: Object | undefined = src[key];
    if (val !== undefined) {
      copy[key] = val;
    }
  }
  return copy;
}

/** 改写分段 meta 中的相对路径为绝对路径，同时完整保留 model_config/embedding_config/tokenizer_config 所有字段 */
export function rewriteSectionMetaRecord(
  rawMeta: Record<string, Object>,
  dir: string,
  fallbackTokenizerPath: string
): Record<string, Object> | null {
  const modelCfg: Object | undefined = rawMeta['model_config'];
  const embCfg: Object | undefined = rawMeta['embedding_config'];
  const tokCfg: Object | undefined = rawMeta['tokenizer_config'];
  if (modelCfg === undefined || modelCfg === null || typeof modelCfg !== 'object' ||
    embCfg === undefined || embCfg === null || typeof embCfg !== 'object' ||
    tokCfg === undefined || tokCfg === null || typeof tokCfg !== 'object') {
    return null;
  }
  const out: Record<string, Object> = cloneJsonRecord(rawMeta);
  const nextEmb: Record<string, Object> = cloneJsonRecord(embCfg as Record<string, Object>);
  const nextTok: Record<string, Object> = cloneJsonRecord(tokCfg as Record<string, Object>);

  const rawWeightsVal: Object | undefined = nextEmb['embedding_weights'];
  if (typeof rawWeightsVal === 'string') {
    nextEmb['embedding_weights'] = absolutize(dir, rawWeightsVal as string);
  }
  const rawScaleVal: Object | undefined = nextEmb['embedding_dequant_scale'];
  if (typeof rawScaleVal === 'string' && (rawScaleVal as string).length > 0) {
    nextEmb['embedding_dequant_scale'] = absolutize(dir, rawScaleVal as string);
  }

  const rawTokVal: Object | undefined = nextTok['tokenizer_file'];
  const rawTokFile: string = typeof rawTokVal === 'string' ? rawTokVal as string : '';
  const resolvedTokFile: string = rawTokFile.length > 0
    ? absolutize(dir, rawTokFile)
    : fallbackTokenizerPath;
  if (resolvedTokFile.length > 0) {
    nextTok['tokenizer_file'] = resolvedTokFile;
  }

  out['embedding_config'] = nextEmb as Object;
  out['tokenizer_config'] = nextTok as Object;
  return out;
}

/** 写 JSON 文件，返回是否成功（调用方据此决定是否切换路径） */
function writeJson(path: string, value: Object): boolean {
  try {
    const file = fs.openSync(path, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
    try {
      fs.writeSync(file.fd, JSON.stringify(value));
    } finally {
      fs.closeSync(file.fd);
    }
    return true;
  } catch (err) {
    LogService.warn('ModelStore', `写 meta 失败：${JSON.stringify(err)}`);
    return false;
  }
}

/** 分段 meta 的相对路径改写为绝对路径；需要改写时写 engine_meta.json 并返回新路径（写盘失败保留原路径） */
function normalizeSectionMetaPaths(dir: string, metaPath: string): string {
  if (metaPath.length === 0) {
    return metaPath;
  }
  const rawMeta = readJson<Record<string, Object>>(metaPath);
  if (rawMeta === null) {
    return metaPath;
  }
  const embVal: Object | undefined = rawMeta['embedding_config'];
  const tokVal: Object | undefined = rawMeta['tokenizer_config'];
  const modelVal: Object | undefined = rawMeta['model_config'];
  if (modelVal === undefined || modelVal === null || typeof modelVal !== 'object' ||
    embVal === undefined || embVal === null || typeof embVal !== 'object' ||
    tokVal === undefined || tokVal === null || typeof tokVal !== 'object') {
    return metaPath;
  }
  const embRec: Record<string, Object> = embVal as Record<string, Object>;
  const tokRec: Record<string, Object> = tokVal as Record<string, Object>;
  const weightsVal: Object | undefined = embRec['embedding_weights'];
  const scaleVal: Object | undefined = embRec['embedding_dequant_scale'];
  const tokFileVal: Object | undefined = tokRec['tokenizer_file'];
  const weights: string = typeof weightsVal === 'string' ? weightsVal as string : '';
  const scale: string = typeof scaleVal === 'string' ? scaleVal as string : '';
  const tokFile: string = typeof tokFileVal === 'string' ? tokFileVal as string : '';
  const dirTokenizer: string = joinPath(dir, 'tokenizer.json');
  const needsFallbackTok: boolean = tokFile.length === 0 && fileExists(dirTokenizer);
  const relativeWeights: boolean = weights.length > 0 && !weights.startsWith('/');
  const relativeScale: boolean = scale.length > 0 && !scale.startsWith('/');
  const relativeTok: boolean = tokFile.length > 0 && !tokFile.startsWith('/');
  if (!relativeWeights && !relativeScale && !relativeTok && !needsFallbackTok) {
    return metaPath;
  }
  const fixed: Record<string, Object> | null = rewriteSectionMetaRecord(
    rawMeta,
    dir,
    needsFallbackTok ? dirTokenizer : ''
  );
  if (fixed === null) {
    return metaPath;
  }
  const fixedPath = joinPath(dir, 'engine_meta.json');
  return writeJson(fixedPath, fixed) ? fixedPath : metaPath;
}

/** 用 native 预检判定兼容性：cann 可执行 / 仅系统可用 / 未知 */
function detectCompat(omcPath: string): string {
  if (omcPath.length === 0) {
    return 'unknown';
  }
  try {
    const text = cannlmcore.omcCompat(omcPath);
    const info = JSON.parse(text) as CompatInfo;
    if (info.ok !== true) {
      return 'unknown';
    }
    return info.compatible === true ? 'cann' : 'system';
  } catch (err) {
    return 'unknown';
  }
}

interface CompatInfo {
  ok: boolean;
  compatible?: boolean;
}

/** 分块拼接两个文件到 target（循环读至 EOF、校验总字节数后原子重命名，避免短读截断永久缓存） */
function concatFiles(first: string, second: string, target: string): boolean {
  const CHUNK: number = 4 * 1024 * 1024;
  const tmpTarget: string = `${target}.tmp`;
  let dst: number = -1;
  try {
    const expectedSize: number = fs.statSync(first).size + fs.statSync(second).size;
    dst = fs.openSync(tmpTarget, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC).fd;
    let totalWritten: number = 0;
    const sources: string[] = [first, second];
    for (const srcPath of sources) {
      const src = fs.openSync(srcPath, fs.OpenMode.READ_ONLY);
      try {
        const buffer = new ArrayBuffer(CHUNK);
        let offset: number = 0;
        while (true) {
          const readLen: number = fs.readSync(src.fd, buffer, { offset: offset });
          if (readLen <= 0) {
            break;
          }
          let chunkWritten: number = 0;
          while (chunkWritten < readLen) {
            const slice: ArrayBuffer = buffer.slice(chunkWritten, readLen);
            const wrote: number = fs.writeSync(dst, slice);
            if (wrote <= 0) {
              throw new Error('concatFiles write returned 0');
            }
            chunkWritten += wrote;
          }
          offset += readLen;
          totalWritten += readLen;
        }
      } finally {
        fs.closeSync(src.fd);
      }
    }
    fs.closeSync(dst);
    dst = -1;
    const actualSize: number = fs.statSync(tmpTarget).size;
    if (totalWritten !== expectedSize || actualSize !== expectedSize) {
      LogService.warn(TAG, `拼接字节数不匹配：expected=${expectedSize}, written=${totalWritten}, stat=${actualSize}`);
      try {
        fs.unlinkSync(tmpTarget);
      } catch (cleanupErr) {
        // ignore
      }
      return false;
    }
    try {
      fs.renameSync(tmpTarget, target);
    } catch (renameErr) {
      if (fileExists(target)) {
        fs.unlinkSync(target);
      }
      fs.renameSync(tmpTarget, target);
    }
    return true;
  } catch (err) {
    LogService.warn(TAG, `拼接失败：${JSON.stringify(err)}`);
    if (dst >= 0) {
      try {
        fs.closeSync(dst);
      } catch (closeErr) {
        // ignore
      }
      dst = -1;
    }
    try {
      if (fileExists(tmpTarget)) {
        fs.unlinkSync(tmpTarget);
      }
    } catch (cleanupErr) {
      // ignore
    }
    return false;
  } finally {
    if (dst >= 0) {
      try {
        fs.closeSync(dst);
      } catch (closeErr) {
        // ignore
      }
    }
  }
}

/** 归一化入口：返回可交给引擎的 meta 路径（失败时原样返回原 meta） */
function normalizeEngineMeta(dir: string, flatMetaPath: string, apiConfigPath: string): string {
  if (flatMetaPath.length === 0) {
    return flatMetaPath;
  }
  const flat = readJson<FlatMeta>(flatMetaPath);
  if (flat === null) {
    return flatMetaPath;
  }
  // 已经是分段结构：直接用
  const raw = readJson<EngineMeta>(flatMetaPath);
  if (raw !== null && raw.model_config !== undefined && raw.model_config !== null) {
    return flatMetaPath;
  }

  const api = readJson<ApiConfig>(apiConfigPath);
  const initTokenLen = api !== null && api.maxGenTokens !== undefined && api.maxGenTokens > 0
    ? Math.min(api.maxGenTokens, 2048) : 2048;

  const model: ModelConfigSection = {
    hidden_size: flat.hidden_size !== undefined ? flat.hidden_size : 0,
    max_io_tokens: flat.max_io_tokens !== undefined ? flat.max_io_tokens : 24576,
    model_type: flat.model_type !== undefined ? flat.model_type : 'qwen2',
    num_hidden_layers: flat.num_hidden_layers !== undefined ? flat.num_hidden_layers : 0,
    pad_token_id: flat.pad_token_id !== undefined ? flat.pad_token_id : 0,
    kv_cache_max_len: flat.kv_cache_max_len !== undefined ? flat.kv_cache_max_len : 4096,
    vocab_size: flat.vocab_size !== undefined ? flat.vocab_size : 0,
    vocab_align_size: flat.vocab_size !== undefined ? flat.vocab_size : 0,
    prefill_len: [flat.prefill_len !== undefined ? flat.prefill_len : 64],
    decode_len: [1],
    kv_cache_format: 'nd',
    num_attention_kv_heads: flat.num_attention_kv_heads !== undefined ? flat.num_attention_kv_heads : 0,
    num_attention_head_dims: flat.num_attention_head_dims !== undefined ? flat.num_attention_head_dims : 0,
    batch_num: 1,
    kv_cache_type: 'fp16',
    sliding_window: 0,
    sliding_window_head_dim: 0,
    init_token_len: initTokenLen
  };

  // 社区包为老布局：embedding 表与 dequant scale 分两个文件；引擎要求单文件
  // 内含 [表][scale] 两段（key embedding_dequant_scale 已废弃）。这里在安装期
  // 合并一次，避免引擎读越界导致 embedding 降级为 tokenId 路径。
  const tableName = flat.embedding_weights !== undefined ? flat.embedding_weights : 'final_quant_model.embedding_weights';
  const tablePath = joinPath(dir, tableName);
  const scaleName = flat.embedding_dequant_scale !== undefined ? flat.embedding_dequant_scale : '';
  const scalePath = scaleName.length > 0 ? joinPath(dir, scaleName) : '';
  const combinedPath = joinPath(dir, 'engine_embedding.bin');
  if (fs.accessSync(tablePath) && scalePath.length > 0 && fs.accessSync(scalePath)) {
    let needConcat: boolean = !fs.accessSync(combinedPath);
    if (!needConcat) {
      try {
        const expectedBytes: number = fs.statSync(tablePath).size + fs.statSync(scalePath).size;
        if (fs.statSync(combinedPath).size !== expectedBytes) {
          needConcat = true;
        }
      } catch (sizeErr) {
        needConcat = true;
      }
    }
    if (needConcat) {
      if (concatFiles(tablePath, scalePath, combinedPath)) {
        LogService.info(TAG, `已生成引擎 embedding 合并文件：${combinedPath}`);
      } else {
        LogService.warn(TAG, 'embedding 合并失败，回落到原始表文件');
      }
    }
  }
  const embeddingName = fs.accessSync(combinedPath) ? 'engine_embedding.bin' : tableName;
  const embedding: EmbeddingConfigSection = {
    embedding_weights: joinPath(dir, embeddingName),
    embedding_quant_mode: 'per_token',
    embedding_load_mode: 'in_memory',
    embedding_type: flat.embedding_input_type !== undefined ? flat.embedding_input_type : 'int8',
    embedding_scale_type: 'fp32',
    token_identity_type: 'int8',
    token_identity_scale_type: 'fp32'
  };

  const tokenizerPath = joinPath(dir, 'tokenizer.json');
  const tokenizer: TokenizerConfigSection = {
    tokenizer_file: tokenizerPath,
    bos_token_id: flat.bos_token_id !== undefined ? flat.bos_token_id : -1,
    eos_token_id: flat.eos_token_id !== undefined ? flat.eos_token_id : -1,
    bos_token: '<bos>',
    eos_token: '<eos>',
    add_bos: false,
    add_eos: false
  };

  const meta: EngineMeta = {
    model_config: model,
    embedding_config: embedding,
    tokenizer_config: tokenizer
  };
  const target = joinPath(dir, 'engine_meta.json');
  try {
    if (model.hidden_size <= 0 || model.num_hidden_layers <= 0 || model.vocab_size <= 0 ||
      model.num_attention_kv_heads <= 0 || model.num_attention_head_dims <= 0) {
      LogService.warn(TAG, `meta 归一化缺少关键字段，保持原 meta：${flatMetaPath}`);
      return flatMetaPath;
    }
    const file = fs.openSync(target, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
    try {
      fs.writeSync(file.fd, JSON.stringify(meta));
    } finally {
      fs.closeSync(file.fd);
    }
    LogService.info(TAG, `已生成引擎 meta：${target}`);
    return target;
  } catch (err) {
    LogService.warn(TAG, `meta 归一化写盘失败：${JSON.stringify(err)}`);
    return flatMetaPath;
  }
}
