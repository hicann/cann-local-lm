#!/usr/bin/env node
/*
 * infiniLLM推理器 — 模型包目录布局识别（纯逻辑 host 测试）
 * 运行：node scripts/test-model-layout.mjs
 *
 * 覆盖：平铺 / 单层版本目录 / 多层目录 / 引擎原生布局 / dspark runner /
 *       单图兜底 / 隐藏目录 / 多候选不猜测 / 六包（MiniCPM5 CHS/CPro、V4.7 CHS/CPro）
 *       配置与文件识别 / 语言与视觉权重区分 / Legacy 布局保留。
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as nodeModule from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const { stripTypeScriptTypes } = nodeModule;
if (typeof stripTypeScriptTypes !== 'function') {
  console.error(
    `Error: ${process.argv[1]} requires Node.js >= 22.6.0 (module.stripTypeScriptTypes), ` +
    `current runtime is ${process.version}.`
  );
  process.exit(1);
}

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const source = readFileSync(join(root, 'entry/src/main/ets/model/ModelLayout.ets'), 'utf8');
const js = stripTypeScriptTypes(source, { mode: 'strip' });
const layout = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
const {
  findLayoutRoot, isPackageRoot, pickOmcPair, probePackage, probeVisionAssets, MAX_LAYOUT_DEPTH,
  PACKAGE_KIND_MINICPM5, PACKAGE_KIND_V47, PACKAGE_KIND_LEGACY, contextBudgetFromMetaText
} = layout;

let passed = 0;
let failed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}`);
    console.error(`        ${String(err.message).split('\n')[0]}`);
  }
}

/** 由文件路径集合构造假文件系统（目录根据文件路径自动生成） */
function makeFs(files) {
  const fileSet = new Set(files);
  const dirSet = new Set(['/']);
  for (const p of fileSet) {
    let d = p.substring(0, p.lastIndexOf('/')) || '/';
    while (true) {
      dirSet.add(d);
      if (d === '/') {
        break;
      }
      d = d.substring(0, d.lastIndexOf('/')) || '/';
    }
  }
  function children(dir) {
    const prefix = dir === '/' ? '/' : dir + '/';
    const out = new Set();
    for (const f of [...fileSet, ...dirSet]) {
      if (!f.startsWith(prefix)) {
        continue;
      }
      const name = f.slice(prefix.length).split('/')[0];
      if (name.length > 0) {
        out.add(name);
      }
    }
    return [...out];
  }
  return {
    exists: (p) => fileSet.has(p) || dirSet.has(p),
    isDir: (p) => dirSet.has(p),
    list: (p) => children(p)
  };
}

const MODEL = '/models/MiniCPM-V-4.7-1B';

test('L0-01 平铺：api_config.json 在模型根 → 根即包根', () => {
  const fs = makeFs([
    `${MODEL}/api_config.json`, `${MODEL}/prefill.omc`, `${MODEL}/decode.omc`, `${MODEL}/tokenizer.json`
  ]);
  assert.equal(isPackageRoot(fs, MODEL), true);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-02 社区 zip 多一层版本目录 → 找到内层包根', () => {
  const inner = `${MODEL}/MiniCPM-V4.7-1B-K0200-20261214`;
  const fs = makeFs([
    `${inner}/api_config.json`, `${inner}/prefill.omc`, `${inner}/decode.omc`,
    `${inner}/tokenizer.json`, `${inner}/language-weight/SubGraph_0.weight`, `${MODEL}/engine_meta.json`
  ]);
  assert.equal(isPackageRoot(fs, MODEL), false);
  assert.equal(isPackageRoot(fs, inner), true);
  assert.equal(findLayoutRoot(fs, MODEL), inner);
});

test('L0-03 连续套两层目录 → 找到最深一层包根', () => {
  const inner = `${MODEL}/wrapper-a/wrapper-b`;
  const fs = makeFs([`${inner}/api_config.json`, `${inner}/prefill.omc`, `${inner}/decode.omc`]);
  assert.equal(findLayoutRoot(fs, MODEL), inner);
});

test('L0-04 引擎原生布局（prefill/ + decode/ + model.json）→ 根即包根', () => {
  const fs = makeFs([
    `${MODEL}/prefill/prefill.omc`, `${MODEL}/decode/decode.omc`, `${MODEL}/model.json`,
    `${MODEL}/prefill/weight/SubGraph_0.weight`, `${MODEL}/decode/weight/SubGraph_0.weight`
  ]);
  assert.equal(isPackageRoot(fs, MODEL), true);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-05 dspark runner.json 在根 → 根即包根，不误进 draft/context', () => {
  const fs = makeFs([
    `${MODEL}/api_config.json`, `${MODEL}/runner.json`, `${MODEL}/model.omc`,
    `${MODEL}/prefill.omc`, `${MODEL}/draft/draft.omc`, `${MODEL}/context/context.omc`,
    `${MODEL}/verify.omc`, `${MODEL}/tokenizer.json`
  ]);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-06 无自描述入口但有单个 .omc → 仍识别为包根', () => {
  const fs = makeFs([`${MODEL}/model.omc`, `${MODEL}/tokenizer.json`]);
  assert.equal(isPackageRoot(fs, MODEL), true);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-07 隐藏目录不作为包根候选', () => {
  const fs = makeFs([`${MODEL}/.backup-old/api_config.json`, `${MODEL}/.backup-old/prefill.omc`]);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-08 多个包根候选 → 不静默选择，返回原目录', () => {
  const fs = makeFs([`${MODEL}/a/api_config.json`, `${MODEL}/b/api_config.json`]);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-09 没有任何产物标记 → 返回原目录', () => {
  const fs = makeFs([`${MODEL}/readme.txt`]);
  assert.equal(isPackageRoot(fs, MODEL), false);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-10 超过最大搜索深度不再向下找', () => {
  const inner = `${MODEL}/${'d/'.repeat(MAX_LAYOUT_DEPTH + 1)}pkg`;
  const fs = makeFs([`${inner}/api_config.json`]);
  assert.equal(findLayoutRoot(fs, MODEL), MODEL);
});

test('L0-11 omc 配对优先显式文件名，不被遍历顺序影响', () => {
  // 旧 bug：decode.omc 排在前面时被当成 prefill
  assert.deepEqual(pickOmcPair([`${MODEL}/decode.omc`, `${MODEL}/prefill.omc`]),
    [`${MODEL}/prefill.omc`, `${MODEL}/decode.omc`]);
  // 多余图（vision/verify）不参与配对
  assert.deepEqual(pickOmcPair([`${MODEL}/verify.omc`, `${MODEL}/decode.omc`, `${MODEL}/vision.omc`,
    `${MODEL}/prefill.omc`]), [`${MODEL}/prefill.omc`, `${MODEL}/decode.omc`]);
});

test('L0-12 dspark 布局（prefill.omc + model.omc）配对正确', () => {
  assert.deepEqual(pickOmcPair([`${MODEL}/model.omc`, `${MODEL}/prefill.omc`, `${MODEL}/verify.omc`,
    `${MODEL}/draft/model.omc`]), [`${MODEL}/prefill.omc`, `${MODEL}/model.omc`]);
});

test('L0-13 旧 *_spec 命名与单图兜底', () => {
  assert.deepEqual(pickOmcPair([`${MODEL}/model_spec.omc`, `${MODEL}/model.omc`]),
    [`${MODEL}/model.omc`, `${MODEL}/model_spec.omc`]);
  assert.deepEqual(pickOmcPair([`${MODEL}/only.omc`]), [`${MODEL}/only.omc`, `${MODEL}/only.omc`]);
  assert.deepEqual(pickOmcPair([]), ['', '']);
});

test('L0-14 Qwen4 256K MTP3 扁平目录：识别包根并忽略 mtp_/draft_/verify_ 辅助图', () => {
  const qwenDir = '/data/storage/el2/base/haps/entry/files/models/Qwen4-35B-A3B-256K-MTP3';
  const fs = makeFs([
    `${qwenDir}/mtp_draft.omc`,
    `${qwenDir}/draft_prefill.omc`,
    `${qwenDir}/verify_s4.omc`,
    `${qwenDir}/decode.omc`,
    `${qwenDir}/prefill.omc`,
    `${qwenDir}/embeddings.lut12.bin`,
    `${qwenDir}/mtp_shortlist_ids.bin`,
    `${qwenDir}/model.json`,
    `${qwenDir}/tokenizer.json`,
    `${qwenDir}/weight/weight_0.weight`,
    `${qwenDir}/weight/SubGraph_abc.weight`,
  ]);
  assert.equal(isPackageRoot(fs, qwenDir), true);
  assert.equal(findLayoutRoot(fs, qwenDir), qwenDir);
  assert.deepEqual(
    pickOmcPair([
      `${qwenDir}/mtp_draft.omc`,
      `${qwenDir}/draft_prefill.omc`,
      `${qwenDir}/verify_s4.omc`,
      `${qwenDir}/decode.omc`,
      `${qwenDir}/prefill.omc`,
    ]),
    [`${qwenDir}/prefill.omc`, `${qwenDir}/decode.omc`],
  );
  // 缺少 decode.omc 时优先回退 verify_s4.omc；无 verify 时仍退回 prefill.omc，不误选 mtp_draft.omc / draft_prefill.omc
  assert.deepEqual(
    pickOmcPair([
      `${qwenDir}/mtp_draft.omc`,
      `${qwenDir}/draft_prefill.omc`,
      `${qwenDir}/verify_s4.omc`,
      `${qwenDir}/prefill.omc`,
    ]),
    [`${qwenDir}/prefill.omc`, `${qwenDir}/verify_s4.omc`],
  );
  assert.deepEqual(
    pickOmcPair([
      `${qwenDir}/mtp_draft.omc`,
      `${qwenDir}/draft_prefill.omc`,
      `${qwenDir}/prefill.omc`,
    ]),
    [`${qwenDir}/prefill.omc`, `${qwenDir}/prefill.omc`],
  );
});

test('L0-15 Qwen4 20261219 统一 weight_0 OMC 布局：无 decode.omc、含多 prefill 档位与 vision/ 子目录', () => {
  const qwenDir = '/data/storage/el2/base/haps/entry/files/models/qwen4-35b-a3b-256k-20261219';
  const fs = makeFs([
    `${qwenDir}/prefill_s128.omc`,
    `${qwenDir}/prefill_s512_mrope.omc`,
    `${qwenDir}/prefill.omc`,
    `${qwenDir}/verify_s4.omc`,
    `${qwenDir}/mtp_draft.omc`,
    `${qwenDir}/draft_prefill.omc`,
    `${qwenDir}/vision/vision.omc`,
    `${qwenDir}/weight/weight_0.weight`,
    `${qwenDir}/vision/weight/weight_0.weight`,
    `${qwenDir}/embeddings.lut12.bin`,
    `${qwenDir}/mtp_shortlist_ids.bin`,
    `${qwenDir}/rotary.bin`,
    `${qwenDir}/ple_meta.json`,
    `${qwenDir}/ple.bin`,
    `${qwenDir}/model.json`,
    `${qwenDir}/tokenizer.json`,
  ]);
  assert.equal(isPackageRoot(fs, qwenDir), true);
  assert.equal(findLayoutRoot(fs, qwenDir), qwenDir);
  assert.deepEqual(
    pickOmcPair([
      `${qwenDir}/prefill_s128.omc`,
      `${qwenDir}/prefill_s512_mrope.omc`,
      `${qwenDir}/prefill.omc`,
      `${qwenDir}/verify_s4.omc`,
      `${qwenDir}/mtp_draft.omc`,
      `${qwenDir}/draft_prefill.omc`,
      `${qwenDir}/vision/vision.omc`,
    ]),
    [`${qwenDir}/prefill.omc`, `${qwenDir}/verify_s4.omc`],
  );
});

test('L0-16 六包识别：CHS MiniCPM5-1B（meta.json + language-weight/weight_0.weight）', () => {
  const dir = '/models/neutral-a';
  const fs = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/meta.json`, `${dir}/tokenizer.json`,
    `${dir}/tokenizer_config.json`, `${dir}/chat_template.jinja`,
    `${dir}/language-weight/weight_0.weight`
  ]);
  assert.equal(isPackageRoot(fs, dir), true);
  assert.equal(findLayoutRoot(fs, dir), dir);
  const p = probePackage(fs, dir);
  assert.equal(p.kind, PACKAGE_KIND_MINICPM5);
  assert.equal(p.root, dir);
  assert.equal(p.metaJson, `${dir}/meta.json`);
  assert.equal(p.prefillOmc, `${dir}/prefill.omc`);
  assert.equal(p.decodeOmc, `${dir}/decode.omc`);
  assert.equal(p.languageWeightDir, `${dir}/language-weight`);
  assert.equal(p.visionOmc, '');
  assert.equal(p.visionWeightDir, '');
  assert.equal(p.embeddingWeights, '');
  assert.equal(p.hasVision, false);
  assert.equal(p.constantsDir, '');
  assert.equal(p.tokenizerPath, `${dir}/tokenizer.json`);
  assert.equal(p.tokenizerType, 'MiniCPM');
  assert.equal(p.sharedWeight, true);
  assert.equal(p.chatTemplatePath, `${dir}/chat_template.jinja`);
});

test('L0-17 六包识别：CHS MiniCPM5-2B 嵌套版本目录仍定位到内层包根', () => {
  const outer = '/models/neutral-b';
  const dir = `${outer}/MiniCPM5-2B-K0200-20261219`;
  const fs = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/meta.json`, `${dir}/tokenizer.json`,
    `${dir}/tokenizer_config.json`, `${dir}/chat_template.jinja`,
    `${dir}/language-weight/weight_0.weight`
  ]);
  assert.equal(findLayoutRoot(fs, outer), dir);
  const p = probePackage(fs, dir);
  assert.equal(p.kind, PACKAGE_KIND_MINICPM5);
  assert.equal(p.metaJson, `${dir}/meta.json`);
  assert.equal(p.languageWeightDir, `${dir}/language-weight`);
  assert.equal(p.tokenizerType, 'MiniCPM');
  assert.equal(p.sharedWeight, true);
});

test('L0-18 六包识别：CPro MiniCPM5-1B（minicpm5_1b.json）', () => {
  const dir = '/models/neutral-c';
  const fs = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/minicpm5_1b.json`,
    `${dir}/tokenizer.json`, `${dir}/tokenizer_config.json`, `${dir}/chat_template.jinja`,
    `${dir}/language-weight/weight_0.weight`
  ]);
  assert.equal(findLayoutRoot(fs, dir), dir);
  const p = probePackage(fs, dir);
  assert.equal(p.kind, PACKAGE_KIND_MINICPM5);
  assert.equal(p.metaJson, `${dir}/minicpm5_1b.json`);
  assert.equal(p.languageWeightDir, `${dir}/language-weight`);
  assert.equal(p.tokenizerPath, `${dir}/tokenizer.json`);
  assert.equal(p.tokenizerType, 'MiniCPM');
  assert.equal(p.sharedWeight, false);
  assert.equal(p.hasVision, false);
});

test('L0-19 六包识别：CPro MiniCPM5-2B（minicpm5_2b.json）', () => {
  const dir = '/models/neutral-d';
  const fs = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/minicpm5_2b.json`,
    `${dir}/tokenizer.json`, `${dir}/language-weight/weight_0.weight`
  ]);
  assert.equal(findLayoutRoot(fs, dir), dir);
  const p = probePackage(fs, dir);
  assert.equal(p.kind, PACKAGE_KIND_MINICPM5);
  assert.equal(p.metaJson, `${dir}/minicpm5_2b.json`);
  assert.equal(p.languageWeightDir, `${dir}/language-weight`);
  assert.equal(p.tokenizerType, 'MiniCPM');
  assert.equal(p.sharedWeight, false);
});

test('L0-20 六包识别：CHS V4.7（独立 embedding + 语言/视觉权重 + vision.omc）', () => {
  const dir = '/models/neutral-e';
  const fs = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/vision.omc`,
    `${dir}/minicpm_v4_7.json`, `${dir}/minicpm_v4_7.embedding_weights`,
    `${dir}/language-weight/weight_0.weight`, `${dir}/vision-weight/SubGraph_0.weight`,
    `${dir}/tokenizer.json`, `${dir}/tokenizer_config.json`, `${dir}/chat_template.jinja`
  ]);
  assert.equal(isPackageRoot(fs, dir), true);
  assert.equal(findLayoutRoot(fs, dir), dir);
  const p = probePackage(fs, dir);
  assert.equal(p.kind, PACKAGE_KIND_V47);
  assert.equal(p.metaJson, `${dir}/minicpm_v4_7.json`);
  assert.equal(p.prefillOmc, `${dir}/prefill.omc`);
  assert.equal(p.decodeOmc, `${dir}/decode.omc`);
  assert.equal(p.visionOmc, `${dir}/vision.omc`);
  assert.equal(p.languageWeightDir, `${dir}/language-weight`);
  assert.equal(p.visionWeightDir, `${dir}/vision-weight`);
  assert.notEqual(p.languageWeightDir, p.visionWeightDir);
  assert.equal(p.embeddingWeights, `${dir}/minicpm_v4_7.embedding_weights`);
  assert.equal(p.hasVision, true);
  assert.equal(p.constantsDir, '');
  assert.equal(p.tokenizerType, 'Qwen');
  assert.equal(p.sharedWeight, false);
  assert.equal(p.chatTemplatePath, `${dir}/chat_template.jinja`);
});

test('L0-21 六包识别：CPro V4.7 保留 constants/，缺 vision 资产时 hasVision=false', () => {
  const dir = '/models/neutral-f';
  const fs = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/vision.omc`,
    `${dir}/minicpm_v4_7.json`, `${dir}/minicpm_v4_7.embedding_weights`,
    `${dir}/language-weight/weight_0.weight`, `${dir}/vision-weight/SubGraph_0.weight`,
    `${dir}/constants/vision_graph_constants.bin`, `${dir}/tokenizer.json`
  ]);
  const p = probePackage(fs, dir);
  assert.equal(p.kind, PACKAGE_KIND_V47);
  assert.equal(p.constantsDir, `${dir}/constants`);
  assert.equal(p.hasVision, true);
  assert.equal(p.tokenizerType, 'Qwen');
  const noVision = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`,
    `${dir}/minicpm_v4_7.json`, `${dir}/minicpm_v4_7.embedding_weights`,
    `${dir}/language-weight/weight_0.weight`,
    `${dir}/constants/vision_graph_constants.bin`, `${dir}/tokenizer.json`
  ]);
  const q = probePackage(noVision, dir);
  assert.equal(q.kind, PACKAGE_KIND_V47);
  assert.equal(q.visionOmc, '');
  assert.equal(q.visionWeightDir, '');
  assert.equal(q.hasVision, false);
});

test('L0-22 配置驱动而非目录名/固定型号：任意 minicpm5_*.json 可识别，缺语言权重不误判', () => {
  const dir = '/models/anything';
  const fs = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/minicpm5_4b.json`,
    `${dir}/tokenizer.json`, `${dir}/language-weight/weight_0.weight`
  ]);
  const p = probePackage(fs, dir);
  assert.equal(p.kind, PACKAGE_KIND_MINICPM5);
  assert.equal(p.metaJson, `${dir}/minicpm5_4b.json`);
  assert.equal(p.tokenizerType, 'MiniCPM');
  const missingWeight = makeFs([
    `${dir}/prefill.omc`, `${dir}/decode.omc`, `${dir}/meta.json`, `${dir}/tokenizer.json`
  ]);
  assert.equal(probePackage(missingWeight, dir).kind, PACKAGE_KIND_LEGACY);
  assert.equal(probePackage(missingWeight, dir).metaJson, '');
});

test('L0-23 Legacy 布局不被标准包抢占（api_config / runner / model.json / 原生目录）', () => {
  const apiDir = '/models/legacy-api';
  const apiFs = makeFs([
    `${apiDir}/api_config.json`, `${apiDir}/meta.json`, `${apiDir}/prefill.omc`,
    `${apiDir}/decode.omc`, `${apiDir}/language-weight/weight_0.weight`
  ]);
  assert.equal(probePackage(apiFs, apiDir).kind, PACKAGE_KIND_LEGACY);
  assert.equal(findLayoutRoot(apiFs, apiDir), apiDir);

  const flatDir = '/models/legacy-flat';
  const flatFs = makeFs([
    `${flatDir}/model.json`, `${flatDir}/prefill.omc`, `${flatDir}/decode.omc`,
    `${flatDir}/tokenizer.json`, `${flatDir}/weight/weight_0.weight`
  ]);
  assert.equal(probePackage(flatFs, flatDir).kind, PACKAGE_KIND_LEGACY);
  assert.equal(findLayoutRoot(flatFs, flatDir), flatDir);

  const runnerDir = '/models/legacy-runner';
  const runnerFs = makeFs([
    `${runnerDir}/runner.json`, `${runnerDir}/prefill.omc`, `${runnerDir}/model.omc`,
    `${runnerDir}/model.json`, `${runnerDir}/tokenizer.json`
  ]);
  assert.equal(probePackage(runnerFs, runnerDir).kind, PACKAGE_KIND_LEGACY);

  const nativeDir = '/models/legacy-native';
  const nativeFs = makeFs([
    `${nativeDir}/prefill/prefill.omc`, `${nativeDir}/decode/decode.omc`,
    `${nativeDir}/prefill/weight/SubGraph_0.weight`, `${nativeDir}/decode/weight/SubGraph_0.weight`,
    `${nativeDir}/model.json`, `${nativeDir}/tokenizer.json`
  ]);
  assert.equal(findLayoutRoot(nativeFs, nativeDir), nativeDir);
  assert.equal(probePackage(nativeFs, nativeDir).kind, PACKAGE_KIND_LEGACY);

  const unknownDir = '/models/unknown';
  const unknownFs = makeFs([`${unknownDir}/readme.txt`]);
  assert.equal(probePackage(unknownFs, unknownDir).kind, PACKAGE_KIND_LEGACY);
  assert.equal(probePackage(unknownFs, unknownDir).prefillOmc, '');
});

test('contextBudgetFromMetaText：max_io_tokens 优先，缺省回落 kv_cache_max_len，非法返回 0', () => {
  assert.equal(contextBudgetFromMetaText(''), 0);
  assert.equal(contextBudgetFromMetaText('not json'), 0);
  assert.equal(contextBudgetFromMetaText('{"model_config":{}}'), 0);
  assert.equal(contextBudgetFromMetaText('{"model_config":{"max_io_tokens":262144,"kv_cache_max_len":262144}}'), 262144);
  assert.equal(contextBudgetFromMetaText('{"model_config":{"max_io_tokens":8192,"kv_cache_max_len":2048}}'), 8192);
  assert.equal(contextBudgetFromMetaText('{"model_config":{"kv_cache_max_len":33792}}'), 33792);
  assert.equal(contextBudgetFromMetaText('{"model_config":{"max_io_tokens":0,"kv_cache_max_len":4096}}'), 4096);
});

test('L0-24 Qwen4 视觉子目录布局：vision/vision.omc + vision/weight/ 与独立 vision/vision.omc / vision_weight/', () => {
  const qwenSub = '/models/Qwen4-35B-A3B-Vision';
  const fsSub = makeFs([
    `${qwenSub}/prefill.omc`, `${qwenSub}/verify_s4.omc`, `${qwenSub}/model.json`,
    `${qwenSub}/tokenizer.json`, `${qwenSub}/weight/weight_0.weight`,
    `${qwenSub}/vision/vision.omc`, `${qwenSub}/vision/weight/weight_0.weight`
  ]);
  const vSub = probeVisionAssets(fsSub, qwenSub);
  assert.equal(vSub.hasVision, true);
  assert.equal(vSub.visionOmc, `${qwenSub}/vision/vision.omc`);
  assert.equal(vSub.visionWeightDir, `${qwenSub}/vision/weight`);
  const pSub = probePackage(fsSub, qwenSub);
  assert.equal(pSub.kind, PACKAGE_KIND_LEGACY);
  assert.equal(pSub.hasVision, true);
  assert.equal(pSub.visionOmc, `${qwenSub}/vision/vision.omc`);
  assert.equal(pSub.visionWeightDir, `${qwenSub}/vision/weight`);

  // 独立内嵌权重 vision/vision.omc（无 vision/weight/）
  const qwenStandalone = '/models/Qwen4-35B-Standalone-Vision';
  const fsStandalone = makeFs([
    `${qwenStandalone}/prefill.omc`, `${qwenStandalone}/model.json`,
    `${qwenStandalone}/weight/weight_0.weight`, `${qwenStandalone}/vision/vision.omc`
  ]);
  const vStandalone = probeVisionAssets(fsStandalone, qwenStandalone);
  assert.equal(vStandalone.hasVision, true);
  assert.equal(vStandalone.visionOmc, `${qwenStandalone}/vision/vision.omc`);
  assert.equal(vStandalone.visionWeightDir, '');

  // 平铺 vision.omc + vision_weight/
  const qwenFlat = '/models/Qwen4-35B-Flat-Vision';
  const fsFlat = makeFs([
    `${qwenFlat}/prefill.omc`, `${qwenFlat}/model.json`,
    `${qwenFlat}/vision.omc`, `${qwenFlat}/vision_weight/weight_0.weight`
  ]);
  const vFlat = probeVisionAssets(fsFlat, qwenFlat);
  assert.equal(vFlat.hasVision, true);
  assert.equal(vFlat.visionOmc, `${qwenFlat}/vision.omc`);
  assert.equal(vFlat.visionWeightDir, `${qwenFlat}/vision_weight`);
});

console.log(`\nModelLayout tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
