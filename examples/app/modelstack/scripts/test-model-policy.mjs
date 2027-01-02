#!/usr/bin/env node
/*
 * H0-01~08、H0-19：白名单、可安装文件过滤、版本排序、无模型时 Hero 选型（纯逻辑 host 测试）
 * 运行：node scripts/test-model-policy.mjs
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
const fixture = JSON.parse(readFileSync(join(root, 'scripts/fixtures/community-20261217.json'), 'utf8'));
const source = readFileSync(join(root, 'entry/src/main/ets/model/ModelPolicy.ets'), 'utf8');
const js = stripTypeScriptTypes(source, { mode: 'strip' });
const policy = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
const {
  WHITELISTED_MODELS, isModelAllowed, isModelWhitelisted, installableFiles,
  sortedInstallableFiles, pickLatestFile, parsePackageInfo, filesForMachine, isSameMachineVersion,
  versionLabel, versionLabelCompact, stripZipSuffix, pickReadyModelId,
  DEFAULT_OFFLOAD_SLOTS, resolveOffloadSlots
} = policy;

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

function file(name, size, extra = {}) {
  return { name, size, sha: 'x', downloadUrl: `https://example.invalid/${name}`, htmlUrl: '', ...extra };
}

console.log('ModelPolicy tests :: 2026-12-17 snapshot');

test('H0-01 快照 57 个模型经白名单筛选后可见 3 个（MiniCPM5-1B/2B、MiniCPM-V-4.7-1B）', () => {
  assert.equal(fixture.count, 57);
  assert.equal(fixture.models.length, 57);
  const visible = fixture.models.filter((m) => isModelAllowed(m));
  assert.equal(visible.length, 3);
  assert.deepEqual(new Set(visible.map((m) => m.enName)),
    new Set(['MiniCPM5-1B', 'MiniCPM5-2B', 'MiniCPM-V-4.7-1B']));
  const hidden = fixture.models.filter((m) => !isModelAllowed(m));
  assert.equal(hidden.length, 54);
  for (const m of hidden) {
    assert.ok(!isModelWhitelisted(m.id, m.enName), `${m.enName} should not be whitelisted`);
  }
  for (const name of ['DeepSeek-R1-Distill-Qwen-1.5B', 'Qwen3-8B', 'bge-m3', 'openPangu-Ultra-MoE-718B']) {
    const m = fixture.models.find((x) => x.enName === name);
    assert.ok(m, `fixture missing ${name}`);
    assert.equal(isModelAllowed(m), false, `${name} should be hidden`);
  }
  for (const m of visible) {
    assert.ok(isModelWhitelisted(m.id, m.enName));
  }
});

test('H0-02 白名单长度 4、条目完整、无重复', () => {
  assert.equal(WHITELISTED_MODELS.length, 4);
  const ids = new Set(WHITELISTED_MODELS.map((b) => b.id));
  const names = new Set(WHITELISTED_MODELS.map((b) => b.enName));
  assert.equal(ids.size, 4);
  assert.equal(names.size, 4);
  // Qwen4-35B-A3B 于 12-30 上架，不在 12-17 快照中；其余 3 个须与快照一致
  for (const b of WHITELISTED_MODELS) {
    if (b.enName === 'Qwen4-35B-A3B') {
      assert.equal(b.id, '6b28f4604c68e63de5493efd');
      continue;
    }
    const snap = fixture.models.find((m) => m.id === b.id);
    assert.ok(snap, `whitelist id not in snapshot: ${b.id}`);
    assert.equal(snap.enName, b.enName);
    assert.equal(snap.name, b.name);
  }
});

test('H0-03 后续新上架模型（不在白名单）默认隐藏；Qwen4 在白名单内可见', () => {
  assert.equal(isModelAllowed({ id: 'future-model-1', enName: 'Future-Model-9B' }), false);
  assert.equal(isModelAllowed({ id: '6b28f4604c68e63de5493efd', enName: 'Qwen4-35B-A3B' }), true);
  assert.equal(isModelAllowed({ id: 'new-id', enName: 'Qwen4-35B-A3B' }), true);
  assert.equal(isModelAllowed({ id: '6b223d0e45abef7b95704809', enName: 'MiniCPM-V-4.7-1B' }), true);
});

test('H0-04 id/enName 任一命中即放行；白名单外模型不被误放行', () => {
  assert.equal(isModelAllowed({ id: 'different', enName: 'MiniCPM5-1B' }), true);
  assert.equal(isModelAllowed({ id: '6b2238234c68e63de5493efb', enName: 'different' }), true);
  assert.equal(isModelAllowed({ id: 'different', enName: 'Qwen3-8B' }), false);
  assert.equal(isModelAllowed({ id: '68d1fdfd4499b9672bd1677b', enName: 'other-name' }), false);
  assert.equal(isModelAllowed({ id: '6b335daf45abef7b95704814', enName: 'ux-models-test' }), false);
});

test('H0-05 仅合法 zip 可安装（过滤 .pth / 空地址 / size=0 / 保留大写 .ZIP）', () => {
  const files = [
    file('a.zip', 100),
    file('b.pth', 100),
    file('c.zip', 100, { downloadUrl: '' }),
    file('d.zip', 0),
    file('README.md', 10),
    file('E.ZIP', 50),
    file('f.bin', 100, { downloadUrl: '' })
  ];
  const got = installableFiles(files).map((f) => f.name);
  assert.deepEqual(got, ['a.zip', 'E.ZIP']);
});

test('H0-06 版本文件名解析：K0100/K0200 是机器代号，不是构建号', () => {
  const latest = parsePackageInfo('MiniCPM5-1B-dspark-K0200-20261216.zip');
  assert.equal(latest.valid, true);
  assert.equal(latest.variant, 'dspark');
  assert.equal(latest.variantLabel, 'DSpark');
  assert.equal(latest.machineCode, 'K0200');
  assert.equal(latest.dateText, '2026-12-16');
  assert.equal(latest.display, 'DSpark · K0200 · 2026-12-16');
  assert.equal(versionLabel('MiniCPM5-1B-dspark-K0200-20261216.zip'), latest.display);
  const other = parsePackageInfo('MiniCPM5-1B-ar-K0100-20261214.zip');
  assert.equal(other.machineCode, 'K0100');
  assert.equal(other.display, 'AR · K0100 · 2026-12-14');
  assert.equal(parsePackageInfo('MiniCPM5-1B-ar-k0100-20261214.zip').machineCode, 'K0100');
  // 社区 12 位日期时间包（YYYYMMDDHHMM），大写型号段不得被误判为 variant
  const qwen4 = parsePackageInfo('Qwen4-35B-A3B-K0100-202612261638.zip');
  assert.equal(qwen4.valid, true);
  assert.equal(qwen4.variant, '');
  assert.equal(qwen4.machineCode, 'K0100');
  assert.equal(qwen4.date, '20261226');
  assert.equal(qwen4.dateText, '2026-12-26');
  assert.equal(qwen4.display, 'K0100 · 2026-12-26');
  assert.equal(versionLabel('Qwen4-35B-A3B-K0100-202612261638.zip'), qwen4.display);
});

test('H0-07 同一模型按本机 K 代号过滤，各自取最新', () => {
  const files1b = [
    file('MiniCPM5-1B-ar-K0100-20261214.zip', 1875218866),
    file('MiniCPM5-1B-dspark-K0200-20261216.zip', 2177992596),
    file('MiniCPM5-1B-dspark-K0200-20261201.zip', 2000000000),
    file('MiniCPM5-1B-ar-K0100-20261220.zip', 1900000000)
  ];
  const k0200 = sortedInstallableFiles(filesForMachine(files1b, 'K0200'));
  assert.deepEqual(k0200.map((f) => f.name), [
    'MiniCPM5-1B-dspark-K0200-20261216.zip',
    'MiniCPM5-1B-dspark-K0200-20261201.zip'
  ]);
  assert.equal(pickLatestFile(k0200).name, 'MiniCPM5-1B-dspark-K0200-20261216.zip');
  const k0100 = sortedInstallableFiles(filesForMachine(files1b, 'K0100'));
  assert.deepEqual(k0100.map((f) => f.name), [
    'MiniCPM5-1B-ar-K0100-20261220.zip',
    'MiniCPM5-1B-ar-K0100-20261214.zip'
  ]);
  assert.equal(pickLatestFile(k0100).name, 'MiniCPM5-1B-ar-K0100-20261220.zip');

  const f2 = [
    file('MiniCPM5-2B-dspark-K0200-20261216.zip', 4563407859),
    file('minicpm5-2b-ar-K0100-20261214.zip', 3906879508)
  ];
  assert.equal(pickLatestFile(sortedInstallableFiles(filesForMachine(f2, 'K0200'))).name,
    'MiniCPM5-2B-dspark-K0200-20261216.zip');
  assert.equal(pickLatestFile(sortedInstallableFiles(filesForMachine(f2, 'K0100'))).name,
    'minicpm5-2b-ar-K0100-20261214.zip');

  const f47 = [
    file('MiniCPM-V4.7-1B-K0100-20261214.zip', 2532790124),
    file('MiniCPM-V4.7-1B-K0200-20261214.zip', 2534932566)
  ];
  assert.equal(pickLatestFile(sortedInstallableFiles(filesForMachine(f47, 'K0100'))).name,
    'MiniCPM-V4.7-1B-K0100-20261214.zip');
  assert.equal(pickLatestFile(sortedInstallableFiles(filesForMachine(f47, 'K0200'))).name,
    'MiniCPM-V4.7-1B-K0200-20261214.zip');
  assert.equal(parsePackageInfo('MiniCPM-V4.7-1B-K0200-20261214.zip').variant, '');
  assert.equal(parsePackageInfo('MiniCPM-V4.7-1B-K0200-20261214.zip').display, 'K0200 · 2026-12-14');

  // 本机没有对应 K 版本时不能回退到另一台机器的包
  assert.equal(pickLatestFile(filesForMachine(f2, 'K0300')), null);
  // 机器代号大小写/空白归一化
  assert.equal(filesForMachine(f2, ' k0200 ').length, 1);
  // 机器代号读取失败时保留全部可安装包（兼容行为）
  assert.equal(filesForMachine(f2, '').length, 2);
  assert.equal(filesForMachine(f2, '  ').length, 2);

  // Qwen4 12 位日期时间包：K0100 设备可见，K0200 设备无对应包
  const fqwen4 = [file('Qwen4-35B-A3B-K0100-202612261638.zip', 38681628328)];
  assert.equal(pickLatestFile(sortedInstallableFiles(filesForMachine(fqwen4, 'K0100'))).name,
    'Qwen4-35B-A3B-K0100-202612261638.zip');
  assert.equal(pickLatestFile(sortedInstallableFiles(filesForMachine(fqwen4, 'K0200'))), null);
});

test('H0-07b 跨机器版本不构成更新', () => {
  assert.equal(isSameMachineVersion(
    'MiniCPM5-1B-ar-K0100-20261214.zip', 'MiniCPM5-1B-dspark-K0200-20261216.zip'), false);
  assert.equal(isSameMachineVersion(
    'MiniCPM5-1B-ar-K0100-20261214.zip', 'MiniCPM5-1B-ar-K0100-20261220.zip'), true);
  // 已安装 version/latestVersion 是去 .zip 的文件名，也必须能识别同机器
  assert.equal(isSameMachineVersion(
    'MiniCPM5-1B-ar-K0100-20261214', 'MiniCPM5-1B-ar-K0100-20261220'), true);
  assert.equal(isSameMachineVersion(
    'MiniCPM5-1B-dspark-K0200-20261216.zip', 'MiniCPM5-1B-dspark-K0200-20261201.zip'), true);
  assert.equal(isSameMachineVersion('custom-model.zip', 'MiniCPM5-1B-dspark-K0200-20261216.zip'), false);
  assert.equal(isSameMachineVersion(
    'Qwen4-35B-A3B-K0100-20261226', 'Qwen4-35B-A3B-K0100-202612261638.zip'), true);
  assert.equal(isSameMachineVersion(
    'Qwen4-35B-A3B-K0100-202612261638.zip', 'MiniCPM5-1B-ar-K0100-20261214.zip'), true);
});

test('H0-08 非法命名/空列表回退稳定，不崩溃', () => {
  assert.equal(pickLatestFile([]), null);
  assert.equal(pickLatestFile([file('readme.txt', 1)]), null);
  const odd = [file('custom-model.zip', 10), file('ok-K0001-20260101.zip', 20)];
  const sorted = sortedInstallableFiles(odd);
  assert.equal(sorted[0].name, 'ok-K0001-20260101.zip');
  assert.equal(sorted[1].name, 'custom-model.zip');
  // 已知机器代号时，非法命名和其它机器的包都不能进入当前机器的候选
  assert.deepEqual(filesForMachine(odd, 'K0001').map((f) => f.name), ['ok-K0001-20260101.zip']);
  assert.deepEqual(filesForMachine(odd, 'K0200').map((f) => f.name), []);
  const info = parsePackageInfo('custom-model.zip');
  assert.equal(info.valid, false);
  assert.equal(info.machineCode, '');
  assert.equal(info.display, 'custom-model');
  assert.equal(stripZipSuffix('abc.ZIP'), 'abc');
  assert.equal(stripZipSuffix('abc'), 'abc');
});

test('H0-19 无模型时 Hero 选型：上次加载 > 本地 > 新安装，失败模型降级', () => {
  const candidates = [
    { id: 'new-community', source: 'community' },
    { id: 'local-47', source: 'local' },
    { id: 'old-community', source: 'community' }
  ];
  // 没有历史时本地模型优先于最新安装的社区模型
  assert.equal(pickReadyModelId(candidates, '', '', ''), 'local-47');
  // 上次成功加载优先（即使不是本地、也不是最新安装）
  assert.equal(pickReadyModelId(candidates, '', 'old-community', ''), 'old-community');
  // 上次加载的模型已不存在：回退本地
  assert.equal(pickReadyModelId(candidates, '', 'missing', ''), 'local-47');
  // 最近失败的模型不优先
  assert.equal(pickReadyModelId(candidates, '', 'new-community', 'new-community'), 'local-47');
  assert.equal(pickReadyModelId(candidates, '', 'old-community', 'old-community'), 'local-47');
  // 运行中的模型不进入待运行候选
  assert.equal(pickReadyModelId(candidates, 'local-47', 'local-47', ''), 'new-community');
  // 唯一候选恰好是失败模型时仍应展示，避免 Hero 空白
  assert.equal(pickReadyModelId([{ id: 'only', source: 'community' }], '', '', 'only'), 'only');
  // 空列表安全
  assert.equal(pickReadyModelId([], '', '', ''), '');
});

test('H0-20 精简版本标签去掉社区与机型，只保留日期', () => {
  // 合法版本：机型 K0100、变体 dspark 都不展示，只留日期
  assert.equal(versionLabelCompact('Qwen4-35B-A3B-K0100-202612261638.zip'), '2026-12-26');
  assert.equal(versionLabelCompact('MiniCPM5-1B-dspark-K0200-20261216.zip'), '2026-12-16');
  // 与完整标签对比：完整标签含机型
  assert.ok(versionLabel('Qwen4-35B-A3B-K0100-202612261638.zip').includes('K0100'));
  // 非法命名：回退去 .zip 文件名
  assert.equal(versionLabelCompact('weird-model.zip'), 'weird-model');
});

test('H0-21 边推理边加载槽位数解析：auto=0、on=144、off=256、显式覆盖校验', () => {
  assert.equal(DEFAULT_OFFLOAD_SLOTS, 144);
  assert.equal(resolveOffloadSlots('auto'), 0);
  assert.equal(resolveOffloadSlots(''), 0);
  assert.equal(resolveOffloadSlots('on'), 144);
  assert.equal(resolveOffloadSlots('ON'), 144);
  assert.equal(resolveOffloadSlots('offload'), 144);
  assert.equal(resolveOffloadSlots('off'), 256);
  assert.equal(resolveOffloadSlots('resident'), 256);
  assert.equal(resolveOffloadSlots('auto', 144), 144);
  assert.equal(resolveOffloadSlots('auto', 136), 136);
  assert.equal(resolveOffloadSlots('on', 256), 256);
  // 非法覆盖值回落到 mode
  assert.equal(resolveOffloadSlots('on', 64), 144);
  assert.equal(resolveOffloadSlots('auto', 999), 0);
});

console.log(`\nModelPolicy tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
