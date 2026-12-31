#!/usr/bin/env node
/*
 * H0-13/14：ErrorCatalog 人话错误与 Format 数字格式（纯逻辑 host 测试）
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
async function load(rel) {
  const source = readFileSync(join(root, rel), 'utf8');
  // ErrorCatalog 使用 enum，Node 24 的 transform 模式可处理；纯逻辑文件仍可保持源码直读
  const js = stripTypeScriptTypes(source, { mode: 'transform' });
  return import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
}
const errMod = await load('entry/src/main/ets/service/ErrorCatalog.ets');
const fmt = await load('entry/src/main/ets/model/Format.ets');
const { explainError, SCENE_LOAD, SCENE_CHAT, SCENE_DOWNLOAD, SCENE_COMMUNITY, SCENE_WORKBUDDY, ErrorKind } = errMod;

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

console.log('ErrorCatalog & Format tests');

test('加载失败：MiniCPM5 特殊共享权值 → 当前系统版本暂不支持', () => {
  const raw = 'LoadPrivateWeight(606): not support special share weight file for loading private weight now';
  const e = explainError(raw, SCENE_LOAD);
  assert.equal(e.title, '当前系统版本暂不支持这个模型');
  assert.equal(e.kind, ErrorKind.MODEL_INCOMPATIBLE);
  assert.ok(e.advice.includes('系统运行时'));
  assert.equal(e.technical, raw);
  assert.equal(e.retryable, false);
});

test('加载失败：平台/extension config → 与当前设备不兼容', () => {
  const raw = 'CheckPlatformInfo: platform = 10 now form = 16; hiai foundation not support extension config; OH_NNCompilation_Build failed';
  const e = explainError(raw, SCENE_LOAD);
  assert.equal(e.title, '这个模型与当前设备不兼容');
  assert.equal(e.kind, ErrorKind.MODEL_INCOMPATIBLE);
  assert.ok(e.advice.includes('芯片平台'));
});

test('加载失败：单独 ExecutorCreate failed → 暂时无法运行（兼容性）', () => {
  const e = explainError('ExecutorCreate failed, status=1', SCENE_LOAD);
  assert.equal(e.title, '这个模型暂时无法运行');
  assert.equal(e.kind, ErrorKind.MODEL_INCOMPATIBLE);
  assert.equal(e.retryable, false);
});

test('加载失败：OOM / 缺文件 / 通用', () => {
  assert.equal(explainError('out of memory while loading', SCENE_LOAD).title, '设备内存不足');
  assert.equal(explainError('产物不完整，缺少：meta json', SCENE_LOAD).title, '模型文件不完整');
  const e = explainError('unknown engine failure', SCENE_LOAD);
  assert.equal(e.title, '模型加载失败');
  assert.equal(e.retryable, true);
});

test('取消不显示错误', () => {
  for (const raw of ['canceled', 'CANcel error status=5', '已取消']) {
    const e = explainError(raw, SCENE_CHAT);
    assert.equal(e.kind, ErrorKind.CANCELED);
    assert.equal(e.title, '已取消');
  }
});

test('对话：未加载模型 / OOM / 通用', () => {
  assert.equal(explainError('未加载模型', SCENE_CHAT).title, '还没有可用的模型');
  assert.equal(explainError('out of memory', SCENE_CHAT).title, '设备内存不足');
  assert.equal(explainError('unexpected failure', SCENE_CHAT).title, '生成失败');
});

test('下载：字节不完整 / 空间不足 / 网络 / 解压 / 忙', () => {
  assert.equal(explainError('下载文件不完整（已下载 1.0 GB / 共 2.0 GB）', SCENE_DOWNLOAD).title, '下载没有完成');
  assert.equal(explainError('存储空间不足：安装该模型需约 5 GB', SCENE_DOWNLOAD).title, '存储空间不足');
  assert.equal(explainError('下载失败：HTTP 500', SCENE_DOWNLOAD).title, '网络连接失败');
  assert.equal(explainError('安装包内容不完整或格式暂不支持（缺少 meta）', SCENE_DOWNLOAD).title, '模型安装包无法使用');
  const busy = explainError('更新中止：模型正在处理请求，请稍后再更新', SCENE_DOWNLOAD);
  assert.equal(busy.title, '模型正在处理请求');
  assert.equal(busy.advice.includes('当前模型'), true);
});

test('社区 / WorkBuddy 错误 → 人话', () => {
  assert.equal(explainError('HTTP 502', SCENE_COMMUNITY).title, '无法连接模型社区');
  assert.equal(explainError('WorkBuddy 现有配置无法解析，未写入', SCENE_WORKBUDDY).title, 'WorkBuddy 配置无法读取');
  assert.equal(explainError('NO_PERMISSION', SCENE_WORKBUDDY).title, '没有获得文件访问授权');
  assert.equal(explainError('写入后回读校验未通过', SCENE_WORKBUDDY).title, '写入 WorkBuddy 后校验失败');
  assert.equal(explainError('some other error', SCENE_WORKBUDDY).title, '接入 WorkBuddy 失败');
});

test('未知错误兜底且不泄露空技术信息', () => {
  const e = explainError('', 'general');
  assert.equal(e.title, '操作失败');
  assert.ok(e.technical.length > 0);
});

test('Format：字节/精确字节/百分比/速度/ETA', () => {
  assert.equal(fmt.formatBytes(0), '0 B');
  assert.equal(fmt.formatBytes(2177992596), '2.0 GB');
  assert.equal(fmt.formatBytesPrecise(2177992596), '2.03 GB');
  assert.equal(fmt.formatBytesPrecise(1875218866), '1.75 GB');
  assert.equal(fmt.formatPercent(0, 100), '0%');
  assert.equal(fmt.formatPercent(999, 1000), '99%');
  assert.equal(fmt.formatPercent(1000, 1000), '100%');
  assert.equal(fmt.formatPercent(2440, 1000), '100%');
  assert.equal(fmt.formatPercent(-10, 1000), '0%');
  assert.equal(fmt.formatSpeed(0), '');
  assert.equal(fmt.formatSpeed(12.3 * 1024 * 1024), '12.3 MB/s');
  assert.equal(fmt.formatEta(0), '即将完成');
  assert.equal(fmt.formatEta(45), '45 秒');
  assert.equal(fmt.formatEta(125), '2 分 5 秒');
});

test('Format：耗时/TPS/日期', () => {
  assert.equal(fmt.formatDuration(900), '900 ms');
  assert.equal(fmt.formatDuration(5900), '5.9 s');
  assert.equal(fmt.formatDuration(65000), '1m 05s');
  assert.equal(fmt.formatTps(12.34), '12.3');
  assert.equal(fmt.formatTps(0), '—');
  assert.equal(fmt.formatTps(NaN), '—');
  assert.equal(fmt.formatTps(-1), '—');
  assert.equal(fmt.formatDateTime(new Date(2026, 11, 17, 9, 5).getTime()), '2026-12-17 09:05');
  assert.equal(fmt.formatShortDateTime(new Date(2026, 11, 17, 9, 5).getTime()), '12-17 09:05');
  assert.equal(fmt.formatDateOnly('2025-09-23 16:14:39'), '2025-09-23');
  assert.equal(fmt.formatDateOnly('bad'), 'bad');
});

test('Format：进度明细组合与降级', () => {
  const detail = fmt.formatProgressDetail(1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024, 1024 * 1024 * 1024, true);
  assert.ok(detail.includes('50%'));
  assert.ok(detail.includes('1.0 GB / 2.0 GB'));
  assert.ok(detail.includes('1.0 GB/s'));
  assert.ok(detail.includes('剩余约 1 秒'));
  assert.equal(fmt.formatProgressDetail(0, 0, 0, true), '');
});

console.log(`\nErrorCatalog & Format tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
