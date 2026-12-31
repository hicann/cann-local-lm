#!/usr/bin/env node
/*
 * 多模型纯逻辑 host 测试：
 *   - ModelPolicy.pickDefaultModelId / orderLoadedIds（默认模型选择与排序）
 *   - workbuddyEntryIdFor / isWorkbuddyManagedEntryId（多模型 WorkBuddy 条目 id）
 * 运行：node scripts/test-multi-model.mjs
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

async function loadEts(relPath) {
  const source = readFileSync(join(root, relPath), 'utf8');
  const js = stripTypeScriptTypes(source, { mode: 'strip' });
  return import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
}

const policy = await loadEts('entry/src/main/ets/model/ModelPolicy.ets');
const wbConfig = await loadEts('entry/src/main/ets/model/WorkbuddyConfig.ets');
const { pickDefaultModelId, orderLoadedIds } = policy;
const { workbuddyEntryIdFor, isWorkbuddyManagedEntryId } = wbConfig;
const MANAGED_ID = 'local-model-hub';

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

console.log('Multi-model logic tests');

test('默认模型选择：保留仍已加载的默认模型，否则回落到第一个已加载模型', () => {
  assert.equal(pickDefaultModelId([], ''), '');
  assert.equal(pickDefaultModelId([], 'a'), '');
  assert.equal(pickDefaultModelId(['a', 'b'], ''), 'a');
  assert.equal(pickDefaultModelId(['a', 'b'], 'b'), 'b');
  assert.equal(pickDefaultModelId(['a', 'b'], 'a'), 'a');
  // 默认模型已被停止/删除：回落到列表首个（调用方按默认优先顺序传入）
  assert.equal(pickDefaultModelId(['a', 'b'], 'missing'), 'a');
  assert.equal(pickDefaultModelId(['b'], 'a'), 'b');
});

test('已加载模型排序：默认模型在前，其余保持原顺序，不丢项/不重复', () => {
  assert.deepEqual(orderLoadedIds(['a', 'b', 'c'], 'b'), ['b', 'a', 'c']);
  assert.deepEqual(orderLoadedIds(['a', 'b', 'c'], 'a'), ['a', 'b', 'c']);
  assert.deepEqual(orderLoadedIds(['a', 'b', 'c'], 'c'), ['c', 'a', 'b']);
  // 默认不存在时保持原顺序
  assert.deepEqual(orderLoadedIds(['a', 'b'], 'missing'), ['a', 'b']);
  assert.deepEqual(orderLoadedIds(['a', 'b'], ''), ['a', 'b']);
  assert.deepEqual(orderLoadedIds([], 'a'), []);
  // 重复 id 不会因默认前置而复制
  assert.deepEqual(orderLoadedIds(['a', 'b'], 'a'), ['a', 'b']);
  const out = orderLoadedIds(['a', 'b', 'c'], 'b');
  assert.equal(out.length, 3);
  assert.equal(new Set(out).size, 3);
});

test('无模型 Hero 选型：多个失败模型都降级，唯一候选仍展示', () => {
  const candidates = [
    { id: 'failed-a', source: 'community' },
    { id: 'failed-b', source: 'community' },
    { id: 'local-ok', source: 'local' }
  ];
  // 失败列表里的模型都不优先；优先本地正常模型
  assert.equal(policy.pickReadyModelId(candidates, '', 'failed-a', 'failed-b', ['failed-a', 'failed-b']), 'local-ok');
  // 只有失败模型时仍返回一个候选，避免 Hero 空白
  const onlyFailed = [{ id: 'failed-a', source: 'community' }];
  assert.equal(policy.pickReadyModelId(onlyFailed, '', '', 'failed-a', ['failed-a']), 'failed-a');
  // 兼容旧调用（不传 failedIds 时行为不变）
  assert.equal(policy.pickReadyModelId(candidates, '', '', 'failed-a'), 'local-ok');
});

test('WorkBuddy 条目 id：直接使用模型名（清洗后），与 model 字段一致', () => {
  assert.equal(workbuddyEntryIdFor('Qwen4-35B-A3B'), 'Qwen4-35B-A3B');
  assert.equal(workbuddyEntryIdFor('minicpm-v4-7-1b'), 'minicpm-v4-7-1b');
  assert.equal(workbuddyEntryIdFor('a b/c'), 'a_b_c');
  assert.equal(workbuddyEntryIdFor(''), 'model');
  // 不再区分默认/非默认：同一模型名恒定得到同一 id
  assert.equal(workbuddyEntryIdFor('model-1'), workbuddyEntryIdFor('model-1'));
});

test('旧约定 id 判定（仅兼容历史配置）：`local-model-hub` 与前缀，不误伤相似 id', () => {
  assert.equal(isWorkbuddyManagedEntryId('local-model-hub', MANAGED_ID), true);
  assert.equal(isWorkbuddyManagedEntryId('local-model-hub-', MANAGED_ID), true);
  assert.equal(isWorkbuddyManagedEntryId('local-model-hub-abc', MANAGED_ID), true);
  assert.equal(isWorkbuddyManagedEntryId('local-model-hubx', MANAGED_ID), false);
  assert.equal(isWorkbuddyManagedEntryId('other-local-model-hub', MANAGED_ID), false);
  assert.equal(isWorkbuddyManagedEntryId('', MANAGED_ID), false);
});

test('多模型条目 id 两两不同且稳定（同输入重复计算结果一致）', () => {
  const modelIds = ['local-m1', 'm2', '社区模型', 'm2'];
  const unique = Array.from(new Set(modelIds));
  const ids = new Set();
  for (const id of unique) {
    const wbId = workbuddyEntryIdFor(id);
    assert.equal(ids.has(wbId), false, `duplicate wb id for ${id}`);
    ids.add(wbId);
    assert.equal(workbuddyEntryIdFor(id), wbId);
  }
  // 同一模型名重复计算仍落在同一 id（幂等）
  assert.equal(ids.has(workbuddyEntryIdFor(unique[0])), true);
});

console.log(`\nMulti-model logic tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
