#!/usr/bin/env node
/*
 * H0-09~12：WorkBuddy models.json 纯逻辑 host 测试（不依赖真机 / 构建 / 系统授权）
 * 覆盖：对象/数组两种形态、未知字段保留、同 id 替换、解析失败不覆盖、stale 判定、回读。
 * 运行：sh scripts/test-workbuddy-config.sh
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

const projectRoot = join(dirname(fileURLToPath(import.meta.url)), '..');
const sourcePath = join(projectRoot, 'entry/src/main/ets/model/WorkbuddyConfig.ets');
const source = readFileSync(sourcePath, 'utf8');
const js = stripTypeScriptTypes(source, { mode: 'strip' });
const config = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
const { mergeModelEntry, findModelEntry, isModelEntryStale, staleReasonCode } = config;
const { isManagedModelEntryId, isManagedModelEntry, findManagedModelEntries, mergeModelEntries, compareManagedEntries } = config;
const { workbuddyEntryIdFor, sanitizeEntryKey } = config;

const ENTRY_ID = 'minicpm-v4-7-1b';
const VENDOR = 'infiniLLM推理器';
const BASE_URL = 'http://127.0.0.1:11436/v1';
const MARKERS = {
  keyPrefix: 'sk-ms-',
  localUrlPrefix: 'http://127.0.0.1:',
  appVendor: 'infiniLLM推理器',
  legacyId: 'local-model-hub'
};
const entry = {
  id: ENTRY_ID,
  name: 'minicpm-v4-7-1b',
  vendor: VENDOR,
  url: BASE_URL,
  apiKey: 'sk-ms-test',
  model: 'minicpm-v4-7-1b',
  useCustomProtocol: false,
  supportsToolCall: false,
  supportsImages: false,
  supportsReasoning: false
};
const other = { id: 'other-model', name: 'Other', url: 'http://example.invalid/v1', apiKey: 'k', model: 'm' };
const SECOND_ID = 'qwen3-32b';
const secondEntry = { ...entry, id: SECOND_ID, name: 'qwen3-32b', model: 'qwen3-32b' };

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

console.log(`WorkBuddy config tests :: ${sourcePath}`);

test('空文件 → 对象形态，仅写入本应用条目', () => {
  const res = mergeModelEntry('', ENTRY_ID, entry);
  assert.equal(res.ok, true);
  assert.equal(res.code, 'OK');
  const parsed = JSON.parse(res.text);
  assert.equal(Array.isArray(parsed), false);
  assert.equal(parsed.models.length, 1);
  assert.equal(parsed.models[0].id, ENTRY_ID);
  assert.equal(parsed.models[0].vendor, VENDOR);
  assert.equal(parsed.models[0].url, BASE_URL);
});

test('对象形态：保留未知顶层键与其它模型条目，同 id 替换（旧品牌条目迁移）', () => {
  const oldEntry = { ...entry, id: ENTRY_ID, name: '本地模型管家 · old-model', vendor: '本地模型管家', url: 'http://127.0.0.1:11435/v1', model: 'old-model' };
  const input = JSON.stringify({ models: [oldEntry, other], availableModels: ['x'], extra: { keep: true } }, null, 2);
  const res = mergeModelEntry(input, ENTRY_ID, entry);
  assert.equal(res.ok, true);
  const parsed = JSON.parse(res.text);
  assert.equal(parsed.models.length, 2);
  const migrated = parsed.models.find((m) => m.id === ENTRY_ID);
  assert.ok(migrated, 'merged entry must exist');
  assert.equal(migrated.name, 'minicpm-v4-7-1b');
  assert.equal(migrated.vendor, VENDOR);
  assert.equal(migrated.url, BASE_URL);
  assert.deepEqual(parsed.models.find((m) => m.id === 'other-model'), other);
  assert.deepEqual(parsed.availableModels, ['x']);
  assert.deepEqual(parsed.extra, { keep: true });
  assert.equal(JSON.stringify(parsed).includes('本地模型管家'), false);
});

test('数组形态：保持数组，保留其它条目', () => {
  const input = JSON.stringify([other]);
  const res = mergeModelEntry(input, ENTRY_ID, entry);
  assert.equal(res.ok, true);
  const parsed = JSON.parse(res.text);
  assert.equal(Array.isArray(parsed), true);
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].id, 'other-model');
  assert.equal(parsed[1].id, ENTRY_ID);
});

test('重复合并不追加条目（幂等）', () => {
  const first = mergeModelEntry('', ENTRY_ID, entry);
  const second = mergeModelEntry(first.text, ENTRY_ID, { ...entry, model: 'new-model' });
  const parsed = JSON.parse(second.text);
  assert.equal(parsed.models.length, 1);
  assert.equal(parsed.models[0].model, 'new-model');
});

test('解析失败 → PARSE_FAILED，不返回可写文本', () => {
  for (const bad of ['{ not json', '[1,2,', 'null', '"text"', '42']) {
    const res = mergeModelEntry(bad, ENTRY_ID, entry);
    assert.equal(res.ok, false, `should reject: ${bad}`);
    assert.equal(res.code, 'PARSE_FAILED');
    assert.equal(res.text, '');
  }
});

test('models 非数组 → 拒绝写入', () => {
  const res = mergeModelEntry(JSON.stringify({ models: { id: 'x' } }), ENTRY_ID, entry);
  assert.equal(res.ok, false);
  assert.equal(res.code, 'PARSE_FAILED');
  assert.equal(res.text, '');
});

test('findModelEntry：对象/数组形态与未找到', () => {
  const obj = mergeModelEntry(JSON.stringify({ models: [other] }), ENTRY_ID, entry);
  const found1 = findModelEntry(obj.text, ENTRY_ID);
  assert.ok(found1);
  assert.equal(found1.vendor, VENDOR);
  const arr = mergeModelEntry(JSON.stringify([other]), ENTRY_ID, entry);
  const found2 = findModelEntry(arr.text, ENTRY_ID);
  assert.ok(found2);
  assert.equal(found2.url, BASE_URL);
  assert.equal(findModelEntry(arr.text, 'missing-id'), null);
  assert.equal(findModelEntry('', ENTRY_ID), null);
  assert.equal(findModelEntry('{bad', ENTRY_ID), null);
});

test('isModelEntryStale：一致 / 模型变化 / url 变化 / Key 变化 / 旧条目缺 url', () => {
  assert.equal(isModelEntryStale(entry, entry.model, BASE_URL, entry.apiKey), false);
  assert.equal(isModelEntryStale(entry, 'other-model', BASE_URL, entry.apiKey), true);
  assert.equal(isModelEntryStale(entry, entry.model, 'http://127.0.0.1:11437/v1', entry.apiKey), true);
  assert.equal(isModelEntryStale(entry, entry.model, BASE_URL, 'sk-ms-new'), true);
  // API Key 为空时不做 Key 比较（兼容旧调用）
  assert.equal(isModelEntryStale(entry, entry.model, BASE_URL, ''), false);
  const legacy = { ...entry };
  delete legacy.url;
  assert.equal(isModelEntryStale(legacy, entry.model, BASE_URL, entry.apiKey), true);
});

test('显示名 / vendor 变化也会命中需更新（不比较已移除的 api 字段）', () => {
  const expectedName = entry.model;
  assert.equal(staleReasonCode(entry, entry.model, BASE_URL, entry.apiKey,
    expectedName, VENDOR), 'none');
  const oldBrand = { ...entry, name: '星枢 · minicpm-v4-7-1b', vendor: '星枢' };
  assert.equal(staleReasonCode(oldBrand, entry.model, BASE_URL, entry.apiKey,
    expectedName, VENDOR), 'name');
  assert.equal(staleReasonCode({ ...entry, name: '别的名字' }, entry.model, BASE_URL,
    entry.apiKey, expectedName, VENDOR), 'name');
  assert.equal(staleReasonCode({ ...entry, vendor: 'OtherVendor' }, entry.model, BASE_URL,
    entry.apiKey, expectedName, VENDOR), 'name');
  assert.equal(staleReasonCode({ ...entry, api: 'openai-chat' }, entry.model, BASE_URL,
    entry.apiKey, expectedName, VENDOR), 'none');
  assert.equal(isModelEntryStale(oldBrand, entry.model, BASE_URL, entry.apiKey,
    expectedName, VENDOR), true);
  // 模型变化优先于名称变化，便于先提示「当前模型已更换」
  assert.equal(staleReasonCode(oldBrand, 'new-model', BASE_URL, entry.apiKey,
    expectedName, VENDOR), 'model');
});

test('往返：写入 → 查找字段完整（url/apiKey/model/vendor/id，无 api / endpoint）', () => {
  const res = mergeModelEntry('', ENTRY_ID, entry);
  const saved = findModelEntry(res.text, ENTRY_ID);
  assert.equal(saved.id, ENTRY_ID);
  assert.equal(saved.name, 'minicpm-v4-7-1b');
  assert.equal(saved.vendor, VENDOR);
  assert.equal('api' in saved, false);
  assert.equal(saved.url, BASE_URL);
  assert.equal('endpoint' in saved, false);
  assert.equal(saved.apiKey, 'sk-ms-test');
  assert.equal(saved.model, 'minicpm-v4-7-1b');
  assert.equal(saved.useCustomProtocol, false);
  assert.equal(saved.supportsToolCall, false);
  assert.equal(saved.supportsImages, false);
  assert.equal(saved.supportsReasoning, false);
  assert.equal('maxInputTokens' in saved, false);
  assert.equal('maxOutputTokens' in saved, false);
});

test('中文/特殊模型名与未知字段原样保留', () => {
  const weird = { ...entry, model: '模型-测试-v1', id: ENTRY_ID };
  const res = mergeModelEntry(JSON.stringify([{ ...other, customFlag: 'keep-me' }]), ENTRY_ID, weird);
  const parsed = JSON.parse(res.text);
  assert.equal(parsed[0].customFlag, 'keep-me');
  assert.equal(parsed[1].model, '模型-测试-v1');
});

test('isManagedModelEntryId：默认条目 / 前缀条目 / 非前缀 / 空 managedId', () => {
  assert.equal(isManagedModelEntryId('local-model-hub', 'local-model-hub'), true);
  assert.equal(isManagedModelEntryId('local-model-hub-abc', 'local-model-hub'), true);
  assert.equal(isManagedModelEntryId('local-model-hub-qwen3-32b', 'local-model-hub'), true);
  assert.equal(isManagedModelEntryId('local-model-hubx', 'local-model-hub'), false);
  assert.equal(isManagedModelEntryId('xlocal-model-hub', 'local-model-hub'), false);
  assert.equal(isManagedModelEntryId('other-model', 'local-model-hub'), false);
  assert.equal(isManagedModelEntryId('foo-bar', 'foo'), true);
  assert.equal(isManagedModelEntryId('foobar', 'foo'), false);
  // 空 managedId：不误伤非空 id，且不抛异常
  assert.equal(isManagedModelEntryId('local-model-hub', ''), false);
  assert.equal(isManagedModelEntryId('local-model-hub-abc', ''), false);
  assert.equal(isManagedModelEntryId('abc', ''), false);
});

test('mergeModelEntries：对象形态保留其它条目/顶层键，移除旧默认与前缀条目，按顺序追加', () => {
  const oldDefault = { ...entry, name: '旧默认条目', model: 'old-default' };
  const oldPrefixed = { ...entry, id: 'local-model-hub-old-model', name: '旧前缀条目', model: 'old-model' };
  const input = JSON.stringify({
    models: [oldDefault, other, oldPrefixed],
    availableModels: ['x'],
    extra: { keep: true }
  }, null, 2);
  const snapshot = JSON.stringify([entry, secondEntry]);
  const res = mergeModelEntries(input, [entry, secondEntry], MARKERS);
  assert.equal(res.ok, true);
  assert.equal(res.code, 'OK');
  assert.equal(res.message, '');
  const parsed = JSON.parse(res.text);
  assert.equal(Array.isArray(parsed), false);
  assert.equal(parsed.models.length, 3);
  assert.equal(parsed.models[0].id, 'other-model');
  assert.deepEqual(parsed.models[0], other);
  assert.deepEqual(parsed.models[1], entry);
  assert.deepEqual(parsed.models[2], secondEntry);
  assert.equal(parsed.models.some((m) => m.id === ENTRY_ID && m.model === 'old-default'), false);
  assert.equal(parsed.models.some((m) => m.id === 'local-model-hub-old-model'), false);
  assert.deepEqual(parsed.availableModels, ['x']);
  assert.deepEqual(parsed.extra, { keep: true });
  assert.equal(res.text.includes('旧默认条目'), false);
  assert.equal(res.text.includes('旧前缀条目'), false);
  // 不修改调用方传入的条目对象
  assert.equal(JSON.stringify([entry, secondEntry]), snapshot);
});

test('mergeModelEntries：entries 为空时只移除托管条目，其它条目与顶层键保留', () => {
  const input = JSON.stringify({
    models: [entry, other, { ...entry, id: 'local-model-hub-abc' }],
    availableModels: ['x']
  });
  const res = mergeModelEntries(input, [], MARKERS);
  assert.equal(res.ok, true);
  const parsed = JSON.parse(res.text);
  assert.deepEqual(parsed.models, [other]);
  assert.deepEqual(parsed.availableModels, ['x']);
});

test('mergeModelEntries：数组形态保持数组，按顺序追加并保留其它条目', () => {
  const input = JSON.stringify([
    { ...entry, id: 'local-model-hub-old', model: 'old' },
    other,
    { ...entry, id: 'local-model-hub-legacy', model: 'legacy' }
  ]);
  const res = mergeModelEntries(input, [secondEntry, entry], MARKERS);
  assert.equal(res.ok, true);
  const parsed = JSON.parse(res.text);
  assert.equal(Array.isArray(parsed), true);
  assert.equal(parsed.length, 3);
  assert.deepEqual(parsed.map((m) => m.id), ['other-model', SECOND_ID, ENTRY_ID]);
  assert.equal(parsed.some((m) => m.id === 'local-model-hub-old'), false);
  assert.equal(parsed.some((m) => m.id === 'local-model-hub-legacy'), false);
  // 数组形态下同样能找回托管条目
  const found = findManagedModelEntries(res.text, MARKERS);
  assert.deepEqual(found.map((m) => m.id), [SECOND_ID, ENTRY_ID]);
});

test('mergeModelEntries：重复合并幂等（文本不变）', () => {
  const first = mergeModelEntries(JSON.stringify({ models: [other] }), [entry, secondEntry], MARKERS);
  const second = mergeModelEntries(first.text, [entry, secondEntry], MARKERS);
  assert.equal(second.ok, true);
  assert.equal(second.text, first.text);
  const parsed = JSON.parse(second.text);
  assert.equal(parsed.models.length, 3);
  assert.deepEqual(parsed.models.map((m) => m.id), ['other-model', ENTRY_ID, SECOND_ID]);
});

test('mergeModelEntries：空文本生成对象形态并按顺序写入多个条目', () => {
  const res = mergeModelEntries('', [entry, secondEntry], MARKERS);
  assert.equal(res.ok, true);
  const parsed = JSON.parse(res.text);
  assert.equal(Array.isArray(parsed), false);
  assert.equal(parsed.models.length, 2);
  assert.deepEqual(parsed.models.map((m) => m.id), [ENTRY_ID, SECOND_ID]);
  assert.deepEqual(parsed.models[0], entry);
  assert.deepEqual(parsed.models[1], secondEntry);
});

test('mergeModelEntries：解析失败 / models 非数组 → PARSE_FAILED 且不返回可写文本', () => {
  for (const bad of ['{ not json', '[1,2,', 'null', '"text"', '42']) {
    const res = mergeModelEntries(bad, [entry, secondEntry], MARKERS);
    assert.equal(res.ok, false, `should reject: ${bad}`);
    assert.equal(res.code, 'PARSE_FAILED');
    assert.equal(res.text, '');
    assert.ok(res.message.length > 0);
  }
  const badModels = mergeModelEntries(JSON.stringify({ models: { id: 'x' } }), [entry], MARKERS);
  assert.equal(badModels.ok, false);
  assert.equal(badModels.code, 'PARSE_FAILED');
  assert.equal(badModels.text, '');
});

test('isManagedModelEntry：vendor「infiniLLM推理器」为主，兼容密钥+本机地址 / 旧 id 前缀，其它 Custom 不误伤', () => {
  assert.equal(isManagedModelEntry(entry, MARKERS), true);
  // 主判据：vendor 命中即托管，即使 model/id/密钥/地址都改了
  assert.equal(isManagedModelEntry({ ...entry, id: 'qwen4-35b-a3b', name: 'qwen4-35b-a3b',
    apiKey: 'other-key', url: 'http://example.invalid/v1' },
    { ...MARKERS, keyPrefix: '', localUrlPrefix: '', legacyId: '' }), true);
  // 兼容上一轮 vendor=Custom 条目（sk-ms- 密钥 + 本机地址）
  assert.equal(isManagedModelEntry({ ...entry, vendor: 'Custom' },
    { ...MARKERS, appVendor: '', legacyId: '' }), true);
  // 旧 id 前缀命中（历史配置兼容）
  assert.equal(isManagedModelEntry({ ...entry, id: 'local-model-hub-old' },
    { ...MARKERS, appVendor: '', keyPrefix: '', localUrlPrefix: '' }), true);
  // 其它厂商的 Custom 模型（vendor=Custom 且密钥/地址非本应用）不误伤
  assert.equal(isManagedModelEntry({ ...other, vendor: 'Custom' }, MARKERS), false);
  // 只关掉 vendor 判据时：只有密钥前缀但地址非本机、或只有本机地址但密钥非本应用，都不识别
  assert.equal(isManagedModelEntry({ ...entry, url: 'http://example.invalid/v1' },
    { ...MARKERS, appVendor: '', legacyId: '' }), false);
  assert.equal(isManagedModelEntry({ ...entry, apiKey: 'sk-other' },
    { ...MARKERS, appVendor: '', legacyId: '' }), false);
  assert.equal(isManagedModelEntry(other, MARKERS), false);
});

test('findManagedModelEntries：按 vendor「infiniLLM推理器」/ 密钥+本机地址 / 旧 id 前缀识别，解析失败返回 []', () => {
  const oldPrefix = { ...entry, id: 'local-model-hub-old-model', model: 'old-model', vendor: 'Custom',
    apiKey: 'k-other', url: 'http://example.invalid/v1' };
  const customCompat = { ...entry, id: 'qwen4-legacy-custom', model: 'qwen4-legacy-custom', vendor: 'Custom' };
  const lookalike = { ...other, id: 'local-model-hubx', model: 'lookalike', vendor: 'Custom' };
  const objectText = JSON.stringify({
    models: [other, entry, oldPrefix, lookalike, customCompat, secondEntry],
    availableModels: ['x']
  });
  const foundObj = findManagedModelEntries(objectText, MARKERS);
  assert.deepEqual(foundObj.map((m) => m.id), [ENTRY_ID, 'local-model-hub-old-model', 'qwen4-legacy-custom', SECOND_ID]);
  assert.equal(foundObj[0].model, entry.model);
  const arrayText = JSON.stringify([lookalike, secondEntry, other]);
  const foundArr = findManagedModelEntries(arrayText, MARKERS);
  assert.deepEqual(foundArr.map((m) => m.id), [SECOND_ID]);
  assert.equal(findManagedModelEntries('', MARKERS).length, 0);
  assert.equal(findManagedModelEntries('   ', MARKERS).length, 0);
  assert.equal(findManagedModelEntries('{bad', MARKERS).length, 0);
  assert.equal(findManagedModelEntries('null', MARKERS).length, 0);
  assert.equal(findManagedModelEntries('42', MARKERS).length, 0);
  assert.equal(findManagedModelEntries(JSON.stringify({ models: 'oops' }), MARKERS).length, 0);
});

test('workbuddyEntryIdFor：条目 id 就是清洗后的模型名，与 model 字段一致', () => {
  assert.equal(workbuddyEntryIdFor('Qwen4-35B-A3B'), 'Qwen4-35B-A3B');
  assert.equal(workbuddyEntryIdFor('minicpm-v4-7-1b'), 'minicpm-v4-7-1b');
  assert.equal(workbuddyEntryIdFor('a b/c'), 'a_b_c');
  assert.equal(workbuddyEntryIdFor('模型-测试'), '__-__');
  assert.equal(workbuddyEntryIdFor(''), 'model');
  assert.equal(sanitizeEntryKey('x.y_z-1'), 'x.y_z-1');
});

test('compareManagedEntries：完全一致 none，按 id 对应（顺序无关）', () => {
  const expected = [entry, secondEntry];
  assert.equal(compareManagedEntries([entry, secondEntry], expected), 'none');
  assert.equal(compareManagedEntries([secondEntry, entry], expected), 'none');
  assert.equal(compareManagedEntries([{ ...entry }, { ...secondEntry }], expected, entry.apiKey), 'none');
  assert.equal(compareManagedEntries([], []), 'none');
  // 不修改传入的期望条目
  assert.deepEqual(expected, [entry, secondEntry]);
});

test('compareManagedEntries：条目数量 / id / model 字段不一致 → model', () => {
  const expected = [entry, secondEntry];
  assert.equal(compareManagedEntries([entry], expected), 'model');
  assert.equal(compareManagedEntries([entry, secondEntry, other], expected), 'model');
  assert.equal(compareManagedEntries([entry, { ...secondEntry, id: 'local-model-hub-other' }], expected), 'model');
  assert.equal(compareManagedEntries([{ ...entry, id: 'other-model' }, secondEntry], expected), 'model');
  assert.equal(compareManagedEntries([entry, { ...secondEntry, model: 'other-model' }], expected), 'model');
  assert.equal(compareManagedEntries([{ ...entry, model: secondEntry.model }, secondEntry], expected), 'model');
  const noModel = { ...secondEntry };
  delete noModel.model;
  assert.equal(compareManagedEntries([entry, noModel], expected), 'model');
  assert.equal(compareManagedEntries([entry, { ...secondEntry, model: 123 }], expected), 'model');
  // 条目集合变化且 url 也变化 → 仍先报 model
  assert.equal(compareManagedEntries(
    [entry, secondEntry, { ...other, url: 'http://changed.invalid/v1' }], expected), 'model');
});

test('compareManagedEntries：url 变化 → url（不比较 endpoint / token 上限等已移除字段）', () => {
  const expected = [entry, secondEntry];
  assert.equal(compareManagedEntries(
    [entry, { ...secondEntry, url: 'http://127.0.0.1:19999/v1' }], expected), 'url');
  const noUrl = { ...entry };
  delete noUrl.url;
  assert.equal(compareManagedEntries([noUrl, secondEntry], expected), 'url');
  assert.equal(compareManagedEntries(
    [{ ...entry, endpoint: `${BASE_URL}/other`, maxInputTokens: 123 }, secondEntry], expected), 'none');
});

test('compareManagedEntries：apiKey 变化 → key，apiKey 传空时跳过', () => {
  const expected = [entry, secondEntry];
  const changed = [entry, { ...secondEntry, apiKey: 'sk-ms-new' }];
  assert.equal(compareManagedEntries(changed, expected, 'sk-ms-test'), 'key');
  assert.equal(compareManagedEntries(changed, expected, ''), 'none');
  assert.equal(compareManagedEntries(changed, expected), 'none');
  assert.equal(compareManagedEntries([entry, secondEntry], expected, 'sk-ms-test'), 'none');
});

test('compareManagedEntries：name / vendor 变化 → name', () => {
  const expected = [entry, secondEntry];
  assert.equal(compareManagedEntries([{ ...entry, name: '旧名字' }, secondEntry], expected), 'name');
  assert.equal(compareManagedEntries([entry, { ...secondEntry, name: '别的名字' }], expected), 'name');
  assert.equal(compareManagedEntries([entry, { ...secondEntry, vendor: '别的厂牌' }], expected), 'name');
});

test('compareManagedEntries：不比较已移除的 api / endpoint / token 上限字段', () => {
  const expected = [entry, secondEntry];
  assert.equal(compareManagedEntries([{ ...entry, api: 'openai-chat' }, secondEntry], expected), 'none');
  assert.equal(compareManagedEntries([{ ...entry, api: undefined, endpoint: `${BASE_URL}/other` }, secondEntry], expected), 'none');
  assert.equal(compareManagedEntries([{ ...entry, maxInputTokens: 261632 }, secondEntry], expected), 'none');
  assert.equal(compareManagedEntries([entry, secondEntry], expected), 'none');
});

test('compareManagedEntries：优先级 model > url > key > name', () => {
  const expected = [entry, secondEntry];
  const urlAndKey = [entry, { ...secondEntry, url: 'http://127.0.0.1:19999/v1', apiKey: 'sk-ms-new' }];
  assert.equal(compareManagedEntries(urlAndKey, expected, 'sk-ms-test'), 'url');
  const keyAndName = [entry, { ...secondEntry, apiKey: 'sk-ms-new', name: '别的名字' }];
  assert.equal(compareManagedEntries(keyAndName, expected, 'sk-ms-test'), 'key');
  const urlAndName = [entry, { ...secondEntry, url: 'http://127.0.0.1:19999/v1', name: '别的名字' }];
  assert.equal(compareManagedEntries(urlAndName, expected, 'sk-ms-test'), 'url');
  const modelAndUrl = [entry, {
    ...secondEntry,
    model: 'other-model',
    url: 'http://127.0.0.1:19999/v1',
    apiKey: 'sk-ms-new',
    name: '别的名字'
  }];
  assert.equal(compareManagedEntries(modelAndUrl, expected, 'sk-ms-test'), 'model');
  // 跨条目的优先级：第一条 name 变化、第二条 url 变化 → 先报 url
  const crossEntry = [{ ...entry, name: '旧名字' }, { ...secondEntry, url: 'http://127.0.0.1:19999/v1' }];
  assert.equal(compareManagedEntries(crossEntry, expected, 'sk-ms-test'), 'url');
  // 条目集合变化且条目字段也变化 → 先报 model
  const setAndFields = [
    { ...entry, apiKey: 'sk-ms-new', name: '旧名字' },
    { ...secondEntry, model: 'other-model' },
    other
  ];
  assert.equal(compareManagedEntries(setAndFields, expected, 'sk-ms-test'), 'model');
});

test('往返：mergeModelEntries 写入多条目 → findManagedModelEntries → compareManagedEntries 为 none', () => {
  const input = JSON.stringify({
    models: [
      other,
      { ...entry, model: 'old-default' },
      { ...entry, id: 'local-model-hub-legacy', model: 'legacy' }
    ],
    availableModels: ['x']
  });
  const merged = mergeModelEntries(input, [entry, secondEntry], MARKERS);
  assert.equal(merged.ok, true);
  const parsed = JSON.parse(merged.text);
  assert.equal(parsed.models.length, 3);
  const found = findManagedModelEntries(merged.text, MARKERS);
  assert.equal(found.length, 2);
  assert.equal(compareManagedEntries(found, [entry, secondEntry], entry.apiKey), 'none');
  assert.equal(mergeModelEntries(merged.text, [entry, secondEntry], MARKERS).text, merged.text);
});

console.log(`WorkBuddy config tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
