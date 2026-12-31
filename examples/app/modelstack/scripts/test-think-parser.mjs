#!/usr/bin/env node
/*
 * 思考段解析 host 测试：隐藏 <think>...</think>，流式不泄露半截标签，截断回退不空白。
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
const source = readFileSync(join(root, 'entry/src/main/ets/model/ThinkParser.ets'), 'utf8');
const js = stripTypeScriptTypes(source, { mode: 'strip' });
const mod = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
const { parseThinkStream, stripThinkBlocks, cleanFinalAnswer } = mod;

let passed = 0, failed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log(`  PASS  ${name}`); }
  catch (err) { failed++; console.error(`  FAIL  ${name}`); console.error(`        ${String(err.message).split('\n')[0]}`); }
}
console.log('ThinkParser tests');

test('普通回答原样展示', () => {
  const v = parseThinkStream('你好，我是本地模型。');
  assert.equal(v.thinking, false);
  assert.equal(v.text, '你好，我是本地模型。');
  assert.equal(v.started, true);
  assert.equal(cleanFinalAnswer('你好，我是本地模型。'), '你好，我是本地模型。');
});

test('流式思考段：不展示半截标签/推理内容', () => {
  for (const chunk of ['<', '<t', '<thi', '<think', '<think>', '<think>用户', '<think>用户让我介绍自己。']) {
    const v = parseThinkStream(chunk);
    assert.equal(v.thinking, true, `chunk=${chunk}`);
    assert.equal(v.text, '', `chunk=${chunk}`);
  }
});

test('思考结束：只展示 </think> 之后的回答，并去掉前导空白', () => {
  const raw = '<think>用户让我介绍自己。需要简洁。</think>\n\n我是 MiniCPM 系列模型。';
  const v = parseThinkStream(raw);
  assert.equal(v.thinking, false);
  assert.equal(v.text, '我是 MiniCPM 系列模型。');
  assert.equal(cleanFinalAnswer(raw), '我是 MiniCPM 系列模型。');
});

test('思考中截断（无闭合标签）：回退为去标记文本，不空白', () => {
  const raw = '<think>用户让我介绍自己，我先想一下';
  const v = parseThinkStream(raw);
  assert.equal(v.thinking, true);
  assert.equal(v.text, '');
  assert.equal(cleanFinalAnswer(raw), '用户让我介绍自己，我先想一下');
});

test('非思考模型以普通字符开头：立即展示', () => {
  const v = parseThinkStream('好的');
  assert.equal(v.thinking, false);
  assert.equal(v.text, '好的');
});

test('完整 think 块与孤立标记清理', () => {
  assert.equal(stripThinkBlocks('A<think>x</think>B'), 'AB');
  assert.equal(stripThinkBlocks('<think>a</think>答案<think>b</think>结束'), '答案结束');
  assert.equal(stripThinkBlocks('答案</think>继续'), '答案继续');
  assert.equal(stripThinkBlocks('纯文本'), '纯文本');
});

test('多段思考与前后空白', () => {
  const raw = '  <think>a</think>\n 答案  ';
  assert.equal(cleanFinalAnswer(raw), '答案');
  assert.equal(parseThinkStream(raw).text, '答案  ');
});


test('预填 <think>（Qwen4 自适应模式）：仅输出推理中隐藏，闭合后展示正文', () => {
  const inProgress = parseThinkStream('先算 1+1=2', true);
  assert.equal(inProgress.thinking, true);
  assert.equal(inProgress.text, '');
  assert.equal(cleanFinalAnswer('先算 1+1=2', true), '先算 1+1=2');

  const done = parseThinkStream('先算 1+1=2</think>答案是 2', true);
  assert.equal(done.thinking, false);
  assert.equal(done.text, '答案是 2');
  assert.equal(cleanFinalAnswer('先算 1+1=2</think>答案是 2', true), '答案是 2');

  const skipped = parseThinkStream('</think>好的', true);
  assert.equal(skipped.thinking, false);
  assert.equal(skipped.text, '好的');
});

test('HAP-11：正文代码块含 <think>demo</think> 时保留原文且流式单调不回缩', () => {
  const full = '<think>internal</think>\nHere is an example:\n```xml\n<think>demo</think>\n```\nDone.';
  let prevText = '';
  let prevReasoning = '';
  for (let i = 1; i <= full.length; i++) {
    const v = parseThinkStream(full.slice(0, i), false, false);
    assert.ok(v.text.startsWith(prevText), `text shrank at i=${i}: ${JSON.stringify(prevText)} -> ${JSON.stringify(v.text)}`);
    assert.ok(v.reasoning.startsWith(prevReasoning), `reasoning shrank at i=${i}`);
    prevText = v.text;
    prevReasoning = v.reasoning;
  }
  const done = parseThinkStream(full, false, true);
  assert.equal(done.reasoning, 'internal');
  assert.equal(done.text, 'Here is an example:\n```xml\n<think>demo</think>\n```\nDone.');

  // 非思考模型正文中出现 <think>demo</think> 同样单调且完整保留
  const plainFull = 'Here is an example:\n```xml\n<think>demo</think>\n```\nDone.';
  let prevPlain = '';
  for (let i = 1; i <= plainFull.length; i++) {
    const v = parseThinkStream(plainFull.slice(0, i), false, false);
    assert.ok(v.text.startsWith(prevPlain), `plain text shrank at i=${i}`);
    prevPlain = v.text;
  }
  assert.equal(parseThinkStream(plainFull, false, true).text, plainFull);
});

console.log(`\nThinkParser tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
