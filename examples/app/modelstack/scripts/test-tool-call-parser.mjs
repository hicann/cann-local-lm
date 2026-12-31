#!/usr/bin/env node
/*
 * ToolCallParser host 测试：覆盖 Qwen4 XML、JSON 回退、多调用、schema 类型还原与流式分片边界。
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as nodeModule from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const { stripTypeScriptTypes } = nodeModule;
if (typeof stripTypeScriptTypes !== 'function') {
  console.error(`Error: requires Node.js >= 22.6.0, got ${process.version}`);
  process.exit(1);
}

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const raw = readFileSync(join(root, 'entry/src/main/ets/model/ToolCallParser.ets'), 'utf8');
const mod = await import(`data:text/javascript;base64,${Buffer.from(stripTypeScriptTypes(raw, { mode: 'strip' })).toString('base64')}`);
const { extractToolParamTypes, parseToolCalls } = mod;

let passed = 0, failed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log(`  PASS  ${name}`); }
  catch (err) { failed++; console.error(`  FAIL  ${name}`); console.error(`        ${err.message}`); }
}

console.log('ToolCallParser tests');

const tools = [
  {
    type: 'function',
    function: {
      name: 'calculate',
      parameters: {
        type: 'object',
        properties: {
          expression: { type: 'string' },
          precision: { type: 'integer' },
          strict: { type: 'boolean' }
        }
      }
    }
  }
];

test('Qwen4 XML 工具调用解析与 schema 类型还原', () => {
  const pmap = extractToolParamTypes(tools);
  const vis = 'Checking.\n<tool_call>\n<function=calculate>\n<parameter=expression>\n(100 - 84.5)\n</parameter>\n<parameter=precision>\n2\n</parameter>\n<parameter=strict>\ntrue\n</parameter>\n</function>\n</tool_call>';
  const view = parseToolCalls(vis, 'call_1', true, pmap);
  assert.equal(view.content.trim(), 'Checking.');
  assert.equal(view.toolCalls.length, 1);
  assert.equal(view.toolCalls[0].id, 'call_1_0');
  assert.equal(view.toolCalls[0].function.name, 'calculate');
  assert.deepEqual(JSON.parse(view.toolCalls[0].function.arguments), {
    expression: '(100 - 84.5)',
    precision: 2,
    strict: true
  });
});

test('JSON 回退与多工具并行调用解析', () => {
  const vis = '<tool_call>\n{"name":"read_skill","arguments":{"skill_name":"triage"}}\n</tool_call>\n' +
    '<tool_call>\n<function=get_time></function>\n</tool_call>';
  const view = parseToolCalls(vis, 'call_m', true);
  assert.equal(view.content.trim(), '');
  assert.equal(view.toolCalls.length, 2);
  assert.equal(view.toolCalls[0].function.name, 'read_skill');
  assert.equal(view.toolCalls[1].function.name, 'get_time');
  assert.equal(view.toolCalls[1].function.arguments, '{}');
});

test('流式逐字符分片：不泄露 <tool_call> 前缀，普通 < 文本在完成态完整冲刷', () => {
  const pmap = extractToolParamTypes(tools);
  const full = 'Wait <tool_call>\n<function=calculate>\n<parameter=expression>\n1+1\n</parameter>\n</function>\n</tool_call>';
  let acc = '';
  let emittedContent = '';
  let sentCalls = 0;
  for (let i = 0; i < full.length; i++) {
    acc += full[i];
    const v = parseToolCalls(acc, 'call_s', false, pmap);
    if (v.content.length > emittedContent.length) {
      emittedContent += v.content.substring(emittedContent.length);
    }
    assert.ok(!emittedContent.includes('<tool_call>'));
    assert.ok(!emittedContent.includes('<function='));
    if (v.toolCalls.length > sentCalls) {
      sentCalls = v.toolCalls.length;
    }
  }
  const fin = parseToolCalls(acc, 'call_s', true, pmap);
  assert.equal(emittedContent.trim(), 'Wait');
  assert.equal(fin.toolCalls.length, 1);
  assert.equal(sentCalls, 1);

  const mathText = 'a < b and x <';
  const mid = parseToolCalls(mathText, 'call_x', false);
  assert.equal(mid.content, 'a < b and x ');
  const end = parseToolCalls(mathText, 'call_x', true);
  assert.equal(end.content, mathText);
  assert.equal(end.toolCalls.length, 0);
});

console.log(`ToolCallParser summary: ${passed} passed, ${failed} failed`);
if (failed > 0) process.exit(1);
