#!/usr/bin/env node
/*
 * PromptBuilder host 测试：覆盖 Qwen4 官方 4 档（xhigh / high / low / off）、
 * enable_thinking 冲突校验、preserve_thinking 与历史轮规范化，以及非 Qwen4 回归兼容。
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
const rawSource = readFileSync(join(root, 'entry/src/main/ets/service/PromptBuilder.ets'), 'utf8');
// Strip type-only import of ../model/Types before evaluating standalone on host Node
const cleaned = rawSource.replace(/^import\s+\{[^}]*\}\s+from\s+'[^']+';\s*$/m, '');
const js = stripTypeScriptTypes(cleaned, { mode: 'strip' });
const mod = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
const {
  SUPPORTED_REASONING_EFFORTS,
  DEFAULT_REASONING_EFFORT,
  IMAGE_PLACEHOLDER,
  normalizeThinkingControls,
  isQwen4PromptTarget,
  buildChatPrompt,
  trimHistory,
  hasPrefilledThink,
  normalizeMessageContent,
  extractMultimodalContent,
  buildMultimodalTextWithPlaceholders
} = mod;

let passed = 0, failed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log(`  PASS  ${name}`); }
  catch (err) { failed++; console.error(`  FAIL  ${name}`); console.error(`        ${String(err.message).split('\n')[0]}`); }
}

const qwen4Model = { name: 'Qwen4-35B-A3B', chatTemplate: '' };
const qwen3Model = { name: 'Qwen3-8B', chatTemplate: '<|im_start|>' };

console.log('PromptBuilder Qwen4 4-tier tests');

test('官方 4 档常量与默认档位', () => {
  assert.deepEqual(SUPPORTED_REASONING_EFFORTS, ['xhigh', 'high', 'low', 'off']);
  assert.equal(DEFAULT_REASONING_EFFORT, 'high');
  assert.equal(isQwen4PromptTarget(qwen4Model), true);
  assert.equal(isQwen4PromptTarget(qwen3Model), false);
});

test('normalizeThinkingControls 全组合与冲突报错', () => {
  assert.equal(normalizeThinkingControls(undefined, undefined), 'high');
  assert.equal(normalizeThinkingControls(undefined, 'xhigh'), 'xhigh');
  assert.equal(normalizeThinkingControls(undefined, 'high'), 'high');
  assert.equal(normalizeThinkingControls(undefined, 'low'), 'low');
  assert.equal(normalizeThinkingControls(undefined, 'off'), 'off');
  assert.equal(normalizeThinkingControls(false, undefined), 'off');
  assert.equal(normalizeThinkingControls(false, 'off'), 'off');
  assert.equal(normalizeThinkingControls(true, undefined), 'high');
  assert.equal(normalizeThinkingControls(true, 'low'), 'low');
  assert.equal(normalizeThinkingControls(true, 'high'), 'high');
  assert.equal(normalizeThinkingControls(true, 'xhigh'), 'xhigh');

  for (const effort of ['low', 'high', 'xhigh']) {
    assert.throws(() => normalizeThinkingControls(false, effort), /conflict thinking settings/);
  }
  assert.throws(() => normalizeThinkingControls(true, 'off'), /conflict thinking settings/);
  assert.throws(() => normalizeThinkingControls(undefined, 'medium'), /unsupported reasoning_effort/);
});

test('Qwen4 四档 prompt 严格对齐官方 encoding_qwen4.py', () => {
  for (const effort of ['xhigh', 'high', 'low']) {
    const out = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, { reasoningEffort: effort });
    assert.equal(
      out,
      `<|im_start|>system\nReasoning effort is set to ${effort}.<|im_end|>\n` +
      '<|im_start|>user\nhi<|im_end|>\n' +
      '<|im_start|>assistant\n<think>'
    );
  }
  const offOut = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, { reasoningEffort: 'off' });
  assert.equal(
    offOut,
    '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n' +
    '<|im_start|>user\nhi<|im_end|>\n' +
    '<|im_start|>assistant\n<think></think>'
  );
});

test('Qwen4 默认无参数走 high 档，且 preserveThinking=false 剥离旧思考', () => {
  const msgs = [
    { role: 'developer', content: 'Sys rules' },
    { role: 'user', content: 'q1' },
    { role: 'assistant', reasoningContent: '  thought 1  ', content: '  answer 1  ' },
    { role: 'user', content: 'q2' }
  ];
  const kept = buildChatPrompt(qwen4Model, msgs);
  assert.equal(
    kept,
    '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n' +
    '<|im_start|>system\nSys rules<|im_end|>\n' +
    '<|im_start|>user\nq1<|im_end|>\n' +
    '<|im_start|>assistant\n<think>thought 1</think>answer 1<|im_end|>\n' +
    '<|im_start|>user\nq2<|im_end|>\n' +
    '<|im_start|>assistant\n<think>'
  );

  const pruned = buildChatPrompt(qwen4Model, msgs, 0, { reasoningEffort: 'low', preserveThinking: false });
  assert.ok(pruned.includes('<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n'));
  assert.ok(pruned.includes('<|im_start|>assistant\n<think></think>answer 1<|im_end|>\n'));
});

test('非 Qwen4 模型不传 thinking 时保持原有 ChatML 行为不变', () => {
  const out = buildChatPrompt(qwen3Model, [{ role: 'user', content: 'hi' }]);
  assert.equal(out, '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n');
});

test('HAP-09：非 Qwen4 模型即使传 reasoning_effort/enable_thinking 也不被劫持进 Qwen4 模板', () => {
  const gemma4 = { name: 'Gemma-4-E2B', chatTemplate: '' };
  const minicpm5 = { name: 'MiniCPM5-2B', chatTemplate: '' };
  const deepseek = { name: 'DeepSeek-R1-Distill', chatTemplate: '' };
  assert.equal(isQwen4PromptTarget(gemma4, { reasoningEffort: 'low' }), false);
  assert.equal(isQwen4PromptTarget(minicpm5, { enableThinking: false }), false);
  assert.equal(isQwen4PromptTarget(deepseek, { reasoningEffort: 'high' }), false);

  const gOut = buildChatPrompt(gemma4, [{ role: 'user', content: 'hi' }], 0, { reasoningEffort: 'low' });
  assert.equal(gOut, '<bos><|turn>user\nhi<turn|>\n<|turn>model\n');
  const mOut = buildChatPrompt(minicpm5, [{ role: 'user', content: 'hi' }], 0, { enableThinking: false });
  assert.equal(mOut, '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n');
});

test('HAP-10：null 思维参数、null content/reasoning、OpenAI 数组 content 与未闭合历史 <think>', () => {
  assert.equal(normalizeThinkingControls(null, 'off'), 'off');
  assert.equal(normalizeThinkingControls(undefined, null), 'high');
  assert.equal(normalizeThinkingControls(null, null), 'high');
  assert.equal(normalizeThinkingControls(false, null), 'off');

  // preserve_thinking: null 默认 true
  const msgsPreserve = [
    { role: 'user', content: 'q1' },
    { role: 'assistant', reasoningContent: 'secret thought', content: 'ans1' },
    { role: 'user', content: 'q2' }
  ];
  const pNull = buildChatPrompt(qwen4Model, msgsPreserve, 0, { preserveThinking: null });
  assert.ok(pNull.includes('<think>secret thought</think>ans1'));

  // null content / null reasoning / array content parts / unclosed historical <think>
  const msgsEdge = [
    { role: 'user', content: [{ type: 'text', text: 'hello ' }, { type: 'text', text: 'world' }] },
    { role: 'assistant', content: null, reasoningContent: null },
    { role: 'user', content: 'q2' },
    { role: 'assistant', content: '<think>unclosed reasoning' },
    { role: 'user', content: 'q3' }
  ];
  const out = buildChatPrompt(qwen4Model, msgsEdge, 0, { reasoningEffort: null });
  assert.ok(out.includes('<|im_start|>user\nhello world<|im_end|>\n'));
  assert.ok(out.includes('<|im_start|>assistant\n<think></think><|im_end|>\n'));
  assert.ok(out.includes('<|im_start|>assistant\n<think>unclosed reasoning</think><|im_end|>\n'));
  assert.ok(!out.includes('<think></think><think>'));
  assert.ok(!out.includes('[object Object]'));
  assert.equal(normalizeMessageContent(null), '');
});

test('HAP-14：hasPrefilledThink 同时识别 Qwen4 <think> 与 DeepSeek <think>\\n', () => {
  const deepseek = { name: 'DeepSeek-R1-Distill', chatTemplate: '' };
  const dsPrompt = buildChatPrompt(deepseek, [{ role: 'user', content: 'hi' }]);
  assert.ok(dsPrompt.endsWith('<think>\n'));
  assert.equal(hasPrefilledThink(dsPrompt), true);

  const q4Prompt = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }]);
  assert.equal(hasPrefilledThink(q4Prompt), true);

  const q4Off = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, { reasoningEffort: 'off' });
  assert.equal(hasPrefilledThink(q4Off), false);
});

test('HAP-15：trimHistory 保留开头 system/developer 且不以孤儿 assistant 开头', () => {
  const msgs = [
    { role: 'system', content: 'You are helpful.' },
    { role: 'user', content: 'u1' },
    { role: 'assistant', content: 'a1' },
    { role: 'user', content: 'u2' },
    { role: 'assistant', content: 'a2' },
    { role: 'user', content: 'u3' },
    { role: 'assistant', content: 'a3' },
    { role: 'user', content: 'u4' }
  ];
  // max = 5: keeps system + 4 tail -> indices [4..7] starts with a2 (orphan) -> drops a2 -> [sys, u3, a3, u4]
  const trimmed = trimHistory(msgs, 5);
  assert.equal(trimmed[0].role, 'system');
  assert.equal(trimmed[0].content, 'You are helpful.');
  assert.equal(trimmed[1].role, 'user');
  assert.equal(trimmed[1].content, 'u3');
  assert.equal(trimmed[trimmed.length - 1].content, 'u4');

  // No system message, even cut landing on orphan assistant
  const noSys = msgs.slice(1); // [u1, a1, u2, a2, u3, a3, u4] (len 7)
  const trimmedNoSys = trimHistory(noSys, 6); // slice from 1 lands on a1 -> drops a1 -> starts at u2
  assert.equal(trimmedNoSys[0].role, 'user');
  assert.equal(trimmedNoSys[0].content, 'u2');
});

test('Qwen4 多轮 KV 保活切档（baseReasoningEffort 永不在 Pos-0 写 off）', () => {
  const t1 = buildChatPrompt(qwen4Model, [{ role: 'user', content: '2+3?' }], 0, {
    reasoningEffort: 'off',
    baseReasoningEffort: 'off'
  });
  assert.equal(
    t1,
    '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n' +
    '<|im_start|>user\n2+3?<|im_end|>\n' +
    '<|im_start|>assistant\n<think></think>'
  );
  const t2 = buildChatPrompt(
    qwen4Model,
    [
      { role: 'user', content: '2+3?' },
      { role: 'assistant', content: '5' },
      { role: 'user', content: 'Solve CRT' }
    ],
    0,
    { reasoningEffort: 'high', baseReasoningEffort: 'high' }
  );
  assert.ok(t2.startsWith(t1 + '5<|im_end|>\n'));
  assert.ok(t2.endsWith('<|im_start|>assistant\n<think>'));

  const t3 = buildChatPrompt(
    qwen4Model,
    [
      { role: 'user', content: '2+3?' },
      { role: 'assistant', content: '5' },
      { role: 'user', content: 'Prove theorem' }
    ],
    0,
    { reasoningEffort: 'xhigh', baseReasoningEffort: 'high' }
  );
  assert.ok(t3.startsWith(t1 + '5<|im_end|>\n'));
  assert.ok(t3.endsWith('<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>assistant\n<think>'));
});

test('Qwen4 tools / tool_choice / assistant.toolCalls / role:tool 渲染', () => {
  const tools = [{
    type: 'function',
    function: {
      name: 'read_skill',
      description: 'Read skill doc',
      parameters: { type: 'object', properties: { skill_name: { type: 'string' } } }
    }
  }];
  const p = buildChatPrompt(
    qwen4Model,
    [
      { role: 'user', content: 'use triage' },
      {
        role: 'assistant',
        reasoningContent: 'load skill',
        content: '',
        toolCalls: [{ function: { name: 'read_skill', arguments: '{"skill_name":"triage"}' } }]
      },
      { role: 'tool', content: '# Skill: triage' }
    ],
    0,
    { reasoningEffort: 'low' },
    tools,
    'required'
  );
  assert.ok(p.includes('<tools>\n'));
  assert.ok(p.includes('You MUST call at least one of the provided functions.'));
  assert.ok(p.includes('<tool_call>\n<function=read_skill>\n<parameter=skill_name>\ntriage\n</parameter>\n</function>\n</tool_call>'));
  assert.ok(p.includes('<|im_start|>tool\n# Skill: triage\n<|im_end|>\n'));

  const pNone = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, { reasoningEffort: 'low' }, tools, 'none');
  assert.ok(!pNone.includes('<tools>'));
});

test('Qwen4 多模态 prompt 构造：单图、多图交错 content-parts 与 <image> 归一为 [[image]]', () => {
  assert.equal(IMAGE_PLACEHOLDER, '[[image]]');
  // 1) Chat UI 风格：text + images 数组
  const single = buildChatPrompt(
    qwen4Model,
    [{ role: 'user', content: '图里有什么？', images: ['/cache/a.png'] }],
    0,
    { reasoningEffort: 'off' }
  );
  assert.equal(
    single,
    '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n' +
    '<|im_start|>user\n[[image]]图里有什么？<|im_end|>\n' +
    '<|im_start|>assistant\n<think></think>'
  );

  // 2) OpenAI content-parts 数组直接解析（多图交错保留原位置）
  const parsed = extractMultimodalContent([
    { type: 'text', text: '比较 ' },
    { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
    { type: 'text', text: ' 和 ' },
    { type: 'image_url', image_url: { url: 'file:///tmp/b.jpg' } },
    { type: 'text', text: ' 的区别' }
  ]);
  assert.equal(parsed.text, '比较 [[image]] 和 [[image]] 的区别');
  assert.deepEqual(parsed.images, ['data:image/png;base64,AAAA', 'file:///tmp/b.jpg']);

  const interleaved = buildChatPrompt(
    qwen4Model,
    [{ role: 'user', content: parsed.text, images: parsed.images }],
    0,
    { reasoningEffort: 'low' }
  );
  assert.ok(interleaved.includes('<|im_start|>user\n比较 [[image]] 和 [[image]] 的区别<|im_end|>\n'));

  // 3) 兼容手动 <image> 占位符归一为 [[image]]
  assert.equal(
    buildMultimodalTextWithPlaceholders('看<image>与<image>', ['/a.png', '/b.png']),
    '看[[image]]与[[image]]'
  );
});

// prefix cache：工具清单在不同请求间的顺序/键序抖动必须被归一，否则 prompt 前缀失配清账
test('tools serialization is stable across array order and key order', () => {
  const toolSearch = {
    type: 'function',
    function: {
      name: 'search',
      description: 'Search the web',
      parameters: {
        type: 'object',
        properties: { query: { type: 'string' }, limit: { type: 'integer' } },
        required: ['query']
      }
    }
  };
  const toolCalc = {
    type: 'function',
    function: {
      name: 'calculator',
      description: 'Do math',
      parameters: {
        type: 'object',
        properties: { expr: { type: 'string' } },
        required: ['expr']
      }
    }
  };
  // 键顺序被打乱的版本（语义完全相同）
  const toolCalcShuffled = {
    function: {
      parameters: {
        required: ['expr'],
        properties: { expr: { type: 'string' } },
        type: 'object'
      },
      description: 'Do math',
      name: 'calculator'
    },
    type: 'function'
  };
  const toolSearchShuffled = {
    function: {
      parameters: {
        required: ['query'],
        properties: { limit: { type: 'integer' }, query: { type: 'string' } },
        type: 'object'
      },
      description: 'Search the web',
      name: 'search'
    },
    type: 'function'
  };

  const base = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, undefined,
    [toolSearch, toolCalc]);
  const reordered = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, undefined,
    [toolCalc, toolSearch]);
  const shuffledKeys = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, undefined,
    [toolSearchShuffled, toolCalcShuffled]);
  assert.equal(reordered, base, '工具数组顺序不应改变 prompt');
  assert.equal(shuffledKeys, base, '对象键顺序不应改变 prompt');

  // 稳定序列化不应丢字段：description / required / properties 都在
  assert.ok(base.includes('Search the web'));
  assert.ok(base.includes('"required":["query"]'));
  assert.ok(base.includes('"limit":{"type":"integer"}'));

  // tool_choice 尾部指令仍生效
  const forced = buildChatPrompt(qwen4Model, [{ role: 'user', content: 'hi' }], 0, undefined,
    [toolSearch, toolCalc], { type: 'function', function: { name: 'search' } });
  assert.ok(forced.includes("You MUST call the function 'search'."));
});

console.log(`\nPromptBuilder tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
