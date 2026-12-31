#!/usr/bin/env node
/*
 * H0-20：对话 Markdown / 代码高亮纯逻辑 host 测试
 * 覆盖：围栏代码块（闭合/未闭合/波浪线/语言标签）、段落/标题/列表/引用/分隔线、
 * 行内代码与粗体、HTML 仅作文本、语法 token 分类（关键字/类型/函数/字符串/注释/数字）、
 * 未知语言回退、空行处理、语言标签映射。
 * 运行：node scripts/test-markdown.mjs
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
const source = readFileSync(join(root, 'entry/src/main/ets/model/Markdown.ets'), 'utf8');
const js = stripTypeScriptTypes(source, { mode: 'strip' });
const md = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
const { parseMarkdown, parseInline, highlightCode, displayLanguage } = md;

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

console.log('Markdown tests');

test('围栏代码块：语言、代码体与闭合围栏不被吞进代码', () => {
  const blocks = parseMarkdown('回答：\n\n```cpp\nint main() { return 0; }\n```\n\n完成。');
  assert.equal(blocks.length, 3);
  assert.equal(blocks[0].type, 'paragraph');
  assert.equal(blocks[1].type, 'code');
  assert.equal(blocks[1].lang, 'cpp');
  assert.equal(blocks[1].code, 'int main() { return 0; }');
  assert.equal(blocks[2].text, '完成。');
});

test('未闭合围栏：按代码块处理到末尾，不裸露反引号、不抛异常', () => {
  const blocks = parseMarkdown('看这里：\n```python\nprint("hi")\nprint("still")');
  assert.equal(blocks.length, 2);
  assert.equal(blocks[1].type, 'code');
  assert.equal(blocks[1].lang, 'python');
  assert.equal(blocks[1].code, 'print("hi")\nprint("still")');
});

test('整段被 ```markdown 包裹时拆壳：内部代码块与说明仍按 Markdown 渲染', () => {
  const raw = '```markdown\n```python\ndef f():\n    return 1\n```\n\n### 说明\n- 甲\n```';
  const blocks = parseMarkdown(raw);
  assert.deepEqual(blocks.map((b) => b.type), ['code', 'heading', 'list']);
  assert.equal(blocks[0].lang, 'python');
  assert.equal(blocks[0].code, 'def f():\n    return 1');
  assert.equal(blocks[1].text, '说明');
  assert.equal(blocks[2].text, '甲');
});

test('普通代码块不会被误拆（语言不是 markdown）', () => {
  const blocks = parseMarkdown('```python\nprint("hi")\n```');
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].type, 'code');
  assert.equal(blocks[0].lang, 'python');
});

test('反引号围栏的 info 含反引号时不当作代码块（不吞后文）', () => {
  const blocks = parseMarkdown('```foo``` 是行内代码\n下一行');
  assert.equal(blocks.some((b) => b.type === 'code'), false);
  const text = blocks.map((b) => b.text || '').join('|');
  assert.ok(text.includes('下一行'));
});

test('4 空格缩进的反引号行不当作围栏（避免误开代码块）', () => {
  const blocks = parseMarkdown('    ```python\n    下一行');
  assert.equal(blocks.some((b) => b.type === 'code'), false);
});

test('空壳 ```markdown 不渲染成代码块，也不抛异常', () => {
  const blocks = parseMarkdown('```markdown\n```');
  assert.equal(blocks.some((b) => b.type === 'code'), false);
});

test('无语言外层围栏包裹 Markdown（内部含嵌套围栏）时拆壳', () => {
  const blocks = parseMarkdown('```\n# 标题\n\n```python\nprint(1)\n```\n```');
  assert.deepEqual(blocks.map((b) => b.type), ['heading', 'code']);
  assert.equal(blocks[1].lang, 'python');
});

test('无语言代码块以 # 注释开头但无嵌套围栏时保持代码块', () => {
  const blocks = parseMarkdown('```\n# 注释\nx = 1\n```');
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].type, 'code');
  assert.equal(blocks[0].lang, '');
  assert.ok(blocks[0].code.includes('x = 1'));
});

test('流式拆壳：逐字符前缀中不出现整段的 markdown 代码块（无跳变回归）', () => {
  const raw = '```markdown\n```python\ndef f():\n    return 1\n```\n\n### 说明\n- 甲\n```';
  for (let i = 1; i <= raw.length; i++) {
    const blocks = parseMarkdown(raw.slice(0, i));
    const hasMarkdownCode = blocks.some((b) => b.type === 'code' && b.lang.toLowerCase() === 'markdown');
    assert.equal(hasMarkdownCode, false, `prefix ${i}: ${JSON.stringify(blocks)}`);
  }
  const final = parseMarkdown(raw);
  assert.deepEqual(final.map((b) => b.type), ['code', 'heading', 'list']);
});

test('未闭合的外层 markdown 围栏也按 Markdown 排版（流式进行中）', () => {
  const raw = '```markdown\n### 标题\n\n- 甲\n```python\nprint(1)';
  const blocks = parseMarkdown(raw);
  assert.deepEqual(blocks.map((b) => b.type), ['heading', 'list', 'code']);
  assert.equal(blocks[2].lang, 'python');
  assert.equal(blocks[2].code, 'print(1)');
});

test('波浪线围栏与空代码块', () => {
  const closed = parseMarkdown('~~~bash\necho ok\n~~~\n');
  assert.equal(closed.length, 1);
  assert.equal(closed[0].type, 'code');
  assert.equal(closed[0].lang, 'bash');
  assert.equal(closed[0].code, 'echo ok');
  const empty = parseMarkdown('```\n```');
  assert.equal(empty.length, 1);
  assert.equal(empty[0].type, 'code');
  assert.equal(empty[0].code, '');
});

test('段落/标题/列表/引用/分隔线', () => {
  const blocks = parseMarkdown('# 标题\n\n第一行\n第二行\n\n- 项目一\n2. 项目二\n\n> 引用\n\n---\n');
  assert.deepEqual(blocks.map((b) => b.type), ['heading', 'paragraph', 'list', 'list', 'quote', 'rule']);
  assert.equal(blocks[0].level, 1);
  assert.equal(blocks[0].text, '标题');
  assert.equal(blocks[1].text, '第一行\n第二行');
  assert.equal(blocks[2].marker, '•');
  assert.equal(blocks[3].marker, '2.');
  assert.equal(blocks[4].text, '引用');
});

test('行内代码与粗体；未闭合标记不会吞掉其余文本', () => {
  assert.deepEqual(parseInline('前 `a **b**` 后'), [
    { text: '前 ', kind: 'plain' },
    { text: 'a **b**', kind: 'code' },
    { text: ' 后', kind: 'plain' }
  ]);
  assert.deepEqual(parseInline('有 **重点** 和 `代码`'), [
    { text: '有 ', kind: 'plain' },
    { text: '重点', kind: 'bold' },
    { text: ' 和 ', kind: 'plain' },
    { text: '代码', kind: 'code' }
  ]);
  assert.deepEqual(parseInline('未闭合 **粗体'), [{ text: '未闭合 **粗体', kind: 'plain' }]);
  assert.deepEqual(parseInline('未闭合 `代码'), [{ text: '未闭合 `代码', kind: 'plain' }]);
});

test('HTML / 图片 / 链接只作为文本，不生成 HTML 或远程加载指令', () => {
  const sourceText = '<script>alert(1)</script>\n\n![远程图](https://example.invalid/x.png)\n\n[x](javascript:alert(1))';
  const blocks = parseMarkdown(sourceText);
  assert.equal(blocks.length, 3);
  assert.equal(blocks[0].text, '<script>alert(1)</script>');
  assert.equal(blocks[1].text, '![远程图](https://example.invalid/x.png)');
  assert.equal(blocks[2].text, '[x](javascript:alert(1))');
  // 解析器不识别 HTML/图片/链接块，也不产生可执行的协议处理；它们只是原文
  assert.equal(blocks.every((b) => b.type === 'paragraph'), true);
  assert.equal(blocks.some((b) => b.type === 'html' || b.type === 'image' || b.type === 'link'), false);
});

test('C++ 高亮：关键字/类型/函数/字符串/注释/数字/标点', () => {
  const lines = highlightCode('#include <iostream>\nint main() {\n  // 注释\n  const char* s = "hi";\n  return 42;\n}', 'cpp');
  const text = lines.flatMap((line) => line.tokens).map((t) => t.text).join('');
  assert.equal(text.includes('int main()'), true);
  const kinds = new Map();
  for (const line of lines) {
    for (const token of line.tokens) kinds.set(token.text, token.kind);
  }
  assert.equal(kinds.get('int'), 'type');
  assert.equal(kinds.get('main'), 'function');
  assert.equal(kinds.get('const'), 'keyword');
  assert.equal(kinds.get('"hi"'), 'string');
  assert.equal(kinds.get('42'), 'number');
  assert.equal(kinds.get('// 注释'), 'comment');
  assert.ok([...kinds.values()].includes('punct'));
});

test('Python 高亮：def 关键字、函数、字符串、三引号、注释', () => {
  const lines = highlightCode('def qs(a):\n    """doc\n    more"""\n    # note\n    return len(a)', 'python');
  const tokens = lines.flatMap((line) => line.tokens);
  assert.ok(tokens.some((t) => t.text === 'def' && t.kind === 'keyword'));
  assert.ok(tokens.some((t) => t.text === 'qs' && t.kind === 'function'));
  assert.ok(tokens.some((t) => t.kind === 'comment' && t.text.includes('# note')));
  assert.ok(tokens.filter((t) => t.kind === 'string').map((t) => t.text).join('').includes('doc'));
  assert.ok(tokens.some((t) => t.text === 'return' && t.kind === 'keyword'));
});

test('JSON / Shell / 未知语言与空行不崩溃', () => {
  const json = highlightCode('{"ok": true, "n": 3, "s": "x"}', 'json');
  const jt = json.flatMap((l) => l.tokens);
  assert.ok(jt.some((t) => t.text === 'true' && t.kind === 'number'));
  assert.ok(jt.some((t) => t.text === '3' && t.kind === 'number'));
  assert.ok(jt.some((t) => t.text === '"ok"' && t.kind === 'string'));

  const sh = highlightCode('if [ -f "$f" ]; then\n  echo "ok" # hi\nfi', 'bash');
  const st = sh.flatMap((l) => l.tokens);
  assert.ok(st.some((t) => t.text === 'if' && t.kind === 'keyword'));
  assert.ok(st.some((t) => t.text === '"$f"' && t.kind === 'string'));
  assert.ok(st.some((t) => t.kind === 'comment' && t.text.includes('# hi')));

  const unknown = highlightCode('x = "a" + 1 // y\n\n', 'madeuplang');
  assert.equal(unknown.length, 3);
  assert.deepEqual(unknown[1].tokens, []);
  assert.ok(unknown[0].tokens.some((t) => t.text === '"a"' && t.kind === 'string'));
  assert.ok(unknown[0].tokens.some((t) => t.text === '1' && t.kind === 'number'));

  assert.deepEqual(highlightCode('', 'cpp'), [{ tokens: [] }]);
});

test('代码块保留缩进与空行，说明文本中的行尾空白被清理', () => {
  const blocks = parseMarkdown('```text\n  indented\n\nnext\n```');
  assert.equal(blocks[0].code, '  indented\n\nnext');
  const paragraphs = parseMarkdown('  a  \n\n\nb');
  assert.deepEqual(paragraphs.map((b) => b.text), ['a', 'b']);
});

test('超长单行代码降级为单个文本 token，避免生成上千 Span', () => {
  const longLine = '{"a":"' + 'x'.repeat(2000) + '"}';
  const out = highlightCode(longLine, 'json');
  assert.equal(out.length, 1);
  assert.equal(out[0].tokens.length, 1);
  assert.equal(out[0].tokens[0].kind, 'plain');
});

test('语言标签映射与未知语言回退', () => {
  assert.equal(displayLanguage('cpp'), 'C++');
  assert.equal(displayLanguage('py'), 'Python');
  assert.equal(displayLanguage('ts'), 'TypeScript');
  assert.equal(displayLanguage(''), '代码');
  assert.equal(displayLanguage('unknownlangtoolong'), 'unknownlang…');
});

console.log(`Markdown tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
