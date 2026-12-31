/*
 * infiniLLM推理器 — 对话回复的轻量 Markdown 与代码高亮（纯逻辑，可 host 测试）
 *
 * 只做一个面向 Local LLM 输出的受控子集：
 *   - 段落、标题、无序/有序列表、引用、分隔线；
 *   - 围栏代码块（``` 或 ~~~，语言标注）与行内代码、粗体；
 *   - 代码高亮覆盖 C/C++、Java、JavaScript/TypeScript、Python、Shell、JSON、SQL、Go、Rust、YAML。
 * 不渲染 HTML、图片、表格、公式、Mermaid，也不自动打开链接。
 * 所有内容都作为纯文本交给 ArkUI 原生 Text/Span 渲染，不经过 WebView / RichText，避免执行模型输出。
 */

export interface MdInline {
  text: string;
  /** plain | bold | code */
  kind: string;
}

export interface MdBlock {
  /** paragraph | heading | list | quote | code | rule */
  type: string;
  text: string;
  level: number;
  marker: string;
  lang: string;
  code: string;
}

export interface CodeToken {
  text: string;
  /** plain | keyword | string | comment | number | function | type | punct */
  kind: string;
}

export interface CodeLine {
  tokens: CodeToken[];
}

interface HeadingInfo {
  level: number;
  text: string;
}

interface ListInfo {
  isList: boolean;
  level: number;
  marker: string;
  text: string;
}

interface LexState {
  inBlockComment: boolean;
  tripleQuote: string;
}

const LITERAL_WORDS: string[] = [
  'true', 'false', 'null', 'undefined', 'nullptr', 'nil', 'None', 'True', 'False',
  'NaN', 'Infinity'
];

const TYPE_WORDS: string[] = [
  'void', 'bool', 'boolean', 'char', 'wchar_t', 'short', 'int', 'long', 'float', 'double',
  'signed', 'unsigned', 'size_t', 'ssize_t', 'int8_t', 'int16_t', 'int32_t', 'int64_t',
  'uint8_t', 'uint16_t', 'uint32_t', 'uint64_t', 'byte', 'rune', 'string', 'str', 'bytes',
  'number', 'bigint', 'any', 'unknown', 'never', 'object', 'symbol', 'complex', 'list',
  'dict', 'set', 'tuple', 'bytearray', 'memoryview', 'i8', 'i16', 'i32', 'i64', 'i128',
  'isize', 'u8', 'u16', 'u32', 'u64', 'u128', 'usize', 'f32', 'f64', 'varchar', 'text',
  'integer', 'decimal', 'date', 'timestamp', 'String', 'Vec', 'Option', 'Result'
];

const KEYWORDS_C: string[] = [
  'auto', 'break', 'case', 'const', 'continue', 'default', 'define', 'do', 'else', 'endif',
  'enum', 'extern', 'for', 'goto', 'if', 'ifdef', 'ifndef', 'include', 'inline', 'pragma',
  'register', 'restrict', 'return', 'sizeof', 'static', 'struct', 'switch', 'typedef', 'union',
  'volatile', 'while'
];
const KEYWORDS_CPP: string[] = [
  'alignas', 'alignof', 'auto', 'break', 'case', 'catch', 'class', 'const', 'constexpr',
  'continue', 'default', 'define', 'delete', 'do', 'else', 'endif', 'enum', 'explicit', 'export',
  'extern', 'for', 'friend', 'goto', 'if', 'ifdef', 'ifndef', 'include', 'inline', 'mutable',
  'namespace', 'new', 'noexcept', 'operator', 'override', 'pragma', 'private', 'protected',
  'public', 'register', 'return', 'sizeof', 'static', 'struct', 'switch', 'template', 'throw',
  'try', 'typedef', 'typename', 'union', 'using', 'virtual', 'volatile', 'while'
];
const KEYWORDS_JAVA: string[] = [
  'abstract', 'assert', 'break', 'case', 'catch', 'class', 'continue', 'default', 'do', 'else',
  'enum', 'extends', 'final', 'finally', 'for', 'if', 'implements', 'import', 'instanceof',
  'interface', 'native', 'new', 'package', 'private', 'protected', 'public', 'return', 'static',
  'strictfp', 'super', 'switch', 'synchronized', 'this', 'throw', 'throws', 'transient', 'try',
  'volatile', 'while'
];
const KEYWORDS_JS: string[] = [
  'as', 'async', 'await', 'break', 'case', 'catch', 'class', 'const', 'continue', 'debugger',
  'default', 'delete', 'do', 'else', 'export', 'extends', 'finally', 'for', 'from', 'function',
  'get', 'if', 'import', 'in', 'instanceof', 'let', 'new', 'of', 'return', 'set', 'static',
  'super', 'switch', 'this', 'throw', 'try', 'typeof', 'var', 'void', 'while', 'with', 'yield'
];
const KEYWORDS_TS: string[] = [
  'abstract', 'any', 'as', 'asserts', 'async', 'await', 'break', 'case', 'catch', 'class',
  'const', 'constructor', 'continue', 'declare', 'default', 'delete', 'do', 'else', 'enum',
  'export', 'extends', 'finally', 'for', 'from', 'function', 'get', 'if', 'implements', 'import',
  'in', 'infer', 'instanceof', 'interface', 'is', 'keyof', 'let', 'namespace', 'new', 'of',
  'override', 'private', 'protected', 'public', 'readonly', 'return', 'satisfies', 'set', 'static',
  'super', 'switch', 'this', 'throw', 'try', 'type', 'typeof', 'unique', 'unknown', 'var', 'while',
  'with', 'yield'
];
const KEYWORDS_PYTHON: string[] = [
  'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def', 'del', 'elif',
  'else', 'except', 'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda',
  'match', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield'
];
const KEYWORDS_SHELL: string[] = [
  'alias', 'break', 'case', 'cd', 'continue', 'declare', 'do', 'done', 'echo', 'elif', 'else',
  'esac', 'eval', 'exec', 'exit', 'export', 'fi', 'for', 'function', 'if', 'in', 'local',
  'printf', 'pwd', 'read', 'readonly', 'return', 'select', 'set', 'shift', 'source', 'test',
  'then', 'time', 'trap', 'typeset', 'unset', 'until', 'while'
];
const KEYWORDS_SQL: string[] = [
  'all', 'alter', 'and', 'as', 'begin', 'between', 'by', 'case', 'commit', 'create', 'default',
  'delete', 'distinct', 'drop', 'else', 'end', 'from', 'group', 'having', 'index', 'inner',
  'insert', 'into', 'join', 'key', 'left', 'like', 'limit', 'not', 'offset', 'on', 'or', 'order',
  'outer', 'primary', 'references', 'right', 'rollback', 'select', 'set', 'table', 'then',
  'union', 'update', 'values', 'view', 'when', 'where'
];
const KEYWORDS_GO: string[] = [
  'break', 'case', 'chan', 'const', 'continue', 'default', 'defer', 'else', 'fallthrough', 'for',
  'func', 'go', 'goto', 'if', 'import', 'interface', 'map', 'package', 'range', 'return', 'select',
  'struct', 'switch', 'type', 'var'
];
const KEYWORDS_RUST: string[] = [
  'as', 'async', 'await', 'break', 'const', 'continue', 'crate', 'dyn', 'else', 'enum', 'extern',
  'fn', 'for', 'if', 'impl', 'in', 'let', 'loop', 'match', 'mod', 'move', 'mut', 'pub', 'ref',
  'return', 'self', 'Self', 'static', 'struct', 'super', 'trait', 'type', 'unsafe', 'use', 'where',
  'while'
];
const KEYWORDS_JSON: string[] = [];
const KEYWORDS_YAML: string[] = ['false', 'null', 'true'];

/** 轻量行内 Markdown：支持 `code` 与 **bold**，不解析 HTML / 链接 / 图片。 */
export function parseInline(text: string): MdInline[] {
  const out: MdInline[] = [];
  let buf: string = '';
  let i: number = 0;
  while (i < text.length) {
    const ch: string = text.charAt(i);
    if (ch === '`') {
      const end: number = text.indexOf('`', i + 1);
      if (end > i + 1) {
        if (buf.length > 0) {
          out.push({ text: buf, kind: 'plain' });
          buf = '';
        }
        out.push({ text: text.substring(i + 1, end), kind: 'code' });
        i = end + 1;
        continue;
      }
    }
    if (ch === '*' && i + 1 < text.length && text.charAt(i + 1) === '*') {
      const end: number = text.indexOf('**', i + 2);
      if (end > i + 2) {
        if (buf.length > 0) {
          out.push({ text: buf, kind: 'plain' });
          buf = '';
        }
        out.push({ text: text.substring(i + 2, end), kind: 'bold' });
        i = end + 2;
        continue;
      }
    }
    buf = buf + ch;
    i++;
  }
  if (buf.length > 0 || out.length === 0) {
    out.push({ text: buf, kind: 'plain' });
  }
  return out;
}

function flushParagraph(out: MdBlock[], lines: string[]): void {
  if (lines.length > 0) {
    out.push({
      type: 'paragraph',
      text: lines.join('\n'),
      level: 0,
      marker: '',
      lang: '',
      code: ''
    });
    lines.splice(0, lines.length);
  }
}

/** ``` 或 ~~~ 围栏的开头（至少 3 个同字符；不足则返回空串）。 */
function fenceRun(trimmed: string): string {
  const ch: string = trimmed.charAt(0);
  if (ch !== '`' && ch !== '~') {
    return '';
  }
  let n: number = 0;
  while (n < trimmed.length && trimmed.charAt(n) === ch) {
    n++;
  }
  if (n < 3) {
    return '';
  }
  return trimmed.substring(0, n);
}

/** 行首缩进宽度；Tab 按 4 列对齐。围栏最多允许 3 列缩进。 */
function leadingIndentWidth(line: string): number {
  let width: number = 0;
  for (let i = 0; i < line.length; i++) {
    const c: string = line.charAt(i);
    if (c === ' ') {
      width++;
    } else if (c === '\t') {
      width += 4 - (width % 4);
    } else {
      break;
    }
    if (width >= 4) {
      return width;
    }
  }
  return width;
}

/**
 * 返回可作为“开围栏”的反引号/波浪号串；不合法返回 ''。
 * 规则：最多 3 列缩进；反引号围栏的 info string 不允许再含反引号（CommonMark），
 * 否则像 ```foo``` 是行内代码 这样的行会被误判成代码块并吞掉后文。
 */
function openingFenceRun(rawLine: string): string {
  if (leadingIndentWidth(rawLine) >= 4) {
    return '';
  }
  const trimmed: string = rawLine.trim();
  const run: string = fenceRun(trimmed);
  if (run.length === 0) {
    return '';
  }
  if (run.charAt(0) === '`') {
    const info: string = trimmed.substring(run.length).trim();
    if (info.indexOf('`') >= 0) {
      return '';
    }
  }
  return run;
}

function isClosingFence(trimmed: string, ch: string, minLen: number): boolean {
  let n: number = 0;
  while (n < trimmed.length && trimmed.charAt(n) === ch) {
    n++;
  }
  if (n < minLen) {
    return false;
  }
  return trimmed.substring(n).trim().length === 0;
}

function headingOf(trimmed: string): HeadingInfo {
  let n: number = 0;
  while (n < trimmed.length && trimmed.charAt(n) === '#' && n < 6) {
    n++;
  }
  if (n === 0 || n >= trimmed.length || (trimmed.charAt(n) !== ' ' && trimmed.charAt(n) !== '\t')) {
    return { level: 0, text: '' };
  }
  return { level: n, text: trimmed.substring(n + 1).trim() };
}

function isRule(trimmed: string): boolean {
  return /^(-{3,}|\*{3,}|_{3,})$/.test(trimmed);
}

function listOf(raw: string): ListInfo {
  const match: RegExpMatchArray | null = raw.match(/^(\s*)([-*+]|[0-9]{1,3}[.)])\s+(.*)$/);
  if (match === null) {
    return { isList: false, level: 0, marker: '', text: '' };
  }
  let indent: number = 0;
  const lead: string = match[1];
  for (let i = 0; i < lead.length; i++) {
    indent += lead.charAt(i) === '\t' ? 4 : 1;
  }
  const token: string = match[2];
  const bullet: string = token === '-' || token === '*' || token === '+' ? '•' : token;
  return {
    isList: true,
    level: Math.min(3, Math.floor(indent / 2)),
    marker: bullet,
    text: match[3]
  };
}

/**
 * 有些小模型会把整段回答再包一层 ```markdown ... ```（甚至与内部代码围栏混用）。
 * 若首行是 markdown 围栏，就拆掉这层壳，再按 Markdown 渲染，避免整段说明都被当成代码。
 * 流式期间外壳尚未闭合时也会提前拆壳，以免排版来回变化；完整回答的末行围栏若存在则一并剥离。
 * 返回 null 表示不是整段包裹。
 */
function unwrapWholeMarkdownFence(normalized: string): string | null {
  const lines: string[] = normalized.split('\n');
  let first: number = -1;
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim().length > 0) {
      first = i;
      break;
    }
  }
  if (first < 0) {
    return null;
  }
  let last: number = lines.length - 1;
  while (last > first && lines[last].trim().length === 0) {
    last--;
  }
  const firstTrim: string = lines[first].trim();
  const fence: string = openingFenceRun(lines[first]);
  if (fence.length === 0) {
    return null;
  }
  const info: string = firstTrim.substring(fence.length).trim();
  const lang: string = info.length > 0 ? info.split(/\s+/)[0].toLowerCase() : '';
  // 流式过程中外层 markdown 围栏尚未闭合时也先拆壳，避免整段回答在“代码块/排版”
  // 之间来回跳变。完整回答里首行是 markdown 围栏时同样按 Markdown 渲染（范围取舍见文档）。
  let end: number = lines.length;
  if (last > first && isClosingFence(lines[last].trim(), fence.charAt(0), fence.length)) {
    end = last;
  }
  let isWrapper: boolean = lang === 'markdown' || lang === 'md' || lang === 'mdx';
  // 小模型也会把整段回答包进一个“无语言”的围栏里；仅当内部还能看到嵌套代码围栏时
  // 才按 Markdown 拆壳。普通无语言代码块（例如以 # 注释开头的脚本）不会因此被误拆。
  if (!isWrapper && lang.length === 0) {
    for (let i = first + 1; i < end; i++) {
      if (openingFenceRun(lines[i]).length > 0) {
        isWrapper = true;
        break;
      }
    }
  }
  if (!isWrapper) {
    return null;
  }
  return lines.slice(first + 1, end).join('\n');
}

/** 把可见回答解析为 Markdown 块。未闭合的围栏按代码块处理到末尾；不抛异常。 */
export function parseMarkdown(source: string): MdBlock[] {
  return parseMarkdownDepth(source, 0);
}

function parseMarkdownDepth(source: string, depth: number): MdBlock[] {
  const normalized: string = source.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  if (depth < 3) {
    const unwrapped: string | null = unwrapWholeMarkdownFence(normalized);
    if (unwrapped !== null) {
      return parseMarkdownDepth(unwrapped, depth + 1);
    }
  }
  const lines: string[] = normalized.split('\n');
  const out: MdBlock[] = [];
  const para: string[] = [];
  let i: number = 0;
  while (i < lines.length) {
    const raw: string = lines[i];
    const trimmed: string = raw.trim();
    if (trimmed.length === 0) {
      flushParagraph(out, para);
      i++;
      continue;
    }
    const fence: string = openingFenceRun(raw);
    if (fence.length > 0) {
      flushParagraph(out, para);
      const ch: string = fence.charAt(0);
      const minLen: number = fence.length;
      const info: string = trimmed.substring(minLen).trim();
      const lang: string = info.length > 0 ? info.split(/\s+/)[0] : '';
      i++;
      const codeLines: string[] = [];
      while (i < lines.length) {
        const candidate: string = lines[i].trim();
        if (leadingIndentWidth(lines[i]) <= 3 && isClosingFence(candidate, ch, minLen)) {
          i++;
          break;
        }
        codeLines.push(lines[i]);
        i++;
      }
      out.push({
        type: 'code',
        text: '',
        level: 0,
        marker: '',
        lang: lang,
        code: codeLines.join('\n')
      });
      continue;
    }
    const heading: HeadingInfo = headingOf(trimmed);
    if (heading.level > 0 && heading.text.length > 0) {
      flushParagraph(out, para);
      out.push({
        type: 'heading',
        text: heading.text,
        level: heading.level,
        marker: '',
        lang: '',
        code: ''
      });
      i++;
      continue;
    }
    if (isRule(trimmed)) {
      flushParagraph(out, para);
      out.push({ type: 'rule', text: '', level: 0, marker: '', lang: '', code: '' });
      i++;
      continue;
    }
    if (trimmed.charAt(0) === '>') {
      flushParagraph(out, para);
      const quoteLines: string[] = [];
      while (i < lines.length) {
        const qt: string = lines[i].trim();
        if (qt.charAt(0) !== '>') {
          break;
        }
        let qtText: string = qt.substring(1);
        if (qtText.charAt(0) === ' ') {
          qtText = qtText.substring(1);
        }
        quoteLines.push(qtText);
        i++;
      }
      out.push({
        type: 'quote',
        text: quoteLines.join('\n'),
        level: 0,
        marker: '',
        lang: '',
        code: ''
      });
      continue;
    }
    const item: ListInfo = listOf(raw);
    if (item.isList) {
      flushParagraph(out, para);
      out.push({
        type: 'list',
        text: item.text,
        level: item.level,
        marker: item.marker,
        lang: '',
        code: ''
      });
      i++;
      continue;
    }
    para.push(trimmed);
    i++;
  }
  flushParagraph(out, para);
  return out;
}

/** 代码块头栏显示用语言名。 */
export function displayLanguage(lang: string): string {
  const lower: string = lang.trim().toLowerCase();
  if (lower.length === 0) {
    return '代码';
  }
  if (lower === 'cpp' || lower === 'c++' || lower === 'cc' || lower === 'cxx' || lower === 'hpp' ||
    lower === 'hxx') {
    return 'C++';
  }
  if (lower === 'c' || lower === 'h') {
    return 'C';
  }
  if (lower === 'js' || lower === 'javascript' || lower === 'jsx' || lower === 'mjs') {
    return 'JavaScript';
  }
  if (lower === 'ts' || lower === 'typescript' || lower === 'tsx') {
    return 'TypeScript';
  }
  if (lower === 'py' || lower === 'python') {
    return 'Python';
  }
  if (lower === 'sh' || lower === 'bash' || lower === 'zsh' || lower === 'shell') {
    return 'Shell';
  }
  if (lower === 'json') {
    return 'JSON';
  }
  if (lower === 'java') {
    return 'Java';
  }
  if (lower === 'go' || lower === 'golang') {
    return 'Go';
  }
  if (lower === 'rs' || lower === 'rust') {
    return 'Rust';
  }
  if (lower === 'sql') {
    return 'SQL';
  }
  if (lower === 'yaml' || lower === 'yml') {
    return 'YAML';
  }
  if (lower === 'html' || lower === 'htm') {
    return 'HTML';
  }
  if (lower === 'css' || lower === 'scss' || lower === 'less') {
    return 'CSS';
  }
  if (lower === 'md' || lower === 'markdown') {
    return 'Markdown';
  }
  if (lower === 'txt' || lower === 'text' || lower === 'plain') {
    return '文本';
  }
  return lang.trim().length > 12 ? `${lang.trim().substring(0, 11)}…` : lang.trim();
}

function familyOf(lang: string): string {
  const lower: string = lang.trim().toLowerCase();
  if (lower === 'cpp' || lower === 'c++' || lower === 'cc' || lower === 'cxx' || lower === 'hpp' ||
    lower === 'hxx') {
    return 'cpp';
  }
  if (lower === 'c' || lower === 'h') {
    return 'c';
  }
  if (lower === 'js' || lower === 'javascript' || lower === 'jsx' || lower === 'mjs') {
    return 'js';
  }
  if (lower === 'ts' || lower === 'typescript' || lower === 'tsx') {
    return 'ts';
  }
  if (lower === 'py' || lower === 'python') {
    return 'python';
  }
  if (lower === 'sh' || lower === 'bash' || lower === 'zsh' || lower === 'shell') {
    return 'shell';
  }
  if (lower === 'json') {
    return 'json';
  }
  if (lower === 'java') {
    return 'java';
  }
  if (lower === 'go' || lower === 'golang') {
    return 'go';
  }
  if (lower === 'rs' || lower === 'rust') {
    return 'rust';
  }
  if (lower === 'sql') {
    return 'sql';
  }
  if (lower === 'yaml' || lower === 'yml') {
    return 'yaml';
  }
  if (lower === 'css' || lower === 'scss' || lower === 'less') {
    return 'css';
  }
  return 'generic';
}

function keywordList(family: string): string[] {
  switch (family) {
    case 'c': return KEYWORDS_C;
    case 'cpp': return KEYWORDS_CPP;
    case 'java': return KEYWORDS_JAVA;
    case 'js': return KEYWORDS_JS;
    case 'ts': return KEYWORDS_TS;
    case 'python': return KEYWORDS_PYTHON;
    case 'shell': return KEYWORDS_SHELL;
    case 'sql': return KEYWORDS_SQL;
    case 'go': return KEYWORDS_GO;
    case 'rust': return KEYWORDS_RUST;
    case 'json': return KEYWORDS_JSON;
    case 'yaml': return KEYWORDS_YAML;
    default: return [];
  }
}

function inList(list: string[], value: string): boolean {
  return list.indexOf(value) >= 0;
}

function isLiteralWord(word: string): boolean {
  return inList(LITERAL_WORDS, word);
}

function hasBlockComments(family: string): boolean {
  return family === 'c' || family === 'cpp' || family === 'java' || family === 'js' ||
    family === 'ts' || family === 'go' || family === 'rust' || family === 'sql' || family === 'css';
}

function lineCommentMarkers(family: string): string[] {
  if (family === 'c' || family === 'cpp' || family === 'java' || family === 'js' ||
    family === 'ts' || family === 'go' || family === 'rust') {
    return ['//'];
  }
  if (family === 'python' || family === 'shell' || family === 'yaml') {
    return ['#'];
  }
  if (family === 'sql') {
    return ['--'];
  }
  return [];
}

function supportsTripleQuote(family: string): boolean {
  return family === 'python';
}

function quoteChars(family: string): string {
  if (family === 'js' || family === 'ts') {
    return '"\'`';
  }
  if (family === 'json') {
    return '"';
  }
  return '"\'';
}

function addToken(tokens: CodeToken[], text: string, kind: string): void {
  if (text.length === 0) {
    return;
  }
  if (tokens.length > 0 && tokens[tokens.length - 1].kind === kind) {
    tokens[tokens.length - 1].text += text;
    return;
  }
  tokens.push({ text: text, kind: kind });
}

function isSpace(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r';
}

function isIdentStart(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  const c: number = ch.charCodeAt(0);
  return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || ch === '_' || ch === '$' || c >= 128;
}

function isIdentPart(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  const c: number = ch.charCodeAt(0);
  return (c >= 48 && c <= 57) || isIdentStart(ch);
}

function numberAt(rest: string): string {
  const match: RegExpMatchArray | null = rest.match(
    /^(0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/);
  return match === null ? '' : match[0];
}

function kindOfWord(word: string, nextChar: string, family: string): string {
  if (isLiteralWord(word)) {
    return 'number';
  }
  if (inList(TYPE_WORDS, word)) {
    return 'type';
  }
  if (inList(keywordList(family), word)) {
    return 'keyword';
  }
  const first: string = word.charAt(0);
  if (first >= 'A' && first <= 'Z') {
    return 'type';
  }
  if (nextChar === '(') {
    return 'function';
  }
  return 'plain';
}

function nextNonSpace(text: string, from: number): string {
  let j: number = from;
  while (j < text.length && (text.charAt(j) === ' ' || text.charAt(j) === '\t')) {
    j++;
  }
  return j < text.length ? text.charAt(j) : '';
}

/** 单行超过该长度时不再切分高亮 token，避免 minified 代码生成数千个 Span 拖慢渲染 */
const MAX_HIGHLIGHT_LINE: number = 800;

function tokenizeLine(line: string, family: string, state: LexState): CodeToken[] {
  const tokens: CodeToken[] = [];
  let i: number = 0;
  if (line.length > MAX_HIGHLIGHT_LINE && !state.inBlockComment && state.tripleQuote.length === 0) {
    tokens.push({ text: line, kind: 'plain' });
    return tokens;
  }
  const quotes: string = quoteChars(family);
  const markers: string[] = lineCommentMarkers(family);

  if (state.inBlockComment) {
    const endIndex: number = line.indexOf('*/');
    if (endIndex < 0) {
      addToken(tokens, line, 'comment');
      return tokens;
    }
    addToken(tokens, line.substring(0, endIndex + 2), 'comment');
    i = endIndex + 2;
    state.inBlockComment = false;
  }
  if (state.tripleQuote.length > 0) {
    const endIndex: number = line.indexOf(state.tripleQuote);
    if (endIndex < 0) {
      addToken(tokens, line, 'string');
      return tokens;
    }
    addToken(tokens, line.substring(0, endIndex + 3), 'string');
    i = endIndex + 3;
    state.tripleQuote = '';
  }

  while (i < line.length) {
    const ch: string = line.charAt(i);
    // 换行由上层按行处理；这里只处理行内空白与 token。
    if (isSpace(ch)) {
      let j: number = i + 1;
      while (j < line.length && isSpace(line.charAt(j))) {
        j++;
      }
      addToken(tokens, line.substring(i, j), 'plain');
      i = j;
      continue;
    }
    // 行注释：只要是语言支持的标记，且当前位置匹配，就直接吃到行尾。
    let lineComment: string = '';
    for (const marker of markers) {
      if (line.indexOf(marker, i) === i) {
        lineComment = marker;
        break;
      }
    }
    if (lineComment.length > 0) {
      addToken(tokens, line.substring(i), 'comment');
      break;
    }
    if (hasBlockComments(family) && ch === '/' && line.charAt(i + 1) === '*') {
      const closeIndex: number = line.indexOf('*/', i + 2);
      if (closeIndex < 0) {
        addToken(tokens, line.substring(i), 'comment');
        state.inBlockComment = true;
        break;
      }
      addToken(tokens, line.substring(i, closeIndex + 2), 'comment');
      i = closeIndex + 2;
      continue;
    }
    if (supportsTripleQuote(family)) {
      const triple: string = line.substring(i, i + 3);
      if (triple === '"""' || triple === "'''") {
        const closeIndex: number = line.indexOf(triple, i + 3);
        if (closeIndex < 0) {
          addToken(tokens, line.substring(i), 'string');
          state.tripleQuote = triple;
          break;
        }
        addToken(tokens, line.substring(i, closeIndex + 3), 'string');
        i = closeIndex + 3;
        continue;
      }
    }
    if (quotes.indexOf(ch) >= 0) {
      let j: number = i + 1;
      let closed: boolean = false;
      while (j < line.length) {
        if (line.charAt(j) === '\\') {
          j += 2;
          continue;
        }
        if (line.charAt(j) === ch) {
          j++;
          closed = true;
          break;
        }
        j++;
      }
      if (!closed) {
        j = line.length;
      }
      addToken(tokens, line.substring(i, j), 'string');
      i = j;
      continue;
    }
    if (ch >= '0' && ch <= '9') {
      const num: string = numberAt(line.substring(i));
      if (num.length > 0) {
        addToken(tokens, num, 'number');
        i += num.length;
        continue;
      }
    }
    if (isIdentStart(ch)) {
      let j: number = i + 1;
      while (j < line.length && isIdentPart(line.charAt(j))) {
        j++;
      }
      const word: string = line.substring(i, j);
      const kind: string = kindOfWord(word, nextNonSpace(line, j), family);
      addToken(tokens, word, kind);
      i = j;
      continue;
    }
    addToken(tokens, ch, 'punct');
    i++;
  }
  return tokens;
}

/** 高亮完整代码块（按行返回 token；空行返回空 token 数组）。 */
export function highlightCode(code: string, lang: string): CodeLine[] {
  const family: string = familyOf(lang);
  const lines: string[] = code.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const state: LexState = { inBlockComment: false, tripleQuote: '' };
  const out: CodeLine[] = [];
  for (const line of lines) {
    out.push({ tokens: tokenizeLine(line, family, state) });
  }
  return out;
}
