/*
 * infiniLLM推理器 — 推理输出中的思考段解析（纯逻辑，可 host 测试）
 *
 * 部分模型（如 MiniCPM 系列）会输出：
 *   <think> ...内部推理... </think>
 *   面向用户的回答
 * 主界面只展示“面向用户的回答”；思考阶段显示“正在思考…”，避免把 <think> 等模板标记直接暴露给用户。
 * 若输出在思考阶段被截断/没有闭合标记，则回退展示去掉标记后的文本，避免空白回答。
 */

export interface ThinkView {
  /** 仍在思考段（尚未出现 </think>） */
  thinking: boolean;
  /** 面向用户的可见文本（思考段被隐藏） */
  text: string;
  /** 已提取的思考内容（未包含 <think> / </think> 标签） */
  reasoning: string;
  /** 已确认进入输出流程（用于区分“刚开始还没判断出是否为思考模型”与思考中） */
  started: boolean;
}

const CLOSE_THINK_TAG: string = '</think>';

/** 计算 text 尾部可能是 </think> 截断前缀的字符数，保证流式 reasoning 单调不回缩 */
function partialCloseThinkTailLen(text: string): number {
  const maxLen: number = Math.min(CLOSE_THINK_TAG.length - 1, text.length);
  for (let len = maxLen; len >= 1; len--) {
    if (text.endsWith(CLOSE_THINK_TAG.substring(0, len))) {
      return len;
    }
  }
  return 0;
}

/** 删除所有完整的 <think>...</think> 块，以及孤立的 think 标记 */
export function stripThinkBlocks(text: string): string {
  let out: string = text;
  while (true) {
    const open: number = out.indexOf('<think>');
    if (open < 0) {
      break;
    }
    const close: number = out.indexOf('</think>', open + 7);
    if (close < 0) {
      // 未闭合：只去掉开标签，保留后面已生成的内容作为截断回退
      out = out.substring(0, open) + out.substring(open + 7);
      break;
    }
    out = out.substring(0, open) + out.substring(close + 8);
  }
  out = out.split('</think>').join('');
  out = out.split('<think>').join('');
  return out;
}

/**
 * 流式解析：
 *   - 输出以 <think> 开头且未闭合：thinking=true, text='', reasoning=已安全提取的推理文本
 *   - 已出现 </think>：text=闭合标签后的原文（不再对正文调用 stripThinkBlocks，避免破坏代码块与流式单调性）
 *   - 非思考模型：text=原文（不再剥离正文中的字面 <think>）
 *   - 开头可能是 <think> 的前缀（如 "<th"）：先不展示，等待后续 token
 */
export function parseThinkStream(
  raw: string,
  prefilledThink: boolean = false,
  finalized: boolean = false
): ThinkView {
  const effectiveRaw: string = prefilledThink && !raw.replace(/^\s+/, '').startsWith('<think>')
    ? `<think>${raw}`
    : raw;
  const trimmedStart: string = effectiveRaw.replace(/^\s+/, '');
  if (trimmedStart.length === 0) {
    return { thinking: true, text: '', reasoning: '', started: false };
  }
  if (trimmedStart.startsWith('<think>')) {
    const close: number = trimmedStart.indexOf('</think>');
    if (close < 0) {
      const rawReasoning: string = trimmedStart.substring(7);
      const holdBack: number = finalized ? 0 : partialCloseThinkTailLen(rawReasoning);
      const safeReasoning: string = holdBack > 0
        ? rawReasoning.substring(0, rawReasoning.length - holdBack)
        : rawReasoning;
      return { thinking: true, text: '', reasoning: safeReasoning, started: true };
    }
    const reasoning: string = trimmedStart.substring(7, close);
    const answer: string = trimmedStart.substring(close + 8).replace(/^\s+/, '');
    return { thinking: false, text: answer, reasoning: reasoning, started: true };
  }
  // 仅当当前文本可能是 <think> 的前缀时等待；例如 "<" / "<th" / "<think"
  if (!finalized && trimmedStart.length < 7 && '<think>'.startsWith(trimmedStart)) {
    return { thinking: true, text: '', reasoning: '', started: false };
  }
  if (trimmedStart.startsWith('</think>')) {
    return { thinking: false, text: trimmedStart.substring(8).replace(/^\s+/, ''), reasoning: '', started: true };
  }
  return { thinking: false, text: effectiveRaw, reasoning: '', started: true };
}

/** 完成态清理：优先取可见回答；若没有可见回答（思考中截断），回退为去掉标记后的文本 */
export function cleanFinalAnswer(raw: string, prefilledThink: boolean = false): string {
  const view: ThinkView = parseThinkStream(raw, prefilledThink, true);
  let content: string = view.text.trim();
  if (content.length === 0) {
    content = stripThinkBlocks(raw).trim();
  }
  if (content.length === 0) {
    content = raw.trim();
  }
  return content;
}
