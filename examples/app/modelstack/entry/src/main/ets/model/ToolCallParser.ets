/*
 * infiniLLM推理器 — OpenAI 兼容工具调用解析（纯逻辑，支持流式与非流式，可 host 测试）
 *
 * 兼容两种工具调用输出格式：
 *   1. Qwen4 官方 XML：<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>
 *   2. 通用 JSON 回退：<tool_call>{"name": "name", "arguments": {...}}</tool_call>
 */

export interface ParsedToolCallFunction {
  name: string;
  arguments: string;
}

export interface ParsedToolCall {
  index: number;
  id: string;
  type: string;
  function: ParsedToolCallFunction;
}

export interface ToolCallView {
  /** 去除已解析 <tool_call> 块（及流式未闭合/前缀保留部分）后的可见文本 */
  content: string;
  /** 已完整闭合且解析成功的工具调用列表 */
  toolCalls: ParsedToolCall[];
  /** 流式解析期间是否正处于未闭合 <tool_call> 块内部 */
  inToolCall: boolean;
}

const TOOL_OPEN: string = '<tool_call>';
const TOOL_CLOSE: string = '</tool_call>';
const FN_OPEN: string = '<function=';
const FN_CLOSE: string = '</function>';
const PARAM_OPEN: string = '<parameter=';
const PARAM_CLOSE: string = '</parameter>';

function partialPrefixTailLen(text: string, tag: string): number {
  const maxLen: number = Math.min(tag.length - 1, text.length);
  for (let len = maxLen; len >= 1; len--) {
    if (text.endsWith(tag.substring(0, len))) {
      return len;
    }
  }
  return 0;
}

/** 从 OpenAI tools 数组中提取 { funcName -> { paramName -> schemaType } } 映射，用于参数类型还原 */
export function extractToolParamTypes(tools?: Object[] | null): Map<string, Map<string, string>> {
  const result: Map<string, Map<string, string>> = new Map<string, Map<string, string>>();
  if (tools === undefined || tools === null || !Array.isArray(tools)) {
    return result;
  }
  for (const rawTool of tools) {
    if (rawTool === undefined || rawTool === null || typeof rawTool !== 'object') {
      continue;
    }
    const toolRec: Record<string, Object> = rawTool as Record<string, Object>;
    const fnObj: Object | undefined = toolRec['function'] !== undefined ? toolRec['function'] : rawTool;
    if (fnObj === undefined || fnObj === null || typeof fnObj !== 'object') {
      continue;
    }
    const fnRec: Record<string, Object> = fnObj as Record<string, Object>;
    const fnameObj: Object | undefined = fnRec['name'];
    const paramsObj: Object | undefined = fnRec['parameters'];
    if (typeof fnameObj !== 'string' || (fnameObj as string).length === 0 ||
      paramsObj === undefined || paramsObj === null || typeof paramsObj !== 'object') {
      continue;
    }
    const paramsRec: Record<string, Object> = paramsObj as Record<string, Object>;
    const propsObj: Object | undefined = paramsRec['properties'];
    if (propsObj === undefined || propsObj === null || typeof propsObj !== 'object') {
      continue;
    }
    const propsRec: Record<string, Object> = propsObj as Record<string, Object>;
    const pmap: Map<string, string> = new Map<string, string>();
    const keys: string[] = Object.keys(propsRec);
    for (const k of keys) {
      const spec: Object | undefined = propsRec[k];
      if (spec !== undefined && spec !== null && typeof spec === 'object') {
        const specRec: Record<string, Object> = spec as Record<string, Object>;
        const tVal: Object | undefined = specRec['type'];
        if (typeof tVal === 'string') {
          pmap.set(k, tVal as string);
        }
      }
    }
    if (pmap.size > 0) {
      result.set(fnameObj as string, pmap);
    }
  }
  return result;
}

function coerceParamValue(rawVal: string, schemaType: string): Object | null {
  if (schemaType === 'string') {
    return rawVal;
  }
  const wantJson: boolean = schemaType === 'integer' || schemaType === 'number' ||
    schemaType === 'boolean' || schemaType === 'object' || schemaType === 'array';
  const looksJson: boolean = rawVal === 'true' || rawVal === 'false' || rawVal === 'null' ||
    (rawVal.length > 0 && (rawVal.charAt(0) === '{' || rawVal.charAt(0) === '['));
  if (wantJson || looksJson) {
    try {
      return JSON.parse(rawVal) as Object | null;
    } catch (err) {
      return rawVal;
    }
  }
  return rawVal;
}

/**
 * 解析可见文本中的 <tool_call>...</tool_call> 块：
 *   - finalized=false（流式）：保留尾部可能是 <tool_call> 前缀的字符，抑制未闭合 <tool_call> 块，
 *     保证不向客户端 delta.content 泄露原始 XML；每个完整闭合块按序输出到 toolCalls。
 *   - finalized=true（完成态）：冲刷所有普通尾部文本并解析全部完整块。
 */
export function parseToolCalls(
  visibleText: string,
  idPrefix: string = 'call',
  finalized: boolean = true,
  paramTypes?: Map<string, Map<string, string>>
): ToolCallView {
  if (visibleText.length === 0) {
    return { content: '', toolCalls: [], inToolCall: false };
  }
  let content: string = '';
  const toolCalls: ParsedToolCall[] = [];
  let inToolCall: boolean = false;
  let cursor: number = 0;

  while (cursor < visibleText.length) {
    const openPos: number = visibleText.indexOf(TOOL_OPEN, cursor);
    if (openPos < 0) {
      let tail: string = visibleText.substring(cursor);
      if (!finalized) {
        const hold: number = partialPrefixTailLen(tail, TOOL_OPEN);
        if (hold > 0) {
          tail = tail.substring(0, tail.length - hold);
        }
      }
      content += tail;
      break;
    }

    content += visibleText.substring(cursor, openPos);
    const bodyStart: number = openPos + TOOL_OPEN.length;
    const closePos: number = visibleText.indexOf(TOOL_CLOSE, bodyStart);
    if (closePos < 0) {
      if (!finalized) {
        inToolCall = true;
      } else {
        content += visibleText.substring(openPos);
      }
      break;
    }

    const block: string = visibleText.substring(bodyStart, closePos).trim();
    cursor = closePos + TOOL_CLOSE.length;

    let parsedAny: boolean = false;
    let fcur: number = 0;
    while (fcur < block.length) {
      const fstart: number = block.indexOf(FN_OPEN, fcur);
      if (fstart < 0) {
        break;
      }
      const fnameEnd: number = block.indexOf('>', fstart + FN_OPEN.length);
      if (fnameEnd < 0) {
        break;
      }
      const fend: number = block.indexOf(FN_CLOSE, fnameEnd + 1);
      if (fend < 0) {
        break;
      }
      const fname: string = block.substring(fstart + FN_OPEN.length, fnameEnd).trim();
      const fbody: string = block.substring(fnameEnd + 1, fend);
      fcur = fend + FN_CLOSE.length;
      if (fname.length === 0) {
        continue;
      }

      const schemaMap: Map<string, string> | undefined = paramTypes !== undefined ? paramTypes.get(fname) : undefined;
      const argsObj: Record<string, Object | null> = {};
      let pcur: number = 0;
      while (pcur < fbody.length) {
        const pstart: number = fbody.indexOf(PARAM_OPEN, pcur);
        if (pstart < 0) {
          break;
        }
        const pnameEnd: number = fbody.indexOf('>', pstart + PARAM_OPEN.length);
        if (pnameEnd < 0) {
          break;
        }
        const pend: number = fbody.indexOf(PARAM_CLOSE, pnameEnd + 1);
        if (pend < 0) {
          break;
        }
        const pname: string = fbody.substring(pstart + PARAM_OPEN.length, pnameEnd).trim();
        const pval: string = fbody.substring(pnameEnd + 1, pend).trim();
        pcur = pend + PARAM_CLOSE.length;
        if (pname.length > 0) {
          const stype: string = schemaMap !== undefined && schemaMap.has(pname)
            ? (schemaMap.get(pname) as string) : '';
          argsObj[pname] = coerceParamValue(pval, stype);
        }
      }

      const idx: number = toolCalls.length;
      const fnPayload: ParsedToolCallFunction = {
        name: fname,
        arguments: JSON.stringify(argsObj)
      };
      toolCalls.push({
        index: idx,
        id: `${idPrefix}_${idx}`,
        type: 'function',
        function: fnPayload
      });
      parsedAny = true;
    }

    // JSON 回退：<tool_call>{"name": "...", "arguments": {...}}</tool_call>
    if (!parsedAny && block.startsWith('{')) {
      try {
        const parsedObj: Object = JSON.parse(block) as Object;
        if (parsedObj !== null && typeof parsedObj === 'object' && !Array.isArray(parsedObj)) {
          const rec: Record<string, Object> = parsedObj as Record<string, Object>;
          const rawName: Object | undefined = rec['name'];
          if (typeof rawName === 'string' && (rawName as string).trim().length > 0) {
            const fname: string = (rawName as string).trim();
            const rawArgs: Object | undefined = rec['arguments'];
            let argsStr: string = '{}';
            if (rawArgs !== undefined && rawArgs !== null) {
              argsStr = typeof rawArgs === 'string' ? (rawArgs as string) : JSON.stringify(rawArgs);
            }
            const idx: number = toolCalls.length;
            const fnPayload: ParsedToolCallFunction = { name: fname, arguments: argsStr };
            toolCalls.push({
              index: idx,
              id: `${idPrefix}_${idx}`,
              type: 'function',
              function: fnPayload
            });
            parsedAny = true;
          }
        }
      } catch (err) {
        // 解析失败回落保留原文
      }
    }

    if (!parsedAny) {
      content += visibleText.substring(openPos, closePos + TOOL_CLOSE.length);
    }
  }

  return { content: content, toolCalls: toolCalls, inToolCall: inToolCall };
}
