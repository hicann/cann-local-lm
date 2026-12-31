/*
 * infiniLLM推理器 — 多模态图像与 Data URI / Base64 纯逻辑工具
 *
 * 严格遵循 ArkTS 1.1 静态类型规范，无 @kit 依赖，便于 host Node 单测与设备侧共用。
 */

/** Native NAPI 桥接约定的图片占位符（与 engine_bridge.cpp kImageSentinel 严格一致） */
export const IMAGE_PLACEHOLDER: string = '[[image]]';

/** 已解析的 data:image/...;base64,... 结果 */
export interface ParsedDataUri {
  mimeType: string;
  ext: string;
  bytes: Uint8Array;
}

const B64_CHARS: string = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

function buildDecodeTable(): Int16Array {
  const table = new Int16Array(128);
  for (let i = 0; i < 128; i++) {
    table[i] = -1;
  }
  for (let i = 0; i < B64_CHARS.length; i++) {
    table[B64_CHARS.charCodeAt(i)] = i;
  }
  // 兼容 URL-safe base64 变体
  table['-'.charCodeAt(0)] = 62;
  table['_'.charCodeAt(0)] = 63;
  return table;
}

const B64_DECODE: Int16Array = buildDecodeTable();

/** 纯 ArkTS Base64 编码 */
export function encodeBase64(bytes: Uint8Array): string {
  const len: number = bytes.length;
  if (len === 0) {
    return '';
  }
  const parts: string[] = [];
  let chunk: string = '';
  for (let i = 0; i < len; i += 3) {
    const b0: number = bytes[i];
    const has1: boolean = i + 1 < len;
    const has2: boolean = i + 2 < len;
    const b1: number = has1 ? bytes[i + 1] : 0;
    const b2: number = has2 ? bytes[i + 2] : 0;
    const triple: number = (b0 << 16) | (b1 << 8) | b2;
    chunk += B64_CHARS.charAt((triple >> 18) & 0x3F);
    chunk += B64_CHARS.charAt((triple >> 12) & 0x3F);
    chunk += has1 ? B64_CHARS.charAt((triple >> 6) & 0x3F) : '=';
    chunk += has2 ? B64_CHARS.charAt(triple & 0x3F) : '=';
    if (chunk.length >= 16384) {
      parts.push(chunk);
      chunk = '';
    }
  }
  if (chunk.length > 0) {
    parts.push(chunk);
  }
  return parts.join('');
}

/** 纯 ArkTS 严格 Base64 解码（忽略 ASCII 空白，遇到非法字符或残缺尾块抛错） */
export function decodeBase64(input: string): Uint8Array {
  let clean: string = '';
  for (let i = 0; i < input.length; i++) {
    const code: number = input.charCodeAt(i);
    if (code === 32 || code === 10 || code === 13 || code === 9) {
      continue;
    }
    clean += input.charAt(i);
  }
  if (clean.length === 0) {
    throw new Error('empty base64 payload');
  }
  const rem: number = clean.length % 4;
  if (rem === 1) {
    throw new Error('invalid base64 length');
  }
  if (rem === 2) {
    clean += '==';
  } else if (rem === 3) {
    clean += '=';
  }
  let pad: number = 0;
  if (clean.endsWith('==')) {
    pad = 2;
  } else if (clean.endsWith('=')) {
    pad = 1;
  }
  const outLen: number = (clean.length / 4) * 3 - pad;
  const out = new Uint8Array(outLen);
  let outIdx: number = 0;
  const totalGroups: number = clean.length / 4;
  for (let g = 0; g < totalGroups; g++) {
    const base: number = g * 4;
    const c0: number = clean.charCodeAt(base);
    const c1: number = clean.charCodeAt(base + 1);
    const c2: number = clean.charCodeAt(base + 2);
    const c3: number = clean.charCodeAt(base + 3);
    const isLast: boolean = g === totalGroups - 1;
    const v0: number = c0 < 128 ? B64_DECODE[c0] : -1;
    const v1: number = c1 < 128 ? B64_DECODE[c1] : -1;
    if (v0 < 0 || v1 < 0) {
      throw new Error('invalid base64 character');
    }
    const pad2: boolean = isLast && c2 === 61;
    const pad3: boolean = isLast && c3 === 61;
    if (pad2 && !pad3) {
      throw new Error('invalid base64 padding');
    }
    const v2: number = pad2 ? 0 : (c2 < 128 ? B64_DECODE[c2] : -1);
    const v3: number = pad3 ? 0 : (c3 < 128 ? B64_DECODE[c3] : -1);
    if (v2 < 0 || v3 < 0) {
      throw new Error('invalid base64 character');
    }
    const triple: number = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
    if (outIdx < outLen) {
      out[outIdx++] = (triple >> 16) & 0xFF;
    }
    if (!pad2 && outIdx < outLen) {
      out[outIdx++] = (triple >> 8) & 0xFF;
    }
    if (!pad3 && outIdx < outLen) {
      out[outIdx++] = triple & 0xFF;
    }
  }
  return out;
}

/** 按文件魔数与扩展名推断图片 MIME 类型 */
export function detectImageMime(bytes: Uint8Array, pathHint: string = ''): string {
  if (bytes.length >= 4) {
    // PNG: 89 50 4E 47
    if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4E && bytes[3] === 0x47) {
      return 'image/png';
    }
    // JPEG: FF D8 FF
    if (bytes[0] === 0xFF && bytes[1] === 0xD8 && bytes[2] === 0xFF) {
      return 'image/jpeg';
    }
    // GIF: 47 49 46 38
    if (bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x38) {
      return 'image/gif';
    }
    // WEBP: RIFF....WEBP
    if (bytes.length >= 12 &&
      bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
      bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50) {
      return 'image/webp';
    }
    // BMP: 42 4D
    if (bytes[0] === 0x42 && bytes[1] === 0x4D) {
      return 'image/bmp';
    }
  }
  const lower: string = pathHint.toLowerCase();
  if (lower.endsWith('.png')) {
    return 'image/png';
  }
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
    return 'image/jpeg';
  }
  if (lower.endsWith('.webp')) {
    return 'image/webp';
  }
  if (lower.endsWith('.gif')) {
    return 'image/gif';
  }
  if (lower.endsWith('.bmp')) {
    return 'image/bmp';
  }
  return 'image/jpeg';
}

export function mimeToImageExt(mime: string): string {
  const lower: string = mime.trim().toLowerCase();
  if (lower === 'image/png') {
    return '.png';
  }
  if (lower === 'image/jpeg' || lower === 'image/jpg') {
    return '.jpg';
  }
  if (lower === 'image/webp') {
    return '.webp';
  }
  if (lower === 'image/gif') {
    return '.gif';
  }
  if (lower === 'image/bmp') {
    return '.bmp';
  }
  return '.img';
}

export function isDataImageUri(url: string): boolean {
  const trimmed: string = url.trim();
  const lower: string = trimmed.toLowerCase();
  if (!lower.startsWith('data:image/')) {
    return false;
  }
  const commaIdx: number = trimmed.indexOf(',');
  if (commaIdx < 0) {
    return false;
  }
  const header: string = lower.substring(0, commaIdx);
  return header.indexOf(';base64') >= 0;
}

/** 解析并严格校验 data:image/...;base64,... */
export function parseDataImageUri(uri: string): ParsedDataUri {
  const trimmed: string = uri.trim();
  const commaIdx: number = trimmed.indexOf(',');
  if (commaIdx < 0) {
    throw new Error('invalid image data URI: missing comma separator');
  }
  const meta: string = trimmed.substring(0, commaIdx);
  const metaLower: string = meta.toLowerCase();
  if (!metaLower.startsWith('data:image/')) {
    throw new Error('invalid image data URI: expected data:image/ prefix');
  }
  const semiIdx: number = metaLower.indexOf(';');
  if (semiIdx < 0 || metaLower.indexOf(';base64') < 0) {
    throw new Error('invalid image data URI: only base64 encoding is supported');
  }
  const mimeType: string = metaLower.substring(5, semiIdx).trim();
  if (mimeType.length <= 'image/'.length) {
    throw new Error('invalid image data URI: empty image subtype');
  }
  const payload: string = trimmed.substring(commaIdx + 1);
  const bytes: Uint8Array = decodeBase64(payload);
  if (bytes.length === 0) {
    throw new Error('invalid image data URI: empty image bytes');
  }
  const resolvedMime: string = mimeType === 'image/*' ? detectImageMime(bytes) : mimeType;
  return {
    mimeType: resolvedMime,
    ext: mimeToImageExt(resolvedMime),
    bytes: bytes
  };
}

function hasPathTraversalSegment(path: string): boolean {
  if (path.indexOf('\0') >= 0) {
    return true;
  }
  const norm: string = path.replace(/\\/g, '/');
  const segments: string[] = norm.split('/');
  for (const seg of segments) {
    if (seg === '..') {
      return true;
    }
  }
  return false;
}

function safeDecodeUriComponent(raw: string): string {
  if (raw.indexOf('%') < 0) {
    return raw;
  }
  try {
    return decodeURIComponent(raw);
  } catch (err) {
    throw new Error('invalid percent-encoding in image_url path');
  }
}

/**
 * 校验并归一化 OpenAI image_url：
 *   - data:image/...;base64,... → 校验合法后原样返回；
 *   - file:///abs/path → 拒绝 .. 路径穿越后剥离 file:// 返回绝对路径 /abs/path；
 *   - file://docs/... 或 file://media/...（HarmonyOS 授权 URI）→ 拒绝 .. 后保留原 URI；
 *   - /abs/path → 拒绝 .. 路径穿越后返回绝对路径；
 *   - 其余空串 / 相对路径 / 非法 scheme 一律抛错（HTTP 400）。
 */
export function normalizeImageUrl(raw: string): string {
  const trimmed: string = raw.trim();
  if (trimmed.length === 0) {
    throw new Error('image_url must not be empty');
  }
  const lower: string = trimmed.toLowerCase();
  if (lower.startsWith('data:')) {
    // 严格校验 data:image/...;base64,...
    parseDataImageUri(trimmed);
    return trimmed;
  }
  if (lower.startsWith('file://')) {
    const rest: string = trimmed.substring(7);
    if (hasPathTraversalSegment(rest)) {
      throw new Error('image_url path traversal is not allowed');
    }
    const decoded: string = safeDecodeUriComponent(rest);
    if (hasPathTraversalSegment(decoded)) {
      throw new Error('image_url path traversal is not allowed');
    }
    if (decoded.startsWith('/')) {
      if (decoded.length <= 1) {
        throw new Error('invalid file:// image_url path');
      }
      return decoded;
    }
    // HarmonyOS 文件选择器 URI（file://docs/... 或 file://media/...）
    const lowerRest: string = rest.toLowerCase();
    if (lowerRest.startsWith('docs/') || lowerRest.startsWith('media/')) {
      return trimmed;
    }
    throw new Error('invalid file:// image_url: expected file:///absolute/path');
  }
  if (trimmed.startsWith('/')) {
    if (hasPathTraversalSegment(trimmed)) {
      throw new Error('image_url path traversal is not allowed');
    }
    return trimmed;
  }
  throw new Error('unsupported image_url scheme: expected data:image/...;base64,... or file:///...');
}

/** 构造 data:image/<mime>;base64,<b64> */
export function buildDataImageUri(bytes: Uint8Array, pathHint: string = ''): string {
  const mime: string = detectImageMime(bytes, pathHint);
  return `data:${mime};base64,${encodeBase64(bytes)}`;
}
