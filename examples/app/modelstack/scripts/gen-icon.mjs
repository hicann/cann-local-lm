#!/usr/bin/env node
/*
 * infiniLLM推理器 — 品牌图标生成器（零第三方依赖，仅用 Node 内置 zlib/fs）
 * ============================================================================
 * 设计说明
 * ----------------------------------------------------------------------------
 * 源图：../../../docs/assets/modelstack/logo-orbit-source.png（1024×1024 RGBA，蓝色无限符号 ∞，
 *       白色圆角底）。应用图标与品牌图统一从该源图派生，避免手工替换导致
 *       分层图标、启动图标与界面 logo 不一致。
 *
 * 输出：
 *   AppScope/resources/base/media/{background,foreground}.png  1024×1024
 *   entry/src/main/resources/base/media/{background,foreground}.png 1024×1024
 *   entry/src/main/resources/base/media/startIcon.png           512×512（圆角独立底）
 *   entry/src/main/resources/base/media/brand_logo.png          256×256（圆角方形底）
 *   entry/src/main/resources/base/media/brand_mark.png          256×256（透明底，Hero 水印用）
 *   docs/assets/app-icon-preview.png                            1600×940 预览板
 *   docs/assets/app-icon-layered.png                            1024×1024 真实 layered 合成图
 *
 * layered 说明：background 为不透明底 + 源图完整合成（四角透明区用同色系渐变补齐），
 * foreground 为透明层。系统圆角遮罩裁切后与源图视觉一致；UI 24px SVG 图标由
 * scripts/icons/gen-ui-icons.mjs 生成（本脚本默认顺带调用，--no-svg 可跳过）。
 *
 * 用法：
 *   node scripts/gen-icon.mjs            # 生成全部 PNG + 预览 + SVG
 *   node scripts/gen-icon.mjs --no-svg   # 只生成 PNG 与预览
 *   node scripts/gen-icon.mjs --out <root>  # 写入指定工程根（测试用）
 * ============================================================================
 */
import { deflateSync, inflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const outIdx = argv.indexOf('--out');
const OUT_ROOT = outIdx >= 0 && argv[outIdx + 1] ? resolve(argv[outIdx + 1]) : ROOT;
const SOURCE_FILE = join(ROOT, '../../../docs/assets/modelstack/logo-orbit-source.png');

const S = 1024;
const TILE_RADIUS = 224; // 1024 设计口径圆角（256 输出对应 56）

// ---------- 基础数学 ----------
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (t) => { const x = clamp01(t); return x * x * (3 - 2 * x); };
const hexRgb = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

const BG_LIGHT = hexRgb('#FFFFFF'); // 源图左上白
const BG_EDGE = hexRgb('#F3F4FF');  // 源图右下淡蓝白
const WHITE = [255, 255, 255];

function sdRoundRect(px, py, cx, cy, hw, hh, r) {
  const qx = Math.abs(px - cx) - hw + r;
  const qy = Math.abs(py - cy) - hh + r;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
}

/** 对角浅白渐变，用于补齐源图四角的透明区，使 background 成为不透明整幅底 */
function bgTint(px, py) {
  const t = smooth(clamp01(((px + py) / S - 0.25) / 0.5));
  return mix(BG_LIGHT, BG_EDGE, t);
}

// ---------- PNG 解码 / 编码 ----------
/** 解码 8bit RGBA 非隔行 PNG */
function decodePng(buf) {
  let off = 8, w = 0, h = 0, depth = 0, type = 0;
  const idat = [];
  while (off < buf.length) {
    const len = buf.readUInt32BE(off);
    const kind = buf.toString('ascii', off + 4, off + 8);
    const data = buf.subarray(off + 8, off + 8 + len);
    if (kind === 'IHDR') {
      w = data.readUInt32BE(0); h = data.readUInt32BE(4); depth = data[8]; type = data[9];
    } else if (kind === 'IDAT') {
      idat.push(data);
    } else if (kind === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  if (depth !== 8 || type !== 6) throw new Error('decodePng 仅支持 8bit RGBA');
  const raw = inflateSync(Buffer.concat(idat));
  const stride = w * 4;
  const px = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    const rs = y * (stride + 1) + 1;
    for (let x = 0; x < stride; x++) {
      const v = raw[rs + x];
      const a = x >= 4 ? px[y * stride + x - 4] : 0;
      const b = y > 0 ? px[(y - 1) * stride + x] : 0;
      const c = (x >= 4 && y > 0) ? px[(y - 1) * stride + x - 4] : 0;
      let p;
      if (f === 0) p = v;
      else if (f === 1) p = v + a;
      else if (f === 2) p = v + b;
      else if (f === 3) p = v + ((a + b) >> 1);
      else {
        const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
        p = v + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
      }
      px[y * stride + x] = p & 255;
    }
  }
  return { w, h, px };
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([len, body, crc]);
}
function encodePng(width, height, rgba) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;   // bit depth
  ihdr[9] = 6;   // RGBA
  ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const idat = deflateSync(raw, { level: 9 });
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0))
  ]);
}

function writePng(relPath, size, rgba) {
  const file = join(OUT_ROOT, relPath);
  mkdirSync(dirname(file), { recursive: true });
  const t0 = Date.now();
  const png = encodePng(size, size, rgba);
  writeFileSync(file, png);
  if (outIdx < 0 && relPath.startsWith('entry/')) {
    writeFileSync(join(dirname(SOURCE_FILE), basename(relPath)), png);
  }
  console.log(`[icon] ${relPath}  ${size}x${size}  ${(png.length / 1024).toFixed(1)} KB  ${Date.now() - t0} ms`);
}

// ---------- 位图变换 ----------
/** 面积平均缩放（alpha 加权） */
function resizeRgba(src, sw, sh, dw, dh) {
  const out = Buffer.alloc(dw * dh * 4);
  const sx = sw / dw, sy = sh / dh;
  const xw = [];
  for (let x = 0; x < dw; x++) {
    const x0 = x * sx, x1 = (x + 1) * sx, arr = [];
    for (let s = Math.floor(x0); s < Math.min(sw, Math.ceil(x1)); s++) {
      const wgt = Math.min(x1, s + 1) - Math.max(x0, s);
      if (wgt > 0) arr.push([s, wgt / sx]);
    }
    xw.push(arr);
  }
  const yw = [];
  for (let y = 0; y < dh; y++) {
    const y0 = y * sy, y1 = (y + 1) * sy, arr = [];
    for (let s = Math.floor(y0); s < Math.min(sh, Math.ceil(y1)); s++) {
      const wgt = Math.min(y1, s + 1) - Math.max(y0, s);
      if (wgt > 0) arr.push([s, wgt / sy]);
    }
    yw.push(arr);
  }
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (const [syy, wy] of yw[y]) {
        for (const [sxx, wx] of xw[x]) {
          const o = (syy * sw + sxx) * 4;
          const al = (src[o + 3] / 255) * wx * wy;
          r += src[o] * al; g += src[o + 1] * al; b += src[o + 2] * al; a += al;
        }
      }
      const o = (y * dw + x) * 4;
      if (a <= 0.0001) {
        out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0;
      } else {
        out[o] = Math.round(clamp01(r / a / 255) * 255);
        out[o + 1] = Math.round(clamp01(g / a / 255) * 255);
        out[o + 2] = Math.round(clamp01(b / a / 255) * 255);
        out[o + 3] = Math.round(clamp01(a) * 255);
      }
    }
  }
  return out;
}

/** 给位图加圆角遮罩（2×2 超采样） */
function maskRounded(img, size, radius) {
  const out = Buffer.from(img);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let cov = 0;
      for (let j = 0; j < 2; j++) {
        for (let i = 0; i < 2; i++) {
          const d = sdRoundRect(x + (i + 0.5) / 2, y + (j + 0.5) / 2, size / 2, size / 2, size / 2, size / 2, radius);
          cov += smooth(0.5 - d / 0.55);
        }
      }
      cov /= 4;
      const o = (y * size + x) * 4;
      out[o + 3] = Math.round(out[o + 3] * cov);
    }
  }
  return out;
}

/** 源图合成到不透明浅紫渐变底（补齐四角透明区） */
function buildBackground(src) {
  const out = Buffer.alloc(S * S * 4);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const o = (y * S + x) * 4;
      const a = src[o + 3] / 255;
      const t = bgTint(x, y);
      out[o] = Math.round(src[o] * a + t[0] * (1 - a));
      out[o + 1] = Math.round(src[o + 1] * a + t[1] * (1 - a));
      out[o + 2] = Math.round(src[o + 2] * a + t[2] * (1 - a));
      out[o + 3] = 255;
    }
  }
  return out;
}

// ============================================================================
// 预览板（1600×940 浅色桌面底）：纯 Node 绘制，含 5×7 点阵标签
// ============================================================================
const FONT = {
  A: ['.###.', '#...#', '#...#', '#####', '#...#', '#...#', '#...#'],
  B: ['####.', '#...#', '#...#', '####.', '#...#', '#...#', '####.'],
  C: ['.###.', '#...#', '#....', '#....', '#....', '#...#', '.###.'],
  D: ['####.', '#...#', '#...#', '#...#', '#...#', '#...#', '####.'],
  E: ['#####', '#....', '#....', '####.', '#....', '#....', '#####'],
  F: ['#####', '#....', '#....', '####.', '#....', '#....', '#....'],
  G: ['.###.', '#...#', '#....', '#.###', '#...#', '#...#', '.###.'],
  H: ['#...#', '#...#', '#...#', '#####', '#...#', '#...#', '#...#'],
  I: ['#####', '..#..', '..#..', '..#..', '..#..', '..#..', '#####'],
  J: ['..###', '...#.', '...#.', '...#.', '#..#.', '#..#.', '.##..'],
  K: ['#...#', '#..#.', '#.#..', '##...', '#.#..', '#..#.', '#...#'],
  L: ['#....', '#....', '#....', '#....', '#....', '#....', '#####'],
  M: ['#...#', '##.##', '#.#.#', '#.#.#', '#...#', '#...#', '#...#'],
  N: ['#...#', '##..#', '#.#.#', '#..##', '#...#', '#...#', '#...#'],
  O: ['.###.', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'],
  P: ['####.', '#...#', '#...#', '####.', '#....', '#....', '#....'],
  Q: ['.###.', '#...#', '#...#', '#...#', '#.#.#', '#..#.', '.##.#'],
  R: ['####.', '#...#', '#...#', '####.', '#.#.#', '#..#.', '#...#'],
  S: ['.####', '#....', '#....', '.###.', '....#', '....#', '####.'],
  T: ['#####', '..#..', '..#..', '..#..', '..#..', '..#..', '..#..'],
  U: ['#...#', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'],
  V: ['#...#', '#...#', '#...#', '#...#', '#...#', '.#.#.', '..#..'],
  W: ['#...#', '#...#', '#...#', '#.#.#', '#.#.#', '##.##', '#...#'],
  X: ['#...#', '#...#', '.#.#.', '..#..', '.#.#.', '#...#', '#...#'],
  Y: ['#...#', '#...#', '.#.#.', '..#..', '..#..', '..#..', '..#..'],
  Z: ['#####', '....#', '...#.', '..#..', '.#...', '#....', '#####'],
  '0': ['.###.', '#...#', '#..##', '#.#.#', '##..#', '#...#', '.###.'],
  '1': ['..#..', '.##..', '..#..', '..#..', '..#..', '..#..', '.###.'],
  '2': ['.###.', '#...#', '....#', '...#.', '..#..', '.#...', '#####'],
  '3': ['####.', '....#', '....#', '.###.', '....#', '....#', '####.'],
  '4': ['...#.', '..##.', '.#.#.', '#..#.', '#####', '...#.', '...#.'],
  '5': ['#####', '#....', '####.', '....#', '....#', '#...#', '.###.'],
  '6': ['..##.', '.#...', '#....', '####.', '#...#', '#...#', '.###.'],
  '7': ['#####', '....#', '...#.', '..#..', '.#...', '.#...', '.#...'],
  '8': ['.###.', '#...#', '#...#', '.###.', '#...#', '#...#', '.###.'],
  '9': ['.###.', '#...#', '#...#', '.####', '....#', '...#.', '.##..'],
  '#': ['.#.#.', '.#.#.', '#####', '.#.#.', '#####', '.#.#.', '.#.#.'],
  '/': ['....#', '....#', '...#.', '..#..', '.#...', '#....', '#....'],
  '+': ['.....', '..#..', '..#..', '#####', '..#..', '..#..', '.....'],
  '%': ['##..#', '##.#.', '...#.', '..#..', '.#...', '.#.##', '#..##'],
  '(': ['...#.', '..#..', '.#...', '.#...', '.#...', '..#..', '...#.'],
  ')': ['.#...', '..#..', '...#.', '...#.', '...#.', '..#..', '.#...'],
  '.': ['.....', '.....', '.....', '.....', '.....', '.##..', '.##..'],
  '-': ['.....', '.....', '.....', '#####', '.....', '.....', '.....'],
  ':': ['.....', '.##..', '.##..', '.....', '.##..', '.##..', '.....'],
  ' ': ['.....', '.....', '.....', '.....', '.....', '.....', '.....']
};

function textWidth(str, scale) {
  let n = 0;
  for (const ch of str) n += (ch === ' ' ? 4 : 6) * scale;
  return Math.max(0, n - scale);
}

function drawText(dst, dw, dh, str, x, y, scale, rgb, alpha = 1) {
  let cx = x;
  for (const ch of str) {
    const glyph = FONT[ch] || FONT[' '];
    const adv = (ch === ' ' ? 4 : 6) * scale;
    for (let row = 0; row < 7; row++) {
      for (let col = 0; col < 5; col++) {
        if (glyph[row][col] !== '#') continue;
        const px0 = Math.round(cx + col * scale);
        const py0 = Math.round(y + row * scale);
        for (let yy = 0; yy < scale; yy++) {
          for (let xx = 0; xx < scale; xx++) {
            const X = px0 + xx, Y = py0 + yy;
            if (X < 0 || Y < 0 || X >= dw || Y >= dh) continue;
            const o = (Y * dw + X) * 4;
            dst[o] = Math.round(rgb[0] * alpha + dst[o] * (1 - alpha));
            dst[o + 1] = Math.round(rgb[1] * alpha + dst[o + 1] * (1 - alpha));
            dst[o + 2] = Math.round(rgb[2] * alpha + dst[o + 2] * (1 - alpha));
            dst[o + 3] = 255;
          }
        }
      }
    }
    cx += adv;
  }
}

/** 在目标上绘制圆角矩形（直通 alpha 合成） */
function drawRoundRect(dst, dw, dh, x, y, w, h, r, rgb, alpha = 1) {
  const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(dw, Math.ceil(x + w)), y1 = Math.min(dh, Math.ceil(y + h));
  for (let yy = y0; yy < y1; yy++) {
    for (let xx = x0; xx < x1; xx++) {
      const d = sdRoundRect(xx + 0.5, yy + 0.5, x + w / 2, y + h / 2, w / 2, h / 2, r);
      const cov = smooth(0.5 - d / 1.2) * alpha;
      if (cov <= 0) continue;
      const o = (yy * dw + xx) * 4;
      dst[o] = Math.round(rgb[0] * cov + dst[o] * (1 - cov));
      dst[o + 1] = Math.round(rgb[1] * cov + dst[o + 1] * (1 - cov));
      dst[o + 2] = Math.round(rgb[2] * cov + dst[o + 2] * (1 - cov));
      dst[o + 3] = 255;
    }
  }
}

/** 圆角矩形投影：向外羽化的软阴影 */
function drawShadow(dst, dw, dh, x, y, w, h, r, blur, rgb, alpha) {
  const pad = Math.ceil(blur * 2.2);
  const x0 = Math.max(0, Math.floor(x - pad)), y0 = Math.max(0, Math.floor(y - pad));
  const x1 = Math.min(dw, Math.ceil(x + w + pad)), y1 = Math.min(dh, Math.ceil(y + h + pad));
  for (let yy = y0; yy < y1; yy++) {
    for (let xx = x0; xx < x1; xx++) {
      const d = sdRoundRect(xx + 0.5, yy + 0.5, x + w / 2, y + h / 2, w / 2, h / 2, r);
      const a = alpha * (1 - smooth(clamp01(d / (blur * 2.0))));
      if (a <= 0) continue;
      const o = (yy * dw + xx) * 4;
      dst[o] = Math.round(rgb[0] * a + dst[o] * (1 - a));
      dst[o + 1] = Math.round(rgb[1] * a + dst[o + 1] * (1 - a));
      dst[o + 2] = Math.round(rgb[2] * a + dst[o + 2] * (1 - a));
      dst[o + 3] = 255;
    }
  }
}

/** 直通 alpha 图像 blit 到不透明画布 */
function blit(dst, dw, dh, src, sw, sh, x0, y0) {
  for (let y = 0; y < sh; y++) {
    const ty = y0 + y;
    if (ty < 0 || ty >= dh) continue;
    for (let x = 0; x < sw; x++) {
      const tx = x0 + x;
      if (tx < 0 || tx >= dw) continue;
      const s = (y * sw + x) * 4;
      const a = src[s + 3] / 255;
      if (a <= 0) continue;
      const d = (ty * dw + tx) * 4;
      dst[d] = Math.round(src[s] * a + dst[d] * (1 - a));
      dst[d + 1] = Math.round(src[s + 1] * a + dst[d + 1] * (1 - a));
      dst[d + 2] = Math.round(src[s + 2] * a + dst[d + 2] * (1 - a));
      dst[d + 3] = 255;
    }
  }
}

function writePreview(source, background) {
  const W = 1600, H = 940;
  const sheet = Buffer.alloc(W * H * 4);
  const cTop = hexToRgb255('#FBF9FF');
  const cBot = hexToRgb255('#EDE7F8');
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const t = y / H;
      let r = cTop[0] + (cBot[0] - cTop[0]) * t;
      let g = cTop[1] + (cBot[1] - cTop[1]) * t;
      let b = cTop[2] + (cBot[2] - cTop[2]) * t;
      const gx = x % 40, gy = y % 40;
      const dd = Math.hypot(gx - 20, gy - 20);
      const dotAlpha = 0.05 * smooth(1.5 - dd);
      r = r * (1 - dotAlpha) + 95 * dotAlpha; g = g * (1 - dotAlpha) + 70 * dotAlpha; b = b * (1 - dotAlpha) + 150 * dotAlpha;
      const o = (y * W + x) * 4;
      sheet[o] = Math.round(r); sheet[o + 1] = Math.round(g); sheet[o + 2] = Math.round(b); sheet[o + 3] = 255;
    }
  }

  const ink = hexToRgb255('#5B3FA8');
  const body = hexToRgb255('#615B7A');
  const muted = hexToRgb255('#8E87A8');
  const shadowRgb = hexToRgb255('#281A4A');
  const palette = ['#5A5BE0', '#6667EB', '#C7C8F7', '#F3F4FF'];

  drawText(sheet, W, H, 'INFINILLM', 88, 54, 4, ink);
  drawText(sheet, W, H, 'LOCAL MODEL RUNTIME', 88, 96, 2, muted);
  for (let i = 0; i < palette.length; i++) {
    drawRoundRect(sheet, W, H, 1336 + i * 46, 52, 32, 32, 9, hexToRgb255(palette[i]), 1);
  }
  const paletteLine = 'BLUE 1447F2   SKY 2BA8FF   SOFT F3F4FF   WHITE FFFFFF';
  drawText(sheet, W, H, paletteLine, 1512 - textWidth(paletteLine, 2), 96, 2, muted);
  drawRoundRect(sheet, W, H, 88, 132, 1424, 2, 1, ink, 0.13);

  const tileRadius = (size) => size * (TILE_RADIUS / S);
  const bgAt = (size, rounded) => {
    const img = resizeRgba(background, S, S, size, size);
    return rounded ? maskRounded(img, size, tileRadius(size)) : img;
  };
  const sourceAt = (size) => resizeRgba(source.px, source.w, source.h, size, size);

  // 左列：512 layered 真实合成（系统遮罩模拟）
  const heroSize = 512, heroX = 88, heroY = 174;
  drawShadow(sheet, W, H, heroX - 4, heroY + 16, heroSize + 8, heroSize, 14, 46, shadowRgb, 0.24);
  blit(sheet, W, H, bgAt(heroSize, true), heroSize, heroSize, heroX, heroY);
  drawText(sheet, W, H, 'APP ICON / 512 LAYERED + SYSTEM MASK (SIM)', heroX, heroY + heroSize + 24, 2, body);
  drawText(sheet, W, H, 'BACKGROUND.PNG + FOREGROUND.PNG', heroX, heroY + heroSize + 52, 2, muted);
  drawText(sheet, W, H, 'SOURCE / LOGO-ORBIT-SOURCE.PNG 1024', heroX, heroY + heroSize + 80, 2, muted);
  drawText(sheet, W, H, 'INFINITY LOOP   BLUE GRADIENT ON WHITE', heroX, heroY + heroSize + 108, 2, muted);

  // 分层解剖：背景 / 前景（透明）/ 合成
  const anatY = 832, anatS = 56, anatX = [88, 196, 304];
  const anatLabels = ['BG', 'FG', 'BG+FG'];
  const bgSmall = maskRounded(resizeRgba(background, S, S, anatS, anatS), anatS, 13);
  const fgSmall = Buffer.alloc(anatS * anatS * 4); // 透明前景
  const compSmall = maskRounded(resizeRgba(background, S, S, anatS, anatS), anatS, 13);
  for (let i = 0; i < 3; i++) drawRoundRect(sheet, W, H, anatX[i], anatY, anatS, anatS, 13, hexToRgb255('#2A1D4D'), 0.92);
  blit(sheet, W, H, bgSmall, anatS, anatS, anatX[0], anatY);
  blit(sheet, W, H, fgSmall, anatS, anatS, anatX[1], anatY);
  blit(sheet, W, H, compSmall, anatS, anatS, anatX[2], anatY);
  for (let i = 0; i < 3; i++) drawText(sheet, W, H, anatLabels[i], anatX[i], anatY + anatS + 8, 2, muted);

  // 中列：brand_logo 256
  const brandSize = 256, brandX = 700, brandY = 174;
  const brandFile = decodePng(readFileSync(join(OUT_ROOT, 'entry/src/main/resources/base/media/brand_logo.png')));
  drawShadow(sheet, W, H, brandX - 4, brandY + 10, brandSize + 8, brandSize, 56, 28, shadowRgb, 0.22);
  blit(sheet, W, H, brandFile.px, brandFile.w, brandFile.h, brandX, brandY);
  drawText(sheet, W, H, 'BRAND LOGO / 256 ROUNDED TILE', brandX, brandY + brandSize + 18, 2, body);

  drawText(sheet, W, H, 'BRAND LOGO SIZES', brandX, 494, 2, muted);
  let bx = 700;
  for (const sz of [96, 64, 48, 32]) {
    const img = resizeRgba(brandFile.px, brandFile.w, brandFile.h, sz, sz);
    const by = 520 + (96 - sz) / 2;
    drawShadow(sheet, W, H, bx, by + Math.max(2, sz * 0.04), sz, sz, Math.max(5, sz * 0.22), Math.max(6, sz * 0.16), shadowRgb, 0.18);
    blit(sheet, W, H, img, sz, sz, bx, by);
    const label = String(sz);
    drawText(sheet, W, H, label, bx + (sz - textWidth(label, 2)) / 2, 630, 2, muted);
    bx += sz + 26;
  }

  drawText(sheet, W, H, 'LAYERED COMPOSITE SIZES / LIGHT', brandX, 668, 2, muted);
  const sizesTop = 696;
  let ix = 700;
  for (const sz of [128, 64, 48, 32, 24, 16]) {
    const img = bgAt(sz, true);
    const yy = sizesTop + (128 - sz) / 2;
    drawShadow(sheet, W, H, ix, yy + Math.max(2, sz * 0.04), sz, sz, tileRadius(sz), Math.max(6, sz * 0.16), shadowRgb, 0.20);
    blit(sheet, W, H, img, sz, sz, ix, yy);
    const label = String(sz);
    drawText(sheet, W, H, label, ix + (sz - textWidth(label, 2)) / 2, sizesTop + 128 + 14, 2, muted);
    ix += sz + 24;
  }

  // 右列：深色桌面面板
  const panelX = 1220, panelY = 174, panelW = 292, panelH = 440;
  drawShadow(sheet, W, H, panelX, panelY + 12, panelW, panelH, 28, 34, shadowRgb, 0.28);
  drawRoundRect(sheet, W, H, panelX, panelY, panelW, panelH, 28, hexToRgb255('#1C1433'), 1);
  for (let y = 0; y < panelH; y++) {
    const a = 0.07 * smooth(1 - y / panelH);
    for (let x = 0; x < panelW; x++) {
      const px = panelX + x, py = panelY + y;
      const d = sdRoundRect(px + 0.5, py + 0.5, panelX + panelW / 2, panelY + panelH / 2, panelW / 2, panelH / 2, 28);
      if (d > 0) continue;
      const o = (py * W + px) * 4;
      sheet[o] = Math.round(255 * a + sheet[o] * (1 - a));
      sheet[o + 1] = Math.round(255 * a + sheet[o + 1] * (1 - a));
      sheet[o + 2] = Math.round(255 * a + sheet[o + 2] * (1 - a));
    }
  }
  drawText(sheet, W, H, 'DARK SURFACE', panelX + 24, panelY + 24, 2, hexToRgb255('#C9B8F5'));

  blit(sheet, W, H, bgAt(128, true), 128, 128, panelX + (panelW - 128) / 2, panelY + 58);
  drawText(sheet, W, H, '128', panelX + (panelW - textWidth('128', 2)) / 2, panelY + 194, 2, hexToRgb255('#9D8DC9'));

  const dBrand = resizeRgba(brandFile.px, brandFile.w, brandFile.h, 64, 64);
  blit(sheet, W, H, dBrand, 64, 64, panelX + (panelW - 64) / 2, panelY + 226);

  const rowX = [panelX + 24, panelX + 112, panelX + 184, panelX + 236];
  const rowSizes = [64, 48, 32, 24];
  for (let i = 0; i < rowSizes.length; i++) {
    const sz = rowSizes[i];
    blit(sheet, W, H, bgAt(sz, true), sz, sz, rowX[i], panelY + 316 + (64 - sz) / 2);
    const label = String(sz);
    drawText(sheet, W, H, label, rowX[i] + (sz - textWidth(label, 2)) / 2, panelY + 394, 2, hexToRgb255('#9D8DC9'));
  }

  drawText(sheet, W, H, 'MARK / INFINITY LOOP', panelX, panelY + panelH + 24, 2, body);
  drawText(sheet, W, H, 'ACCENT / BLUE GRADIENT', panelX, panelY + panelH + 52, 2, body);
  drawText(sheet, W, H, 'SOURCE / 1024 RGBA', panelX, panelY + panelH + 80, 2, muted);
  drawText(sheet, W, H, 'TINT / FFFFFF TO F3F4FF', panelX, panelY + panelH + 108, 2, muted);
  drawText(sheet, W, H, 'NO SHADOW / SYSTEM MASK', panelX, panelY + panelH + 136, 2, muted);

  const file = join(OUT_ROOT, 'docs/assets/app-icon-preview.png');
  mkdirSync(dirname(file), { recursive: true });
  const png = encodePng(W, H, sheet);
  writeFileSync(file, png);
  console.log(`[icon] docs/assets/app-icon-preview.png  ${W}x${H}  ${(png.length / 1024).toFixed(1)} KB`);
  return background;
}

const hexToRgb255 = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};

// ---------- 执行 ----------
const source = decodePng(readFileSync(SOURCE_FILE));
if (source.w !== S || source.h !== S) throw new Error(`源图应为 ${S}x${S}，实际 ${source.w}x${source.h}`);
const background = buildBackground(source.px);
const foreground = Buffer.alloc(S * S * 4); // 透明前景层，视觉由背景层承载

writePng('AppScope/resources/base/media/background.png', S, background);
writePng('AppScope/resources/base/media/foreground.png', S, foreground);
writePng('entry/src/main/resources/base/media/background.png', S, background);
writePng('entry/src/main/resources/base/media/foreground.png', S, foreground);

const tile512 = maskRounded(resizeRgba(source.px, source.w, source.h, 512, 512), 512, TILE_RADIUS / 2);
const tile256 = maskRounded(resizeRgba(source.px, source.w, source.h, 256, 256), 256, TILE_RADIUS / 4);
const mark256 = resizeRgba(source.px, source.w, source.h, 256, 256);
writePng('entry/src/main/resources/base/media/startIcon.png', 512, tile512);
writePng('entry/src/main/resources/base/media/brand_logo.png', 256, tile256);
writePng('entry/src/main/resources/base/media/brand_mark.png', 256, mark256);

writePreview(source, background);
{
  const file = join(OUT_ROOT, 'docs/assets/app-icon-layered.png');
  mkdirSync(dirname(file), { recursive: true });
  const png = encodePng(S, S, background);
  writeFileSync(file, png);
  console.log(`[icon] docs/assets/app-icon-layered.png  ${S}x${S}  ${(png.length / 1024).toFixed(1)} KB`);
}

if (!argv.includes('--no-svg')) {
  try {
    const { generateUiIcons } = await import('./icons/gen-ui-icons.mjs');
    await generateUiIcons({ root: OUT_ROOT });
  } catch (err) {
    console.error('[icon] UI SVG 图标生成失败（可用 --no-svg 跳过）：', err.message);
    process.exitCode = 1;
  }
}
