#!/usr/bin/env node
/*
 * gen-ui-icons.mjs — 生成infiniLLM推理器 24×24 单色 UI 图标（SVG）与预览板
 * ----------------------------------------------------------------------------
 * 输出：
 *   entry/src/main/resources/base/media/ic_<name>.svg   25 个图标
 *   docs/assets/ui-icons-preview.png                     预览板（1280×1070）
 *
 * 每个 SVG：
 *   <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">
 *     <path fill="#000000" d="..."/>
 *   </svg>
 * 纯填充路径（线条已在 svg-kit.mjs 中转为面），没有 stroke、没有 currentColor，
 * 所有 path 都显式写 fill="#000000"，供 ArkUI `Image($r('app.media.ic_x')).fillColor(...)`
 * 整体着色（HarmonyOS 的 fillColor 只对 SVG 生效；实际渲染效果需在设备上查看）。
 *
 * 用法：node scripts/icons/gen-ui-icons.mjs    （或直接运行 scripts/gen-icon.mjs 一并生成）
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { deflateSync } from 'node:zlib';
import { ICONS } from './ui-icons.mjs';
import { rasterizeSvg } from './rasterize-svg.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '../..');
const MEDIA = 'entry/src/main/resources/base/media';

export function svgFor(name) {
  const elements = ICONS[name]();
  const paths = elements.map((el) => (
    el.evenodd
      ? `  <path fill="#000000" fill-rule="evenodd" d="${el.d}"/>`
      : `  <path fill="#000000" d="${el.d}"/>`
  )).join('\n');
  return `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">\n${paths}\n</svg>\n`;
}

// ---------------------------------------------------------------------------
// 预览板绘制工具（与 gen-icon.mjs 相同的 5×7 点阵字，独立实现保持本脚本可单跑）
// ---------------------------------------------------------------------------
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
  J: ['..###', '...#.', '...#.', '...#.', '...#.', '#..#.', '.##..'],
  K: ['#...#', '#..#.', '#.#..', '##...', '#.#..', '#..#.', '#...#'],
  L: ['#....', '#....', '#....', '#....', '#....', '#....', '#####'],
  M: ['#...#', '##.##', '#.#.#', '#.#.#', '#...#', '#...#', '#...#'],
  N: ['#...#', '##..#', '#.#.#', '#..##', '#...#', '#...#', '#...#'],
  O: ['.###.', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'],
  P: ['####.', '#...#', '#...#', '####.', '#....', '#....', '#....'],
  Q: ['.###.', '#...#', '#...#', '#...#', '#.#.#', '#..#.', '.##.#'],
  R: ['####.', '#...#', '#...#', '####.', '#.#..', '#..#.', '#...#'],
  S: ['.####', '#....', '#....', '.###.', '....#', '....#', '####.'],
  T: ['#####', '..#..', '..#..', '..#..', '..#..', '..#..', '..#..'],
  U: ['#...#', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'],
  V: ['#...#', '#...#', '#...#', '#...#', '#...#', '.#.#.', '..#..'],
  W: ['#...#', '#...#', '#...#', '#.#.#', '#.#.#', '##.##', '#...#'],
  X: ['#...#', '#...#', '.#.#.', '..#..', '.#.#.', '#...#', '#...#'],
  Y: ['#...#', '#...#', '.#.#.', '..#..', '..#..', '..#..', '..#..'],
  Z: ['#####', '....#', '...#.', '..#..', '.#...', '#....', '#####'],
  0: ['.###.', '#...#', '#..##', '#.#.#', '##..#', '#...#', '.###.'],
  1: ['..#..', '.##..', '..#..', '..#..', '..#..', '..#..', '.###.'],
  2: ['.###.', '#...#', '....#', '...#.', '..#..', '.#...', '#####'],
  3: ['####.', '....#', '....#', '.###.', '....#', '....#', '####.'],
  4: ['...#.', '..##.', '.#.#.', '#..#.', '#####', '...#.', '...#.'],
  5: ['#####', '#....', '####.', '....#', '....#', '#...#', '.###.'],
  6: ['..##.', '.#...', '#....', '####.', '#...#', '#...#', '.###.'],
  7: ['#####', '....#', '...#.', '..#..', '.#...', '.#...', '.#...'],
  8: ['.###.', '#...#', '#...#', '.###.', '#...#', '#...#', '.###.'],
  9: ['.###.', '#...#', '#...#', '.####', '....#', '...#.', '.##..'],
  '_': ['.....', '.....', '.....', '.....', '.....', '.....', '#####'],
  '#': ['.#.#.', '.#.#.', '#####', '.#.#.', '#####', '.#.#.', '.#.#.'],
  '/': ['....#', '....#', '...#.', '..#..', '.#...', '#....', '#....'],
  '+': ['.....', '..#..', '..#..', '#####', '..#..', '..#..', '.....'],
  '.': ['.....', '.....', '.....', '.....', '.....', '.##..', '.##..'],
  ':': ['.....', '.##..', '.##..', '.....', '.##..', '.##..', '.....'],
  ' ': ['.....', '.....', '.....', '.....', '.....', '.....', '.....']
};

const hexRgb = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (t) => { const x = clamp01(t); return x * x * (3 - 2 * x); };
const sdRoundRect = (px, py, cx, cy, hw, hh, r) => {
  const qx = Math.abs(px - cx) - hw + r;
  const qy = Math.abs(py - cy) - hh + r;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
};

function drawRoundRect(dst, dw, dh, x, y, w, h, r, rgb, alpha = 1) {
  const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(dw, Math.ceil(x + w)), y1 = Math.min(dh, Math.ceil(y + h));
  for (let yy = y0; yy < y1; yy++) {
    for (let xx = x0; xx < x1; xx++) {
      const cov = smooth(0.5 - sdRoundRect(xx + 0.5, yy + 0.5, x + w / 2, y + h / 2, w / 2, h / 2, r) / 1.2) * alpha;
      if (cov <= 0) continue;
      const o = (yy * dw + xx) * 4;
      dst[o] = Math.round(rgb[0] * cov + dst[o] * (1 - cov));
      dst[o + 1] = Math.round(rgb[1] * cov + dst[o + 1] * (1 - cov));
      dst[o + 2] = Math.round(rgb[2] * cov + dst[o + 2] * (1 - cov));
      dst[o + 3] = 255;
    }
  }
}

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
        const px0 = Math.round(cx + col * scale), py0 = Math.round(y + row * scale);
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
  ihdr[8] = 8; ihdr[9] = 6;
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', deflateSync(raw, { level: 9 })),
    pngChunk('IEND', Buffer.alloc(0))
  ]);
}

// ---------------------------------------------------------------------------
// 预览板
// ---------------------------------------------------------------------------
const TINTS = {
  brand: [13, 122, 108],
  ink: [21, 35, 31],
  muted: [125, 145, 139],
  white: [255, 255, 255],
  amber: [214, 138, 31],
  panel: [11, 33, 30]
};

function writeUiPreview(svgByName, outRoot) {
  const W = 1280, H = 1070;
  const sheet = Buffer.alloc(W * H * 4);
  const cTop = hexRgb('#F8FBFA'), cBot = hexRgb('#E4EEEC');
  const ink = hexRgb('#0B5B52'), body = hexRgb('#51635E'), soft = hexRgb('#82968F');
  const shadowRgb = hexRgb('#0E2A26');
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const t = y / H;
      let r = cTop[0] + (cBot[0] - cTop[0]) * t;
      let g = cTop[1] + (cBot[1] - cTop[1]) * t;
      let b = cTop[2] + (cBot[2] - cTop[2]) * t;
      const d1 = Math.hypot((x - 120) * 0.8, y - 40) / 760;
      const a1 = 0.10 * smooth(1 - d1);
      r = r * (1 - a1) + 13 * a1; g = g * (1 - a1) + 122 * a1; b = b * (1 - a1) + 108 * a1;
      const d2 = Math.hypot((x - 1220) * 0.8, y - 1040) / 700;
      const a2 = 0.07 * smooth(1 - d2);
      r = r * (1 - a2) + 214 * a2; g = g * (1 - a2) + 138 * a2; b = b * (1 - a2) + 31 * a2;
      const gx = x % 40, gy = y % 40;
      const dotAlpha = 0.05 * smooth(1.5 - Math.hypot(gx - 20, gy - 20));
      r = r * (1 - dotAlpha) + 11 * dotAlpha; g = g * (1 - dotAlpha) + 91 * dotAlpha; b = b * (1 - dotAlpha) + 82 * dotAlpha;
      const o = (y * W + x) * 4;
      sheet[o] = Math.round(r); sheet[o + 1] = Math.round(g); sheet[o + 2] = Math.round(b); sheet[o + 3] = 255;
    }
  }

  // 页眉
  drawText(sheet, W, H, 'UI ICONS / 24 X 24', 60, 42, 4, ink);
  drawText(sheet, W, H, 'SINGLE FILL #000000 / NO STROKE / FILLCOLOR READY', 60, 84, 2, soft);
  const swatch = ['#0D7A6C', '#15231F', '#7D918B', '#D68A1F', '#FFFFFF'];
  for (let i = 0; i < swatch.length; i++) drawRoundRect(sheet, W, H, 1060 + i * 34, 42, 26, 26, 8, hexRgb(swatch[i]), 1);
  const pal = 'BRAND / INK / SOFT / AMBER / WHITE';
  drawText(sheet, W, H, pal, 1220 - textWidth(pal, 2), 84, 2, soft);
  drawRoundRect(sheet, W, H, 60, 114, 1160, 2, 1, ink, 0.13);

  // 图标卡片：5 列 × 5 行
  const names = Object.keys(ICONS);
  const cardW = 220, cardH = 146, gapX = 15, gapY = 14, left = 60, top = 138;
  // 预渲染各尺寸/颜色缓存（同名重新用 rasterizeSvg 从 SVG 文本渲染，验证真实生成物）
  const render = (name, size, rgb, ss = 5) => rasterizeSvg(svgByName[name], size, rgb, ss);
  for (let i = 0; i < names.length; i++) {
    const name = names[i];
    const col = i % 5, row = Math.floor(i / 5);
    const cx = left + col * (cardW + gapX), cy = top + row * (cardH + gapY);
    drawShadow(sheet, W, H, cx, cy + 4, cardW, cardH, 18, 14, shadowRgb, 0.16);
    drawRoundRect(sheet, W, H, cx, cy, cardW, cardH, 18, [255, 255, 255], 1);
    blit(sheet, W, H, render(name, 40, TINTS.brand), 40, 40, cx + 16, cy + 20);
    blit(sheet, W, H, render(name, 24, TINTS.ink), 24, 24, cx + 70, cy + 28);
    blit(sheet, W, H, render(name, 16, TINTS.muted), 16, 16, cx + 104, cy + 32);
    // 右侧：琥珀色圆底上的白色小图标
    drawRoundRect(sheet, W, H, cx + cardW - 44, cy + 18, 28, 28, 9, TINTS.amber, 1);
    blit(sheet, W, H, render(name, 18, TINTS.white), 18, 18, cx + cardW - 44 + 5, cy + 18 + 5);
    drawText(sheet, W, H, `IC_${name.toUpperCase()}`, cx + 16, cy + 80, 2, ink);
    drawText(sheet, W, H, '40 / 24 / 16 / 18', cx + 16, cy + 106, 2, soft);
  }

  // 底部深色条：白色着色演示
  const stripX = 60, stripY = 948, stripW = 1160, stripH = 66;
  drawShadow(sheet, W, H, stripX, stripY + 6, stripW, stripH, 18, 16, shadowRgb, 0.20);
  drawRoundRect(sheet, W, H, stripX, stripY, stripW, stripH, 18, TINTS.panel, 1);
  drawText(sheet, W, H, 'WHITE ON DARK', stripX + 20, stripY + 26, 2, hexRgb('#9FC5BE'));
  let fx = stripX + 20 + textWidth('WHITE ON DARK', 2) + 24;
  for (const name of names) {
    blit(sheet, W, H, render(name, 22, TINTS.white), 22, 22, fx, stripY + 22);
    fx += 22 + 13;
  }

  const file = join(outRoot, 'docs/assets/ui-icons-preview.png');
  mkdirSync(dirname(file), { recursive: true });
  const png = encodePng(W, H, sheet);
  writeFileSync(file, png);
  console.log(`[ui-icons] docs/assets/ui-icons-preview.png  ${W}x${H}  ${(png.length / 1024).toFixed(1)} KB`);
}

/**
 * 生成所有 UI SVG 与预览板。
 * @param {{ root?: string, preview?: boolean }} [opts]
 */
export async function generateUiIcons({ root = ROOT, preview = true } = {}) {
  const dir = join(root, MEDIA);
  mkdirSync(dir, { recursive: true });
  const svgByName = {};
  for (const name of Object.keys(ICONS)) {
    const svg = svgFor(name);
    svgByName[name] = svg;
    writeFileSync(join(dir, `ic_${name}.svg`), svg);
  }
  console.log(`[ui-icons] 写入 ${Object.keys(ICONS).length} 个 SVG -> ${MEDIA}/ic_*.svg`);
  if (preview) writeUiPreview(svgByName, root);
  return { count: Object.keys(ICONS).length, names: Object.keys(ICONS) };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  generateUiIcons({}).catch((err) => {
    console.error(err);
    process.exitCode = 1;
  });
}
