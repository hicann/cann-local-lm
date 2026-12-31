#!/usr/bin/env node
/**
 * 从 logo 矢量源图派生状态栏托盘白/黑单色 SVG。
 *
 * 源图：scripts/assets/logo-orbit-source.svg（512×512，斜向交织的缎带式无限符号 + 白色圆角底，
 *        class="mark" 的轮廓由真实 logo PNG 精确矢量化得到，与正真的 logo 完全一致）。
 * 托盘图标须为透明底纯色，故：
 *   - 去除背景矩形与渐变，只保留 class="mark" 的无限符号主体路径；
 *   - 使用 evenodd 填充（左水滴洞、右菱形洞自动挖空），统一替换为纯白或纯黑；
 *   - viewBox 裁到主体范围，使图形在 24vp 托盘里尽可能饱满。
 *
 * 输出：
 *   entry/src/main/resources/rawfile/tray_white.svg
 *   entry/src/main/resources/rawfile/tray_black.svg
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const SOURCE = join(ROOT, 'scripts/assets/logo-orbit-source.svg');
const OUT_DIR = join(ROOT, 'entry/src/main/resources/rawfile');
const VIEW_BOX = '34 148 445 216';

const src = readFileSync(SOURCE, 'utf8');
const match = src.match(/<path\s+class="mark"[^>]*\bd="([^"]+)"/);
if (match === null) {
  throw new Error('源图缺少 class="mark" 的无限符号路径');
}
const d = match[1].replace(/\s+/g, ' ').trim();

function build(color) {
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="${VIEW_BOX}">`,
    `  <path d="${d}" fill="${color}" fill-rule="evenodd"/>`,
    '</svg>',
    ''
  ].join('\n');
}

writeFileSync(join(OUT_DIR, 'tray_white.svg'), build('#FFFFFF'));
writeFileSync(join(OUT_DIR, 'tray_black.svg'), build('#000000'));
console.log('托盘单色图标已生成：tray_white.svg / tray_black.svg');
