#!/usr/bin/env node
/*
 * check-ui-icons.mjs — 校验 24×24 单色 UI SVG 图标集（可在主流程/CI 中重复运行）
 * 检查项：文件齐全、SVG 结构合法、24×24、每个 path 只有 fill="#000000"（可被 fillColor 着色）、
 * 无 stroke/currentColor/style/transform、path 只含 M/L/C/Q/Z 绝对坐标、可光栅化且留白充足。
 * 用法：node scripts/icons/check-ui-icons.mjs
 */
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ICON_NAMES } from './ui-icons.mjs';
import { rasterizeSvg } from './rasterize-svg.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const MEDIA = join(ROOT, 'entry/src/main/resources/base/media');
let fail = 0;
const ok = (cond, msg) => {
  console.log((cond ? 'PASS  ' : 'FAIL  ') + msg);
  if (!cond) fail++;
};

const names = ICON_NAMES.map((n) => `ic_${n}.svg`).sort();
let structureBad = [];
let renderBad = [];
for (const file of names) {
  let svg;
  try {
    svg = readFileSync(join(MEDIA, file), 'utf8');
  } catch {
    structureBad.push(`${file}: 文件不存在`);
    continue;
  }
  const pathCount = (svg.match(/<path\b/g) || []).length;
  const checks = [
    ['头部与 24×24 声明', svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">') && svg.trimEnd().endsWith('</svg>')],
    ['只有一个 <svg>', (svg.match(/<svg\b/g) || []).length === 1 && (svg.match(/<\/svg>/g) || []).length === 1],
    ['只含 <path> 子元素', (svg.match(/<[a-zA-Z]/g) || []).length === 1 + pathCount && pathCount > 0],
    ['每个 path 显式 fill="#000000"', pathCount === (svg.match(/fill="#000000"/g) || []).length],
    ['无 stroke/currentColor/style/transform/defs', !/stroke|currentColor|<style|<defs|style=|transform=/i.test(svg)],
    ['path 仅 M/L/C/Q/Z 绝对坐标', (svg.match(/ d="([^"]*)"/g) || []).every((m) => /^[MLCQZ0-9.\-\s]+$/.test(m.slice(4, -1)))],
    ['无 NaN/undefined', !/NaN|undefined|Infinity/.test(svg)]
  ];
  for (const [label, pass] of checks) {
    if (!pass) structureBad.push(`${file}: ${label}`);
  }
  // 可光栅化 + 最小留白（图标单位，24 画布）
  const img = rasterizeSvg(svg, 96, [0, 0, 0], 3);
  let x0 = 96, y0 = 96, x1 = -1, y1 = -1, count = 0;
  for (let y = 0; y < 96; y++) {
    for (let x = 0; x < 96; x++) {
      if (img[(y * 96 + x) * 4 + 3] < 20) continue;
      count++;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
  }
  const unit = 96 / 24;
  const margin = Math.min(x0, y0, 95 - x1, 95 - y1) / unit;
  if (count < 300 || margin < 1.6) renderBad.push(`${file}: 覆盖像素 ${count}，最小留白 ${margin.toFixed(2)}`);
  console.log(`      ${file.padEnd(22)} paths=${pathCount}  bbox=${(x0 / unit).toFixed(1)},${(y0 / unit).toFixed(1)}..${((x1 + 1) / unit).toFixed(1)},${((y1 + 1) / unit).toFixed(1)}  fill 单色 ✓`);
}
ok(names.length === 25, `UI SVG 图标数量 = ${names.length}（期望 25）`);
ok(structureBad.length === 0, '结构/着色属性校验' + (structureBad.length ? '：' + structureBad.join(' | ') : ''));
ok(renderBad.length === 0, '光栅化非空与留白校验' + (renderBad.length ? '：' + renderBad.join(' | ') : ''));
ok(existsSync(join(ROOT, '../../../docs/assets/modelstack/ic_workbuddy.png')), 'WorkBuddy 实际应用图标存在（仅用于标识第三方接入，来源见 licenses/README.md）');
console.log(fail === 0 ? '\nUI ICON CHECKS PASSED' : `\n${fail} CHECK(S) FAILED`);
process.exitCode = fail ? 1 : 0;
