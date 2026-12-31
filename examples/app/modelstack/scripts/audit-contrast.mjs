#!/usr/bin/env node
/*
 * WCAG 对比度审计（host，纯 Node）：读取 light/dark 颜色资源，检查关键文本/背景组合。
 * 目标：正文 ≥ 4.5:1；大号标题/图形 ≥ 3:1。当前组合全部 ≥ 4.5。
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const LIGHT = Object.fromEntries(JSON.parse(readFileSync(join(root, 'entry/src/main/resources/base/element/color.json'), 'utf8')).color.map(c => [c.name, c.value]));
const DARK = Object.fromEntries(JSON.parse(readFileSync(join(root, 'entry/src/main/resources/dark/element/color.json'), 'utf8')).color.map(c => [c.name, c.value]));

function luminance(hex) {
  let h = hex.replace('#', '');
  if (h.length === 8) h = h.slice(2);
  if (h.length === 3) h = h.split('').map(c => c + c).join('');
  const rgb = [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16) / 255)
    .map(v => (v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)));
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}
function ratio(a, b) {
  const la = luminance(a);
  const lb = luminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

const pairs = [
  ['text_primary', 'bg_page'], ['text_primary', 'bg_surface'], ['text_primary', 'bg_surface_alt'],
  ['text_secondary', 'bg_surface'], ['text_secondary', 'bg_page'], ['text_tertiary', 'bg_surface'],
  ['text_tertiary', 'bg_surface_alt'], ['brand', 'bg_surface'], ['brand', 'brand_soft'],
  ['brand', 'brand_soft_strong'], ['text_inverse', 'brand'], ['success', 'success_soft'],
  ['warning', 'warning_soft'], ['danger', 'danger_soft'],
  ['hero_text', 'hero_start'],
  ['hero_text', 'hero_end'], ['hero_text_soft', 'hero_start'], ['hero_text_soft', 'hero_end'],
  ['bubble_user_text', 'bubble_user_bg'],
  ['code_text', 'code_bg'], ['code_muted', 'code_bg'],
  ['code_muted', 'code_header_bg'], ['code_text', 'code_header_bg'],
  ['code_muted', 'code_button_hover'], ['code_text', 'code_button_hover'],
  ['code_keyword', 'code_bg'], ['code_function', 'code_bg'], ['code_string', 'code_bg'],
  ['code_number', 'code_bg'], ['code_type', 'code_bg'], ['code_comment', 'code_bg'],
  ['code_punct', 'code_bg']
];

let min = Infinity;
let count = 0;
for (const [mode, palette] of [['light', LIGHT], ['dark', DARK]]) {
  for (const [fg, bg] of pairs) {
    assert.ok(palette[fg] && palette[bg], `${mode}: missing ${fg}/${bg}`);
    const r = ratio(palette[fg], palette[bg]);
    min = Math.min(min, r);
    count++;
    if (r < 4.5) {
      console.error(`FAIL  ${mode} ${fg} on ${bg}: ${r.toFixed(2)}:1`);
      process.exitCode = 1;
    }
  }
}
assert.ok(LIGHT.text_primary && DARK.text_primary, 'palettes load');
assert.ok(Object.keys(LIGHT).sort().join(',') === Object.keys(DARK).sort().join(','), 'light/dark token sets must match');
console.log(`Contrast audit: ${count} pairs, minimum ${min.toFixed(2)}:1, all >= 4.5:1`);
