/*
 * ui-icons.mjs — infiniLLM推理器 的 24×24 单色 UI 图标定义
 * ----------------------------------------------------------------------------
 * 统一口径：
 *  - 画布 24×24，图形有效区约 2.5–21.5；线条 2.0（少量 2.1–2.3 用于视觉补偿），
 *    全部圆头/圆角；面性图标（send/stop/spark/play/pause/eye 瞳孔/gear 齿等）
 *    与线性图标混排，风格统一。
 *  - 全部是填充轮廓（由 svg-kit.mjs 把线转换成面），每个 <path> 显式 fill="#000000"，
 *    不含 stroke、currentColor，保证 ArkUI Image(...).fillColor() 可以整体着色。
 *  - 不含任何第三方商标图形；“连接 WorkBuddy”按钮里的 W 由业务代码用文字绘制。
 */
import {
  arcTube, capsule, circle, paint, ring, roundPoly, roundRect, roundRectRing,
  sparkle, stroke, strokePath
} from './svg-kit.mjs';

const S = 2.0; // 标准线宽

/** 箭头头部：tip 为尖端，dir 为前进方向单位向量 */
function arrowHead(tip, dir, length, spread, w = S) {
  const [dx, dy] = dir;
  const nx = -dy, ny = dx;
  const base = [tip[0] - dx * length, tip[1] - dy * length];
  const w1 = [base[0] + nx * spread, base[1] + ny * spread];
  const w2 = [base[0] - nx * spread, base[1] - ny * spread];
  return stroke([w1, tip, w2], w);
}

/** 眼睛轮廓：上下两段圆弧（端点 (3.8,12) / (20.2,12)，顶点 5.55 / 18.45） */
function eyeOutline() {
  const half = 8.2, sag = 6.45;
  const R = (half * half + sag * sag) / (2 * sag);
  const upCy = 12 - sag + R;
  const loCy = 12 + sag - R;
  const deg = (dy, dx) => (Math.atan2(dy, dx) * 180) / Math.PI;
  const aUpL = deg(12 - upCy, -half);
  const aUpR = deg(12 - upCy, half);
  const aLoL = deg(12 - loCy, -half);
  const aLoR = deg(12 - loCy, half);
  return arcTube(12, upCy, R, S, aUpL, aUpR) + arcTube(12, loCy, R, S, aLoL, aLoR);
}

/** 齿轮：粗环主体 + 8 个圆角梯形齿 */
function gear() {
  const teeth = [];
  for (let k = 0; k < 8; k++) {
    const a = (k * 45 * Math.PI) / 180;
    const cos = Math.cos(a), sin = Math.sin(a);
    const local = [
      [5.7, -1.25], [8.5, -1.25], [8.5, 1.25], [5.7, 1.25]
    ];
    const pts = local.map(([x, y]) => [12 + x * cos - y * sin, 12 + x * sin + y * cos]);
    teeth.push(roundPoly(pts, 0.7));
  }
  return paint(ring(12, 12, 4.4, 3.6), teeth);
}

/** 刷新：单圈箭头（缺口在右上方），箭头位于弧线终点 */
function refresh() {
  const cx = 12, cy = 12.2, r = 7.15;
  const a0 = -58, a1 = 248;
  const a1r = (a1 * Math.PI) / 180;
  const end = [cx + r * Math.cos(a1r), cy + r * Math.sin(a1r)];
  const dir = [-Math.sin(a1r), Math.cos(a1r)];
  const tip = [end[0] + dir[0] * 2.4, end[1] + dir[1] * 2.4];
  return arcTube(cx, cy, r, S, a0, a1) + arrowHead(tip, dir, 3.3, 2.1);
}

export const ICON_VIEWBOX = 24;

/** 图标表：key 即文件名 ic_<key>.svg */
export const ICONS = {
  models: () => paint(
    stroke([[12, 3.4], [20.6, 7.8], [12, 12.2], [3.4, 7.8]], S, true),
    stroke([[3.4, 11.9], [12, 16.3], [20.6, 11.9]], S),
    stroke([[3.4, 16.0], [12, 20.4], [20.6, 16.0]], S)
  ),

  chat: () => paint(
    roundRectRing(12, 10.3, 7.0, 5.4, 2.8, S),
    capsule(8.4, 16.0, 8.4, 19.6, S),
    capsule(8.4, 19.6, 12.0, 16.2, S)
  ),

  connect: () => paint(
    capsule(9.3, 3.5, 9.3, 6.8, S),
    capsule(14.7, 3.5, 14.7, 6.8, S),
    roundRectRing(12, 9.9, 3.7, 3.2, 2.4, S),
    capsule(12, 13.6, 12, 20.4, S)
  ),

  settings: () => gear(),

  download: () => paint(
    capsule(12, 3.4, 12, 15.0, 2.1),
    stroke([[7.5, 10.8], [12, 15.3], [16.5, 10.8]], 2.1),
    stroke([[4.4, 16.4], [4.4, 19.3], [19.6, 19.3], [19.6, 16.4]], S)
  ),

  trash: () => paint(
    capsule(4.6, 6.6, 19.4, 6.6, S),
    stroke([[9.3, 6.6], [9.3, 4.7], [14.7, 4.7], [14.7, 6.6]], S),
    capsule(6.6, 7.2, 6.6, 17.8, S),
    arcTube(9.2, 17.8, 2.6, S, 180, 90),
    capsule(9.2, 20.4, 14.8, 20.4, S),
    arcTube(14.8, 17.8, 2.6, S, 90, 0),
    capsule(17.4, 17.8, 17.4, 7.2, S),
    capsule(10.0, 10.4, 10.0, 16.8, S),
    capsule(14.0, 10.4, 14.0, 16.8, S)
  ),

  refresh: () => paint(refresh()),

  copy: () => paint(
    // 前页（右下）完整圆角框
    roundRectRing(14.8, 14.8, 5.4, 5.4, 2.0, S),
    // 后页（左上）只画露出的部分：左边、底边左段、顶边、右边上段
    arcTube(6.4, 6.4, 2.0, S, 180, 270),
    capsule(6.4, 4.4, 12.0, 4.4, S),
    arcTube(12.0, 6.4, 2.0, S, 270, 360),
    capsule(14.0, 6.4, 14.0, 8.4, S),
    capsule(4.4, 6.4, 4.4, 12.0, S),
    arcTube(6.4, 12.0, 2.0, S, 90, 180),
    capsule(6.4, 14.0, 8.4, 14.0, S)
  ),

  eye: () => paint(
    eyeOutline(),
    circle(12, 12, 3.0)
  ),

  eye_off: () => paint(
    eyeOutline(),
    circle(12, 12, 3.0),
    capsule(4.3, 4.3, 19.7, 19.7, 2.2)
  ),

  check: () => paint(stroke([[4.8, 12.6], [9.7, 17.4], [19.2, 7.0]], 2.3)),

  close: () => paint(
    capsule(6.2, 6.2, 17.8, 17.8, 2.2),
    capsule(17.8, 6.2, 6.2, 17.8, 2.2)
  ),

  send: () => paint(
    // 纸飞机轮廓（闭合折线，圆角连接）+ 中缝折线
    stroke([[20.6, 3.4], [14.3, 20.6], [10.5, 13.2], [3.4, 9.7]], S, true),
    capsule(10.5, 13.2, 20.6, 3.4, S)
  ),

  stop: () => paint(roundRect(6.8, 6.8, 10.4, 10.4, 2.4)),

  spark: () => paint(
    sparkle(10.6, 12.9, 7.2),
    sparkle(18.9, 5.3, 2.6)
  ),

  arrow_right: () => paint(
    capsule(4.0, 12, 19.6, 12, 2.1),
    stroke([[13.6, 6.4], [19.6, 12], [13.6, 17.6]], 2.1)
  ),

  chevron_right: () => paint(stroke([[9.4, 5.3], [16.2, 12], [9.4, 18.7]], 2.2)),

  warning: () => paint(
    stroke([[12, 4.4], [20.0, 18.6], [4.0, 18.6]], S, true),
    capsule(12, 8.6, 12, 13.0, 2.2),
    circle(12, 15.9, 1.35)
  ),

  pause: () => paint(
    roundRect(7.3, 5.0, 3.0, 14.0, 1.5),
    roundRect(13.7, 5.0, 3.0, 14.0, 1.5)
  ),

  play: () => paint(roundPoly([[7.4, 4.9], [19.3, 12], [7.4, 19.1]], 1.9)),

  power: () => paint(
    arcTube(12, 13.0, 6.9, S, -52, 232),
    capsule(12, 3.2, 12, 11.6, S)
  ),

  external: () => paint(
    // 外框（右上角开口）
    capsule(10.4, 5.2, 7.2, 5.2, S),
    arcTube(7.2, 7.6, 2.4, S, 270, 180),
    capsule(4.8, 7.6, 4.8, 16.9, S),
    arcTube(7.2, 16.9, 2.4, S, 180, 90),
    capsule(7.2, 19.3, 15.2, 19.3, S),
    arcTube(15.2, 16.9, 2.4, S, 90, 0),
    capsule(17.6, 16.9, 17.6, 12.6, S),
    // 箭头
    capsule(10.7, 13.7, 20.0, 4.4, S),
    stroke([[14.9, 4.4], [20.0, 4.4], [20.0, 9.5]], S)
  ),

  info: () => paint(
    ring(12, 12, 7.4, S),
    circle(12, 7.8, 1.35),
    capsule(12, 10.9, 12, 16.4, 2.2)
  ),

  shield: () => paint(
    strokePath([12, 3.9], [
      ['L', 19.0, 6.5],
      ['L', 19.0, 11.2],
      ['Q', 18.7, 16.1, 12, 20.3],
      ['Q', 5.3, 16.1, 5.0, 11.2],
      ['L', 5.0, 6.5],
      ['L', 12, 3.9]
    ], S),
    stroke([[8.8, 12.2], [11.1, 14.5], [15.2, 9.9]], S)
  ),

  folder: () => paint(
    arcTube(6.6, 8.0, 2.2, S, 270, 180),
    capsule(4.4, 8.0, 4.4, 16.2, S),
    arcTube(6.6, 16.2, 2.2, S, 180, 90),
    capsule(6.6, 18.4, 17.4, 18.4, S),
    arcTube(17.4, 16.2, 2.2, S, 90, 0),
    capsule(19.6, 16.2, 19.6, 10.1, S),
    arcTube(17.4, 10.1, 2.2, S, 0, 270),
    capsule(17.4, 7.9, 10.9, 7.9, S),
    capsule(10.9, 7.9, 8.9, 5.8, S),
    capsule(8.9, 5.8, 6.6, 5.8, S)
  )
};

/** 所有图标名（不含 ic_ 前缀） */
export const ICON_NAMES = Object.keys(ICONS);
