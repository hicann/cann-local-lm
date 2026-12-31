/*
 * svg-kit.mjs — infiniLLM推理器 UI 图标用的“纯填充”矢量构件
 * ----------------------------------------------------------------------------
 * ArkUI 的 Image(...).fillColor() 只会给 SVG 的 fill 着色，不支持 stroke 着色，
 * 所以所有线条都必须转成填充轮廓。这里用零依赖的解析几何把圆、圆角矩形、
 * 圆头线段（胶囊）、圆弧管、圆角多边形、四角星等构件写成闭合子路径。
 *
 * 约定：
 *  - 坐标为 24×24 图标坐标系（y 向下）。
 *  - 所有“并集”构件（胶囊、圆弧管、圆角多边形、星形）的子路径保持视觉顺时针，
 *    因此可以直接放在同一个 <path> 里用默认的 nonzero 规则合并。
 *  - 需要挖孔的构件（圆环、圆角矩形环）单独成 path，并标 evenodd。
 *  - 只输出绝对坐标的 M/L/C/Q/Z，方便 scripts/icons/rasterize-path.mjs 解析。
 */

const KAPPA = 0.5522847498307936; // 四段三次贝塞尔近似圆弧的系数

const fmtNum = (n) => {
  const v = Math.round(n * 100) / 100;
  return Object.is(v, -0) ? '0' : String(v);
};
const P = (x, y) => `${fmtNum(x)} ${fmtNum(y)}`;
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const norm = (x, y) => {
  const l = Math.hypot(x, y) || 1;
  return [x / l, y / l];
};
const rad = (d) => (d * Math.PI) / 180;
const ptOn = (cx, cy, r, deg) => [cx + r * Math.cos(rad(deg)), cy + r * Math.sin(rad(deg))];

/** 顺时针（屏幕上）近似圆弧：从 a0 到 a1（度，可增可减），拆成 ≤90° 的三次贝塞尔 */
function arcSegs(cx, cy, r, a0, a1) {
  const total = a1 - a0;
  const n = Math.max(1, Math.ceil(Math.abs(total) / 90));
  const segs = [];
  let prev = a0;
  for (let i = 1; i <= n; i++) {
    const a = a0 + (total * i) / n;
    const dAng = rad(a - prev);
    const k = (4 / 3) * Math.tan(dAng / 4) * r;
    const p0 = ptOn(0, 0, r, prev);
    const p1 = ptOn(0, 0, r, a);
    const c1 = [p0[0] - k * Math.sin(rad(prev)), p0[1] + k * Math.cos(rad(prev))];
    const c2 = [p1[0] + k * Math.sin(rad(a)), p1[1] - k * Math.cos(rad(a))];
    segs.push(`C${P(c1[0] + cx, c1[1] + cy)} ${P(c2[0] + cx, c2[1] + cy)} ${P(p1[0] + cx, p1[1] + cy)}`);
    prev = a;
  }
  return segs.join('');
}

/** 实心圆（顺时针） */
export function circle(cx, cy, r) {
  const k = KAPPA * r;
  return `M${P(cx, cy - r)}C${P(cx + k, cy - r)} ${P(cx + r, cy - k)} ${P(cx + r, cy)}` +
    `C${P(cx + r, cy + k)} ${P(cx + k, cy + r)} ${P(cx, cy + r)}` +
    `C${P(cx - k, cy + r)} ${P(cx - r, cy + k)} ${P(cx - r, cy)}` +
    `C${P(cx - r, cy - k)} ${P(cx - k, cy - r)} ${P(cx, cy - r)}Z`;
}

/** 实心圆角矩形（顺时针） */
export function roundRect(x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  if (rr <= 0) return `M${P(x, y)}L${P(x + w, y)}L${P(x + w, y + h)}L${P(x, y + h)}Z`;
  const k = KAPPA * rr;
  return `M${P(x + rr, y)}L${P(x + w - rr, y)}` +
    `C${P(x + w - rr + k, y)} ${P(x + w, y + rr - k)} ${P(x + w, y + rr)}` +
    `L${P(x + w, y + h - rr)}C${P(x + w, y + h - rr + k)} ${P(x + w - rr + k, y + h)} ${P(x + w - rr, y + h)}` +
    `L${P(x + rr, y + h)}C${P(x + rr - k, y + h)} ${P(x, y + h - rr + k)} ${P(x, y + h - rr)}` +
    `L${P(x, y + rr)}C${P(x, y + rr - k)} ${P(x + rr - k, y)} ${P(x + rr, y)}Z`;
}

/** 圆头线段（胶囊，视觉顺时针并集）；x1===x2 && y1===y2 时为圆点 */
export function capsule(x1, y1, x2, y2, w) {
  const hw = w / 2;
  if (x1 === x2 && y1 === y2) return circle(x1, y1, hw);
  const dx = x2 - x1, dy = y2 - y1;
  const L = Math.hypot(dx, dy);
  const nx = -dy / L, ny = dx / L;
  const q = [
    [x1 - nx * hw, y1 - ny * hw],
    [x2 - nx * hw, y2 - ny * hw],
    [x2 + nx * hw, y2 + ny * hw],
    [x1 + nx * hw, y1 + ny * hw]
  ];
  return `M${P(q[0][0], q[0][1])}L${P(q[1][0], q[1][1])}L${P(q[2][0], q[2][1])}L${P(q[3][0], q[3][1])}Z` +
    circle(x1, y1, hw) + circle(x2, y2, hw);
}

/** 折线描边（圆头、圆角连接）：逐段胶囊并集 */
export function stroke(points, w, closed = false) {
  const pts = closed ? [...points, points[0]] : points;
  let d = '';
  for (let i = 0; i + 1 < pts.length; i++) {
    d += capsule(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], w);
  }
  return d;
}

/** 圆弧描边（圆头）：环扇形 + 两端圆帽；角度为度，可增可减 */
export function arcTube(cx, cy, r, w, a0, a1) {
  const ro = r + w / 2, ri = r - w / 2;
  const lo = Math.min(a0, a1), hi = Math.max(a0, a1);
  const o0 = ptOn(cx, cy, ro, lo), i1 = ptOn(cx, cy, ri, hi), i0 = ptOn(cx, cy, ri, lo);
  let d = `M${P(o0[0], o0[1])}`;
  d += arcSegs(cx, cy, ro, lo, hi);
  d += `L${P(i1[0], i1[1])}`;
  d += arcSegs(cx, cy, ri, hi, lo);
  d += 'Z';
  const c0 = ptOn(cx, cy, r, a0), c1 = ptOn(cx, cy, r, a1);
  d += circle(c0[0], c0[1], w / 2) + circle(c1[0], c1[1], w / 2);
  return d;
}

/** 圆角矩形描边（单独 evenodd 路径）：hw/hh 为描边中线半宽/半高，r 为中线圆角 */
export function roundRectRing(cx, cy, hw, hh, r, w) {
  const outer = roundRect(cx - hw - w / 2, cy - hh - w / 2, 2 * hw + w, 2 * hh + w, r + w / 2);
  const iw = 2 * hw - w, ih = 2 * hh - w;
  const inner = iw > 0 && ih > 0
    ? roundRect(cx - hw + w / 2, cy - hh + w / 2, iw, ih, Math.max(0, r - w / 2))
    : '';
  return { d: outer + inner, evenodd: true };
}

/** 圆环（单独 evenodd 路径） */
export function ring(cx, cy, r, w) {
  return { d: circle(cx, cy, r + w / 2) + circle(cx, cy, Math.max(0, r - w / 2)), evenodd: true };
}

/** 实心圆角多边形（顺时针顶点）；r 为圆角半径 */
export function roundPoly(points, r) {
  const n = points.length;
  const parts = [];
  for (let i = 0; i < n; i++) {
    const V = points[i];
    const Prev = points[(i + n - 1) % n];
    const Next = points[(i + 1) % n];
    const u1 = norm(Prev[0] - V[0], Prev[1] - V[1]);
    const u2 = norm(Next[0] - V[0], Next[1] - V[1]);
    const half = Math.acos(clamp(u1[0] * u2[0] + u1[1] * u2[1], -1, 1)) / 2;
    let dd = r / Math.tan(half);
    dd = Math.min(dd, 0.45 * Math.hypot(Prev[0] - V[0], Prev[1] - V[1]), 0.45 * Math.hypot(Next[0] - V[0], Next[1] - V[1]));
    const Tin = [V[0] + u1[0] * dd, V[1] + u1[1] * dd];
    const Tout = [V[0] + u2[0] * dd, V[1] + u2[1] * dd];
    const bis = norm(u1[0] + u2[0], u1[1] + u2[1]);
    const Cd = dd / Math.max(0.0001, Math.cos(half));
    const Cx = V[0] + bis[0] * Cd, Cy = V[1] + bis[1] * Cd;
    const rr = dd * Math.tan(half);
    const a0 = (Math.atan2(Tin[1] - Cy, Tin[0] - Cx) * 180) / Math.PI;
    const a1 = (Math.atan2(Tout[1] - Cy, Tout[0] - Cx) * 180) / Math.PI;
    let delta = a1 - a0;
    while (delta <= 0) delta += 360; // 顺时针多边形 → 正扫角
    parts.push(`${i === 0 ? 'M' : 'L'}${P(Tin[0], Tin[1])}${arcSegs(Cx, Cy, rr, a0, a0 + delta)}`);
  }
  return parts.join('') + 'Z';
}

/** 四角星（内凹弧边，实心，顺时针）：R 为顶点到中心距离 */
export function sparkle(cx, cy, R) {
  const a = 0.12 * R, b = 0.45 * R;
  return `M${P(cx, cy - R)}` +
    `C${P(cx + a, cy - b)} ${P(cx + b, cy - a)} ${P(cx + R, cy)}` +
    `C${P(cx + b, cy + a)} ${P(cx + a, cy + b)} ${P(cx, cy + R)}` +
    `C${P(cx - a, cy + b)} ${P(cx - b, cy + a)} ${P(cx - R, cy)}` +
    `C${P(cx - b, cy - a)} ${P(cx - a, cy - b)} ${P(cx, cy - R)}Z`;
}

/**
 * 曲线描边：从起点出发，按指令序列（['L', x, y] / ['Q', cx, cy, x, y] / ['C', ...]）
 * 采样成点后逐段胶囊并集，用于盾牌等带曲边的轮廓。
 */
export function strokePath(start, segs, w) {
  const pts = [start];
  let cur = start;
  for (const seg of segs) {
    const kind = seg[0];
    if (kind === 'L') {
      cur = [seg[1], seg[2]];
      pts.push(cur);
    } else if (kind === 'Q') {
      const [qx, qy, x, y] = seg.slice(1);
      for (let i = 1; i <= 16; i++) {
        const t = i / 16, u = 1 - t;
        pts.push([u * u * cur[0] + 2 * u * t * qx + t * t * x, u * u * cur[1] + 2 * u * t * qy + t * t * y]);
      }
      cur = [x, y];
    } else if (kind === 'C') {
      const [c1x, c1y, c2x, c2y, x, y] = seg.slice(1);
      for (let i = 1; i <= 20; i++) {
        const t = i / 20, u = 1 - t;
        pts.push([
          u * u * u * cur[0] + 3 * u * u * t * c1x + 3 * u * t * t * c2x + t * t * t * x,
          u * u * u * cur[1] + 3 * u * u * t * c1y + 3 * u * t * t * c2y + t * t * t * y
        ]);
      }
      cur = [x, y];
    }
  }
  return stroke(pts, w);
}

/** 便捷：把每个元素整理成 { d, evenodd } */
export function paint(...items) {
  const out = [];
  for (const it of items.flat()) {
    if (!it) continue;
    if (typeof it === 'string') out.push({ d: it, evenodd: false });
    else out.push({ d: it.d, evenodd: !!it.evenodd });
  }
  return out;
}

export { ptOn, rad };
