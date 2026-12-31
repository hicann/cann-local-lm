/*
 * rasterize-svg.mjs — 极简 SVG 路径光栅化器（预览/自检用，零第三方依赖）
 * ----------------------------------------------------------------------------
 * 只支持本图标集实际用到的子集：
 *   - <path d="...">，命令 M/L/C/Q/Z（绝对坐标），fill 颜色由调用方统一指定；
 *   - fill-rule="evenodd" 与默认 nonzero。
 * 用途：在鸿蒙 PC 上没有 rsvg/cairosvg/浏览器可用，用它在 Node 里把生成好的
 * SVG 文件重新解析、光栅化，拼出 docs/assets/ui-icons-preview.png 做视觉自检。
 * 这不是生产渲染器，只服务本仓库的预览生成。
 */

/** 解析 path d，返回线段边列表 [x1,y1,x2,y2]（曲线按固定步数展平） */
function buildEdges(d) {
  const tokens = d.match(/[MLCQZ]|-?\d*\.?\d+(?:e[-+]?\d+)?/gi) || [];
  const edges = [];
  let i = 0;
  let cur = [0, 0];
  let sub = [];        // 当前子路径的采样点
  let subs = [];
  let cmd = '';
  const num = () => parseFloat(tokens[i++]);
  const flushSub = () => {
    if (sub.length > 1) subs.push(sub);
    sub = [];
  };
  while (i < tokens.length) {
    const t = tokens[i];
    if (/[A-Za-z]/.test(t)) { cmd = t.toUpperCase(); i++; continue; }
    if (cmd === 'M') {
      flushSub();
      cur = [num(), num()];
      sub = [cur];
      cmd = 'L';
    } else if (cmd === 'L') {
      cur = [num(), num()];
      sub.push(cur);
    } else if (cmd === 'C') {
      const c1 = [num(), num()], c2 = [num(), num()], p = [num(), num()];
      const p0 = cur;
      for (let k = 1; k <= 14; k++) {
        const u = k / 14, v = 1 - u;
        sub.push([
          v * v * v * p0[0] + 3 * v * v * u * c1[0] + 3 * v * u * u * c2[0] + u * u * u * p[0],
          v * v * v * p0[1] + 3 * v * v * u * c1[1] + 3 * v * u * u * c2[1] + u * u * u * p[1]
        ]);
      }
      cur = p;
    } else if (cmd === 'Q') {
      const c = [num(), num()], p = [num(), num()];
      const p0 = cur;
      for (let k = 1; k <= 12; k++) {
        const u = k / 12, v = 1 - u;
        sub.push([
          v * v * p0[0] + 2 * v * u * c[0] + u * u * p[0],
          v * v * p0[1] + 2 * v * u * c[1] + u * u * p[1]
        ]);
      }
      cur = p;
    } else if (cmd === 'Z') {
      flushSub();
      sub = [];
    } else {
      i++; // 不支持的命令直接跳过
    }
  }
  flushSub();
  for (const pts of subs) {
    for (let k = 0; k < pts.length; k++) {
      const a = pts[k], b = pts[(k + 1) % pts.length];
      if (a[1] !== b[1]) edges.push([a[0], a[1], b[0], b[1]]);
    }
  }
  return edges;
}

/** 从 SVG 文本中提取 <path> 列表 */
export function extractPaths(svg) {
  const paths = [];
  const re = /<path\b([^>]*)\/?>/g;
  let m;
  while ((m = re.exec(svg))) {
    const attrs = m[1];
    const d = /d="([^"]*)"/.exec(attrs);
    if (!d) continue;
    paths.push({ d: d[1], evenodd: /fill-rule="evenodd"/.test(attrs) });
  }
  return paths;
}

/**
 * 渲染 SVG 为直通 RGBA Buffer。
 * @param {string} svg SVG 文本
 * @param {number} size 输出边长（像素）
 * @param {[number, number, number]} rgb 覆盖填充色（模拟 fillColor 着色）
 * @param {number} ss 每像素超采样倍数
 */
export function rasterizeSvg(svg, size, rgb, ss = 4) {
  const out = Buffer.alloc(size * size * 4);
  const paths = extractPaths(svg);
  if (!paths.length) return out;
  const cols = size * ss, rows = size * ss;
  const mask = new Uint8Array(cols * rows);
  const scale = cols / 24; // 每个图标单位对应的超采样像素数

  const fillSpan = (xa, xb) => {
    let X0 = Math.ceil(xa * scale - 0.5);
    let X1 = Math.ceil(xb * scale - 0.5);
    if (X0 < 0) X0 = 0;
    if (X1 > cols) X1 = cols;
    for (let X = X0; X < X1; X++) mask[rowBase + X] = 1;
  };
  let rowBase = 0;
  for (const path of paths) {
    const edges = buildEdges(path.d);
    for (let row = 0; row < rows; row++) {
      const y = (row + 0.5) / scale;
      const xs = [];
      for (const e of edges) {
        const [x1, y1, x2, y2] = e;
        if ((y1 <= y && y2 > y) || (y2 <= y && y1 > y)) {
          xs.push([x1 + ((y - y1) * (x2 - x1)) / (y2 - y1), y2 > y1 ? 1 : -1]);
        }
      }
      if (xs.length < 2) continue;
      xs.sort((a, b) => a[0] - b[0]);
      rowBase = row * cols;
      if (path.evenodd) {
        for (let k = 0; k + 1 < xs.length; k += 2) fillSpan(xs[k][0], xs[k + 1][0]);
      } else {
        let wind = 0;
        for (let k = 0; k + 1 < xs.length; k++) {
          wind += xs[k][1];
          if (wind !== 0) fillSpan(xs[k][0], xs[k + 1][0]);
        }
      }
    }
  }

  const per = ss * ss;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let count = 0;
      for (let j = 0; j < ss; j++) {
        const base = (y * ss + j) * cols + x * ss;
        for (let i = 0; i < ss; i++) count += mask[base + i];
      }
      const a = Math.round((count / per) * 255);
      const o = (y * size + x) * 4;
      out[o] = rgb[0]; out[o + 1] = rgb[1]; out[o + 2] = rgb[2]; out[o + 3] = a;
    }
  }
  return out;
}
