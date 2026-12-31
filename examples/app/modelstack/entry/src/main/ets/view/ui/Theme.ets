/*
 * infiniLLM推理器 — 设计 token（字号 / 行高 / 间距 / 圆角 / 阴影 / 布局）
 *
 * 颜色语义 token 位于 resources/{base,dark}/element/color.json，统一通过 Tone 解析。
 * 页面只引用这里的常量与资源色，不写裸字号/裸颜色；偶然的图标尺寸等视觉固定值集中在组件内部。
 */

export class Space {
  static readonly xxs: number = 4;
  static readonly xs: number = 8;
  static readonly sm: number = 12;
  static readonly md: number = 16;
  static readonly lg: number = 20;
  static readonly xl: number = 24;
  static readonly xxl: number = 32;
  static readonly xxxl: number = 40;
}

export class Radius {
  static readonly xs: number = 8;
  static readonly sm: number = 10;
  static readonly md: number = 12;
  static readonly lg: number = 16;
  static readonly xl: number = 18;
  static readonly xxl: number = 20;
  static readonly pill: number = 100;
}

export class Type {
  static readonly displaySize: number = 28;
  static readonly displayLine: number = 36;
  static readonly headingSize: number = 20;
  static readonly headingLine: number = 28;
  static readonly heroTitleSize: number = 26;
  static readonly heroTitleLine: number = 34;
  static readonly titleSize: number = 16;
  static readonly titleLine: number = 24;
  static readonly bodySize: number = 14;
  static readonly bodyLine: number = 22;
  static readonly captionSize: number = 12;
  static readonly captionLine: number = 18;
  static readonly monoSize: number = 13;
  static readonly monoLine: number = 20;
  static readonly codeSize: number = 13;
  static readonly codeLine: number = 21;
  static readonly metricSize: number = 22;
  static readonly metricLine: number = 28;
  static readonly brandSize: number = 20;
  static readonly brandLine: number = 26;
  static readonly navSize: number = 14;
  static readonly navLine: number = 22;
}

export class Weight {
  static readonly strong: FontWeight = FontWeight.Bold;
  static readonly emphasis: FontWeight = FontWeight.Medium;
  static readonly body: FontWeight = FontWeight.Normal;
}

export class Inset {
  static readonly hair: number = 2;
  static readonly pillY: number = 3;
  static readonly dotGap: number = 6;
  static readonly buttonGap: number = 8;
  static readonly iconTextGap: number = 8;
  static readonly heroAccent: number = 28;
}

export class Elevation {
  static readonly card: ShadowOptions = {
    radius: 16,
    color: '#0A15231F',
    offsetX: 0,
    offsetY: 2
  };
  static readonly hero: ShadowOptions = {
    radius: 28,
    color: '#0A2E7AD8',
    offsetX: 0,
    offsetY: 10
  };
  static readonly modal: ShadowOptions = {
    radius: 40,
    color: '#33101816',
    offsetX: 0,
    offsetY: 16
  };
  static readonly clipped: ShadowOptions = {
    radius: 0,
    color: '#00000000',
    offsetX: 0,
    offsetY: 0
  };
}

export class Layout {
  /** 侧栏固定宽度 */
  static readonly sidebar: number = 208;
  /** 页面内容最大宽度（大屏居中，避免行宽无限拉长） */
  static readonly contentMax: number = 1280;
  /** 页面左右/上下内边距 */
  static readonly pagePadX: number = 32;
  static readonly pagePadY: number = 28;
  /** 页面标题区与下方内容的间距 */
  static readonly headerGap: number = 20;
  /** 接入页从双栏切为单栏的内容宽度阈值（内容宽度，不是窗口宽度） */
  static readonly connectBreakpoint: number = 900;
  /** 设置页阅读宽度 */
  static readonly settingsMax: number = 760;
  /** 弹层宽度 */
  static readonly modalMax: number = 560;
  static readonly modalConfirm: number = 440;
  /** 侧栏导航项高度 */
  static readonly navItem: number = 44;
  /** 主/次按钮最小高度（随字体增高） */
  static readonly buttonMd: number = 40;
  static readonly buttonSm: number = 36;
  static readonly iconButton: number = 36;
  /** 图标块 */
  static readonly modelTile: number = 48;
  static readonly brandMark: number = 36;
  static readonly brandMarkLarge: number = 64;
  /** 侧边栏品牌 logo（比关于页更大，突出无限符号） */
  static readonly sidebarLogo: number = 96;
  /** 默认/最小窗口（vp） */
  static readonly defaultW: number = 1280;
  static readonly defaultH: number = 800;
  static readonly minW: number = 960;
  static readonly minH: number = 640;
  /** 图标/箭头大小 */
  static readonly iconSm: number = 16;
  static readonly iconMd: number = 18;
  static readonly iconLg: number = 20;
  /** 输入框最大高度（1~4 行） */
  static readonly inputMax: number = 112;
  /** 聊天头像 */
  static readonly avatar: number = 28;
}
