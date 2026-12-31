/*
 * infiniLLM推理器 — 语义色解析（所有 resource 颜色映射集中在此）
 */
export enum Tone {
  NEUTRAL,
  BRAND,
  SUCCESS,
  WARNING,
  DANGER
}

export function toneColor(tone: Tone): ResourceColor {
  switch (tone) {
    case Tone.BRAND:
      return $r('app.color.brand');
    case Tone.SUCCESS:
      return $r('app.color.success');
    case Tone.WARNING:
      return $r('app.color.warning');
    case Tone.DANGER:
      return $r('app.color.danger');
    default:
      return $r('app.color.text_secondary');
  }
}

export function toneSoftColor(tone: Tone): ResourceColor {
  switch (tone) {
    case Tone.BRAND:
      return $r('app.color.brand_soft');
    case Tone.SUCCESS:
      return $r('app.color.success_soft');
    case Tone.WARNING:
      return $r('app.color.warning_soft');
    case Tone.DANGER:
      return $r('app.color.danger_soft');
    default:
      return $r('app.color.bg_surface_alt');
  }
}

export function toneBorderColor(tone: Tone): ResourceColor {
  switch (tone) {
    case Tone.BRAND:
      return $r('app.color.brand_border');
    case Tone.SUCCESS:
      return $r('app.color.success_border');
    case Tone.WARNING:
      return $r('app.color.warning_border');
    case Tone.DANGER:
      return $r('app.color.danger_border');
    default:
      return $r('app.color.border');
  }
}
