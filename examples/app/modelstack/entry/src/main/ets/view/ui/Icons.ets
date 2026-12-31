/*
 * infiniLLM推理器 — 自有单色 SVG 图标（24×24，fill 可被 fillColor 着色）
 * 不依赖系统图标字体，避免不同 ROM 上的缺字/豆腐块。
 */
export enum AppIcon {
  NONE,
  MODELS,
  CHAT,
  CONNECT,
  SETTINGS,
  DOWNLOAD,
  TRASH,
  REFRESH,
  COPY,
  EYE,
  EYE_OFF,
  CHECK,
  CLOSE,
  SEND,
  STOP,
  SPARK,
  ARROW_RIGHT,
  CHEVRON_RIGHT,
  WARNING,
  PAUSE,
  PLAY,
  POWER,
  EXTERNAL,
  INFO,
  SHIELD,
  FOLDER,
  IMAGE
}

export function iconRes(icon: AppIcon): Resource {
  switch (icon) {
    case AppIcon.MODELS:
      return $r('app.media.ic_models');
    case AppIcon.CHAT:
      return $r('app.media.ic_chat');
    case AppIcon.CONNECT:
      return $r('app.media.ic_connect');
    case AppIcon.SETTINGS:
      return $r('app.media.ic_settings');
    case AppIcon.DOWNLOAD:
      return $r('app.media.ic_download');
    case AppIcon.TRASH:
      return $r('app.media.ic_trash');
    case AppIcon.REFRESH:
      return $r('app.media.ic_refresh');
    case AppIcon.COPY:
      return $r('app.media.ic_copy');
    case AppIcon.EYE:
      return $r('app.media.ic_eye');
    case AppIcon.EYE_OFF:
      return $r('app.media.ic_eye_off');
    case AppIcon.CHECK:
      return $r('app.media.ic_check');
    case AppIcon.CLOSE:
      return $r('app.media.ic_close');
    case AppIcon.SEND:
      return $r('app.media.ic_send');
    case AppIcon.STOP:
      return $r('app.media.ic_stop');
    case AppIcon.SPARK:
      return $r('app.media.ic_spark');
    case AppIcon.ARROW_RIGHT:
      return $r('app.media.ic_arrow_right');
    case AppIcon.CHEVRON_RIGHT:
      return $r('app.media.ic_chevron_right');
    case AppIcon.WARNING:
      return $r('app.media.ic_warning');
    case AppIcon.PAUSE:
      return $r('app.media.ic_pause');
    case AppIcon.PLAY:
      return $r('app.media.ic_play');
    case AppIcon.POWER:
      return $r('app.media.ic_power');
    case AppIcon.EXTERNAL:
      return $r('app.media.ic_external');
    case AppIcon.INFO:
      return $r('app.media.ic_info');
    case AppIcon.SHIELD:
      return $r('app.media.ic_shield');
    case AppIcon.FOLDER:
      return $r('app.media.ic_folder');
    case AppIcon.IMAGE:
      return $r('app.media.ic_image');
    default:
      return $r('app.media.ic_spark');
  }
}

@Component
export struct IconView {
  @Prop icon: AppIcon = AppIcon.SPARK;
  @Prop iconSize: number = 18;
  @Prop color: ResourceColor = $r('app.color.text_secondary');

  build() {
    Image(iconRes(this.icon))
      .width(this.iconSize)
      .height(this.iconSize)
      .objectFit(ImageFit.Contain)
      .fillColor(this.color)
  }
}
