/*
 * infiniLLM推理器 — 通用 UI 组件（按钮 / 徽标 / 提示 / 空态 / 页头）
 * 所有页面共用；颜色只走语义色 token，尺寸只走 Theme token。
 */
import { AppIcon, IconView } from './Icons';
import { Tone, toneBorderColor, toneColor, toneSoftColor } from './Tone';
import { Inset, Layout, Radius, Space, Type, Weight } from './Theme';

export enum AppButtonVariant {
  PRIMARY,
  SECONDARY,
  GHOST,
  GHOST_DANGER,
  DANGER,
  HERO_PRIMARY,
  HERO_SECONDARY,
  CODE_GHOST
}

export enum AppButtonSize {
  MD,
  SM
}

@Component
export struct AppButton {
  @Prop label: string = '';
  @Prop variant: AppButtonVariant = AppButtonVariant.SECONDARY;
  @Prop buttonSize: AppButtonSize = AppButtonSize.MD;
  @Prop icon: AppIcon = AppIcon.NONE;
  @Prop loading: boolean = false;
  @Prop enabledState: boolean = true;
  @Prop fillWidth: boolean = false;
  onTap: () => void = () => {
  };
  @State hovered: boolean = false;

  private minHeight(): number {
    return this.buttonSize === AppButtonSize.MD ? Layout.buttonMd : Layout.buttonSm;
  }

  private padX(): number {
    return this.buttonSize === AppButtonSize.MD ? Space.md : Space.sm;
  }

  private isHero(): boolean {
    return this.variant === AppButtonVariant.HERO_PRIMARY || this.variant === AppButtonVariant.HERO_SECONDARY;
  }

  private bgColor(): ResourceColor {
    switch (this.variant) {
      case AppButtonVariant.PRIMARY:
        return this.hovered ? $r('app.color.brand_hover') : $r('app.color.brand');
      case AppButtonVariant.DANGER:
        return $r('app.color.danger');
      case AppButtonVariant.SECONDARY:
        return this.hovered ? $r('app.color.bg_hover') : $r('app.color.bg_surface');
      case AppButtonVariant.GHOST:
        return this.hovered ? $r('app.color.bg_hover') : Color.Transparent;
      case AppButtonVariant.GHOST_DANGER:
        return this.hovered ? $r('app.color.danger_soft') : Color.Transparent;
      case AppButtonVariant.HERO_PRIMARY:
        return $r('app.color.hero_button_bg');
      case AppButtonVariant.HERO_SECONDARY:
        return this.hovered ? $r('app.color.hero_button_bg') : Color.Transparent;
      case AppButtonVariant.CODE_GHOST:
        return this.hovered ? $r('app.color.code_button_hover') : Color.Transparent;
      default:
        return Color.Transparent;
    }
  }

  private fgColor(): ResourceColor {
    switch (this.variant) {
      case AppButtonVariant.PRIMARY:
      case AppButtonVariant.DANGER:
        return $r('app.color.danger_on');
      case AppButtonVariant.GHOST:
        return this.hovered ? $r('app.color.text_primary') : $r('app.color.text_secondary');
      case AppButtonVariant.GHOST_DANGER:
        return $r('app.color.danger');
      case AppButtonVariant.HERO_PRIMARY:
        return $r('app.color.hero_button_text');
      case AppButtonVariant.HERO_SECONDARY:
        return this.hovered ? $r('app.color.hero_button_text') : $r('app.color.hero_text');
      case AppButtonVariant.CODE_GHOST:
        return this.hovered ? $r('app.color.code_text') : $r('app.color.code_muted');
      default:
        return $r('app.color.text_primary');
    }
  }

  private btnBorderColor(): ResourceColor {
    switch (this.variant) {
      case AppButtonVariant.SECONDARY:
        return $r('app.color.border_strong');
      case AppButtonVariant.HERO_PRIMARY:
        return $r('app.color.hero_button_bg');
      case AppButtonVariant.HERO_SECONDARY:
        return $r('app.color.hero_button_border');
      default:
        return Color.Transparent;
    }
  }

  private btnBorderWidth(): number {
    if (this.variant === AppButtonVariant.SECONDARY || this.variant === AppButtonVariant.HERO_PRIMARY ||
      this.variant === AppButtonVariant.HERO_SECONDARY) {
      return 1;
    }
    return 0;
  }

  private opacityValue(): number {
    if (!this.enabledState) {
      return 0.42;
    }
    if (this.variant === AppButtonVariant.HERO_PRIMARY && this.hovered) {
      return 0.9;
    }
    return 1;
  }

  build() {
    Button({ type: ButtonType.Normal, stateEffect: true }) {
      Row() {
        if (this.loading) {
          LoadingProgress()
            .width(Layout.iconSm)
            .height(Layout.iconSm)
            .color(this.fgColor())
            .margin({ right: Inset.buttonGap })
        } else if (this.icon !== AppIcon.NONE) {
          IconView({ icon: this.icon, iconSize: Layout.iconSm, color: this.fgColor() })
            .margin({ right: Inset.buttonGap })
        }
        Text(this.label)
          .fontSize(Type.bodySize)
          .lineHeight(Type.bodyLine)
          .fontWeight(Weight.emphasis)
          .fontColor(this.fgColor())
          .maxLines(1)
      }
      .justifyContent(FlexAlign.Center)
      .alignItems(VerticalAlign.Center)
    }
    .constraintSize({ minHeight: this.minHeight() })
    .padding({ left: this.padX(), right: this.padX() })
    .backgroundColor(this.bgColor())
    .borderRadius(Radius.md)
    .border({ width: this.btnBorderWidth(), color: this.btnBorderColor() })
    .enabled(this.enabledState && !this.loading)
    .opacity(this.opacityValue())
    .accessibilityText(this.label)
    .onHover((isHover: boolean) => {
      this.hovered = isHover;
    })
    .onClick(() => {
      if (this.enabledState && !this.loading) {
        this.onTap();
      }
    })
  }
}

@Component
export struct IconButton {
  @Prop icon: AppIcon = AppIcon.CLOSE;
  @Prop iconColor: ResourceColor = $r('app.color.text_secondary');
  @Prop label: string = '';
  @Prop enabledState: boolean = true;
  onTap: () => void = () => {
  };
  @State hovered: boolean = false;

  build() {
    Button({ type: ButtonType.Normal, stateEffect: true }) {
      IconView({ icon: this.icon, iconSize: Layout.iconMd, color: this.hovered ? $r('app.color.text_primary') : this.iconColor })
    }
    .width(Layout.iconButton)
    .height(Layout.iconButton)
    .padding(0)
    .backgroundColor(this.hovered ? $r('app.color.bg_hover') : Color.Transparent)
    .borderRadius(Radius.md)
    .enabled(this.enabledState)
    .opacity(this.enabledState ? 1 : 0.42)
    .accessibilityText(this.label.length > 0 ? this.label : '图标按钮')
    .onHover((isHover: boolean) => {
      this.hovered = isHover;
    })
    .onClick(() => {
      if (this.enabledState) {
        this.onTap();
      }
    })
  }
}

@Component
export struct PillBadge {
  @Prop label: string = '';
  @Prop tone: Tone = Tone.NEUTRAL;
  @Prop icon: AppIcon = AppIcon.NONE;

  build() {
    Row() {
      if (this.icon !== AppIcon.NONE) {
        IconView({ icon: this.icon, iconSize: 12, color: toneColor(this.tone) })
          .margin({ right: Inset.dotGap - 2 })
      }
      Text(this.label)
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontWeight(Weight.emphasis)
        .fontColor(toneColor(this.tone))
        .maxLines(1)
    }
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.xs, right: Space.xs, top: Inset.pillY, bottom: Inset.pillY })
    .backgroundColor(toneSoftColor(this.tone))
    .border({ width: 1, color: toneBorderColor(this.tone) })
    .borderRadius(Radius.pill)
  }
}

@Component
export struct PageHeader {
  @Prop title: string = '';
  @Prop subtitle: string = '';

  build() {
    Column() {
      Text(this.title)
        .fontSize(Type.displaySize)
        .lineHeight(Type.displayLine)
        .fontWeight(Weight.strong)
        .fontColor($r('app.color.text_primary'))
        .maxLines(2)
      if (this.subtitle.length > 0) {
        Text(this.subtitle)
          .fontSize(Type.bodySize)
          .lineHeight(Type.bodyLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
          .maxLines(2)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
      }
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .margin({ bottom: Layout.headerGap })
  }
}

@Component
export struct InlineNotice {
  @Prop tone: Tone = Tone.DANGER;
  @Prop title: string = '';
  @Prop message: string = '';
  @Prop actionLabel: string = '';
  @Prop secondaryLabel: string = '';
  @Prop detail: string = '';
  @Prop dismissable: boolean = false;
  onAction: () => void = () => {
  };
  onSecondary: () => void = () => {
  };
  onDismiss: () => void = () => {
  };
  @State detailOpen: boolean = false;

  private iconOf(): AppIcon {
    if (this.tone === Tone.SUCCESS) {
      return AppIcon.CHECK;
    }
    if (this.tone === Tone.DANGER || this.tone === Tone.WARNING) {
      return AppIcon.WARNING;
    }
    return AppIcon.INFO;
  }

  build() {
    Row() {
      Column() {
        IconView({ icon: this.iconOf(), iconSize: Layout.iconMd, color: toneColor(this.tone) })
      }
      .width(28)
      .height(28)
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .borderRadius(14)
      .backgroundColor($r('app.color.bg_surface'))
      .margin({ right: Space.sm, top: Inset.hair })

      Column() {
        Text(this.title)
          .fontSize(Type.bodySize)
          .lineHeight(Type.bodyLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.text_primary'))
          .width('100%')
        if (this.message.length > 0) {
          Text(this.message)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .margin({ top: Space.xxs })
            .width('100%')
        }
        if (this.detailOpen && this.detail.length > 0) {
          Text(this.detail)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .margin({ top: Space.xs })
            .padding(Space.xs)
            .width('100%')
            .backgroundColor($r('app.color.bg_surface'))
            .borderRadius(Radius.sm)
            .copyOption(CopyOptions.LocalDevice)
        }
        if (this.actionLabel.length > 0 || this.secondaryLabel.length > 0 || this.detail.length > 0) {
          Flex({ wrap: FlexWrap.Wrap, alignItems: ItemAlign.Center }) {
            if (this.actionLabel.length > 0) {
              AppButton({
                label: this.actionLabel,
                variant: AppButtonVariant.SECONDARY,
                buttonSize: AppButtonSize.SM,
                onTap: () => {
                  this.onAction();
                }
              })
                .margin({ right: Space.xs, top: Space.xs })
            }
            if (this.secondaryLabel.length > 0) {
              AppButton({
                label: this.secondaryLabel,
                variant: AppButtonVariant.GHOST,
                buttonSize: AppButtonSize.SM,
                onTap: () => {
                  this.onSecondary();
                }
              })
                .margin({ top: Space.xs })
            }
            if (this.detail.length > 0) {
              AppButton({
                label: this.detailOpen ? '收起详情' : '查看详情',
                variant: AppButtonVariant.GHOST,
                buttonSize: AppButtonSize.SM,
                onTap: () => {
                  this.detailOpen = !this.detailOpen;
                }
              })
                .margin({ top: Space.xs })
            }
          }
          .width('100%')
        }
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)

      if (this.dismissable) {
        Row() {
          IconView({ icon: AppIcon.CLOSE, iconSize: 14, color: $r('app.color.text_secondary') })
        }
        .width(24)
        .height(24)
        .borderRadius(Radius.xs)
        .justifyContent(FlexAlign.Center)
        .alignItems(VerticalAlign.Center)
        .margin({ left: Space.xs })
        .onClick(() => {
          this.onDismiss();
        })
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Top)
    .padding(Space.md)
    .backgroundColor(toneSoftColor(this.tone))
    .border({ width: 1, color: toneBorderColor(this.tone) })
    .borderRadius(Radius.lg)
  }
}

@Component
export struct EmptyState {
  @Prop icon: AppIcon = AppIcon.SPARK;
  @Prop title: string = '';
  @Prop message: string = '';
  @Prop actionLabel: string = '';
  @Prop secondaryLabel: string = '';
  onAction: () => void = () => {
  };
  onSecondary: () => void = () => {
  };

  build() {
    Column() {
      Column() {
        IconView({ icon: this.icon, iconSize: 26, color: $r('app.color.brand') })
      }
      .width(56)
      .height(56)
      .borderRadius(18)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)

      Text(this.title)
        .fontSize(Type.headingSize)
        .lineHeight(Type.headingLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
        .textAlign(TextAlign.Center)
      if (this.message.length > 0) {
        Text(this.message)
          .fontSize(Type.bodySize)
          .lineHeight(Type.bodyLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xs })
          .textAlign(TextAlign.Center)
          .constraintSize({ maxWidth: 460 })
      }
      if (this.actionLabel.length > 0 || this.secondaryLabel.length > 0) {
        Row() {
          if (this.actionLabel.length > 0) {
            AppButton({
              label: this.actionLabel,
              variant: AppButtonVariant.PRIMARY,
              buttonSize: AppButtonSize.MD,
              onTap: () => {
                this.onAction();
              }
            })
              .margin({ right: Space.xs })
          }
          if (this.secondaryLabel.length > 0) {
            AppButton({
              label: this.secondaryLabel,
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.MD,
              icon: AppIcon.FOLDER,
              onTap: () => {
                this.onSecondary();
              }
            })
          }
        }
        .margin({ top: Space.lg })
        .justifyContent(FlexAlign.Center)
      }
    }
    .width('100%')
    .padding({ top: Space.xxl, bottom: Space.xxl, left: Space.xl, right: Space.xl })
    .alignItems(HorizontalAlign.Center)
  }
}
