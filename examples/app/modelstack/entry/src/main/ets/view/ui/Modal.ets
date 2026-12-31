/*
 * infiniLLM推理器 — 居中弹层框架
 *
 * 遮罩覆盖当前页面内容区并拦截点击；卡片宽度随页面宽度自适应（86%，最大 maxWidth），
 * 内容区独立滚动、底部操作常驻。破坏性确认框可关闭遮罩点击/右上角关闭。
 */
import { Space, Type, Weight, Layout, Radius, Elevation } from './Theme';
import { AppButton, AppButtonSize, AppButtonVariant, IconButton } from './UiKit';
import { AppIcon } from './Icons';

@Component
export struct ModalFrame {
  @Prop title: string = '';
  @Prop subtitle: string = '';
  @Prop maxWidth: number = Layout.modalMax;
  @Prop contentMaxHeight: number = 380;
  @Prop showClose: boolean = true;
  @Prop dismissOnScrim: boolean = true;
  @BuilderParam content: () => void = this.emptyContent;
  onClose: () => void = () => {
  };

  @Builder
  emptyContent() {
  }

  build() {
    Stack({ alignContent: Alignment.Center }) {
      Column()
        .width('100%')
        .height('100%')
        .backgroundColor($r('app.color.scrim'))
        .onClick(() => {
          if (this.dismissOnScrim) {
            this.onClose();
          }
        })

      Column() {
        Row() {
          Column() {
            Text(this.title)
              .fontSize(Type.headingSize)
              .lineHeight(Type.headingLine)
              .fontWeight(Weight.emphasis)
              .fontColor($r('app.color.text_primary'))
              .width('100%')
            if (this.subtitle.length > 0) {
              Text(this.subtitle)
                .fontSize(Type.captionSize)
                .lineHeight(Type.captionLine)
                .fontColor($r('app.color.text_secondary'))
                .margin({ top: Space.xxs })
                .width('100%')
            }
          }
          .layoutWeight(1)
          .alignItems(HorizontalAlign.Start)

          if (this.showClose) {
            IconButton({
              icon: AppIcon.CLOSE,
              label: '关闭',
              onTap: () => {
                this.onClose();
              }
            })
              .margin({ left: Space.xs })
          }
        }
        .width('100%')
        .alignItems(VerticalAlign.Top)

        Scroll() {
          Column() {
            this.content()
          }
          .width('100%')
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .constraintSize({ maxHeight: this.contentMaxHeight })
        .scrollBar(BarState.Auto)
        .edgeEffect(EdgeEffect.None)
        .margin({ top: Space.lg })
      }
      .width('86%')
      .constraintSize({ maxWidth: this.maxWidth })
      .padding(Space.xl)
      .backgroundColor($r('app.color.bg_surface'))
      .borderRadius(Radius.xxl)
      .border({ width: 1, color: $r('app.color.border') })
      .shadow(Elevation.modal)
    }
    .width('100%')
    .height('100%')
    .zIndex(20)
  }
}


/** 供 ModalFooter 使用的按钮语气（避免把 UiKit 的变体枚举直接暴露给调用方） */
export enum AppButtonKind {
  PRIMARY,
  DANGER
}

/** 弹层底部按钮行（右对齐，取消在左、主动作在右） */
@Component
export struct ModalFooter {
  @Prop cancelLabel: string = '取消';
  @Prop showCancel: boolean = true;
  @Prop confirmLabel: string = '确定';
  @Prop confirmVariant: AppButtonKind = AppButtonKind.PRIMARY;
  @Prop busy: boolean = false;
  @Prop confirmEnabled: boolean = true;
  onCancel: () => void = () => {
  };
  onConfirm: () => void = () => {
  };

  build() {
    Row() {
      Blank()
      if (this.showCancel) {
        AppButton({
          label: this.cancelLabel,
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.MD,
          enabledState: !this.busy,
          onTap: () => {
            this.onCancel();
          }
        })
          .margin({ right: Space.xs })
      }
      AppButton({
        label: this.confirmLabel,
        variant: this.confirmVariant === AppButtonKind.DANGER ? AppButtonVariant.DANGER : AppButtonVariant.PRIMARY,
        buttonSize: AppButtonSize.MD,
        loading: this.busy,
        enabledState: this.confirmEnabled,
        onTap: () => {
          this.onConfirm();
        }
      })
    }
    .width('100%')
    .justifyContent(FlexAlign.End)
    .alignItems(VerticalAlign.Center)
  }
}
