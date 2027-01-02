/*
 * infiniLLM推理器 — 设置页
 * 仅保留：窗口行为、接入入口、关于/隐私/开源许可。API Key 的显示、复制与重置都在「接入应用」页，避免双入口。
 */
import { appService } from '../service/AppService';
import { APP_VERSION } from '../model/Constants';
import { BRAND_NAME, BRAND_NAME_FULL, BRAND_TAGLINE } from '../model/Brand';
import { AppSettings, CloseAction, OffloadMode } from '../model/Types';
import { Layout, Radius, Space, Type, Weight } from './ui/Theme';
import { AppButton, AppButtonSize, AppButtonVariant } from './ui/UiKit';
import { AppButtonKind, ModalFooter, ModalFrame } from './ui/Modal';
import { AppIcon, IconView } from './ui/Icons';
import { toast } from './ui/Dialogs';

@Component
export struct SettingsPage {
  @State closeAction: CloseAction = CloseAction.MINIMIZE;
  @State offloadMode: OffloadMode = OffloadMode.AUTO;
  @State licenseOpen: boolean = false;

  onNavigateConnect: () => void = () => {
  };

  private alive: boolean = true;

  aboutToAppear(): void {
    this.alive = true;
    this.refresh();
  }

  aboutToDisappear(): void {
    this.alive = false;
  }

  private refresh(): void {
    const settings = appService.getSettings();
    this.closeAction = settings.closeAction === CloseAction.EXIT ? CloseAction.EXIT : CloseAction.MINIMIZE;
    this.offloadMode = settings.offloadMode === OffloadMode.ON ? OffloadMode.ON : OffloadMode.AUTO;
  }

  private setOffloadMode(mode: OffloadMode): void {
    if (this.offloadMode === mode) {
      return;
    }
    appService.patchSettings((settings: AppSettings) => {
      settings.offloadMode = mode;
    }).then(() => {
      if (!this.alive) {
        return;
      }
      this.refresh();
      toast(appService.engineLoaded() ? '设置已保存，重新加载模型后生效' : '设置已保存');
    }).catch((err: Error) => {
      if (this.alive) {
        toast('保存设置失败，请重试');
      }
    });
  }

  private setCloseAction(action: CloseAction): void {
    if (this.closeAction === action) {
      return;
    }
    appService.patchSettings((settings: AppSettings) => {
      settings.closeAction = action;
    }).then(() => {
      if (!this.alive) {
        return;
      }
      this.refresh();
      toast('设置已保存');
    }).catch((err: Error) => {
      if (this.alive) {
        toast('保存设置失败，请重试');
      }
    });
  }

  @Builder
  closeSegmentMinimize() {
    Row() {
      Text('最小化并保持服务')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(this.closeAction === CloseAction.MINIMIZE ? Weight.emphasis : Weight.body)
        .fontColor(this.closeAction === CloseAction.MINIMIZE ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.closeAction === CloseAction.MINIMIZE ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.closeAction === CloseAction.MINIMIZE ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.RADIO)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.closeAction === CloseAction.MINIMIZE)
    .accessibilityText('窗口关闭行为：最小化并保持服务')
    .onClick(() => {
      this.setCloseAction(CloseAction.MINIMIZE);
    })
  }

  @Builder
  closeSegmentExit() {
    Row() {
      Text('退出应用')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(this.closeAction === CloseAction.EXIT ? Weight.emphasis : Weight.body)
        .fontColor(this.closeAction === CloseAction.EXIT ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.closeAction === CloseAction.EXIT ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.closeAction === CloseAction.EXIT ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.RADIO)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.closeAction === CloseAction.EXIT)
    .accessibilityText('窗口关闭行为：退出应用')
    .onClick(() => {
      this.setCloseAction(CloseAction.EXIT);
    })
  }

  @Builder
  windowCard() {
    Column() {
      Text('窗口行为')
        .fontSize(Type.titleSize)
        .lineHeight(Type.titleLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
      Text('关闭窗口时')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
      Row() {
        this.closeSegmentMinimize()
        this.closeSegmentExit()
      }
      .padding(4)
      .backgroundColor($r('app.color.bg_surface_alt'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.lg)
      .margin({ top: Space.xs })
      Text(this.closeAction === CloseAction.MINIMIZE
        ? '关闭窗口后应用留在后台，模型服务继续运行，WorkBuddy 等应用仍可调用。'
        : '关闭窗口将停止本地服务并退出应用；下次打开会重新启动服务并恢复上次加载的模型。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xs })
        .width('100%')
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .padding(Space.xl)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
    .margin({ bottom: Space.md })
  }

  @Builder
  offloadSegmentAuto() {
    Row() {
      Text('自动适配（推荐）')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(this.offloadMode === OffloadMode.AUTO ? Weight.emphasis : Weight.body)
        .fontColor(this.offloadMode === OffloadMode.AUTO ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.offloadMode === OffloadMode.AUTO ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.offloadMode === OffloadMode.AUTO ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.RADIO)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.offloadMode === OffloadMode.AUTO)
    .accessibilityText('边推理边加载模式：自动适配')
    .onClick(() => {
      this.setOffloadMode(OffloadMode.AUTO);
    })
  }

  @Builder
  offloadSegmentOn() {
    Row() {
      Text('始终开启（极低内存）')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(this.offloadMode === OffloadMode.ON ? Weight.emphasis : Weight.body)
        .fontColor(this.offloadMode === OffloadMode.ON ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.offloadMode === OffloadMode.ON ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.offloadMode === OffloadMode.ON ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.RADIO)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.offloadMode === OffloadMode.ON)
    .accessibilityText('边推理边加载模式：始终开启')
    .onClick(() => {
      this.setOffloadMode(OffloadMode.ON);
    })
  }

  @Builder
  inferenceCard() {
    Column() {
      Text('推理部署模式')
        .fontSize(Type.titleSize)
        .lineHeight(Type.titleLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
      Text('边推理边加载（高性能低内存版）')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
      Row() {
        this.offloadSegmentAuto()
        this.offloadSegmentOn()
      }
      .padding(4)
      .backgroundColor($r('app.color.bg_surface_alt'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.lg)
      .margin({ top: Space.xs })
      Text(this.offloadMode === OffloadMode.AUTO
        ? '24 GB 鸿蒙 PC 自动启用「边推理边加载」（C=144 O_DIRECT 无损流式加载，峰值内存 ≤ 11 GB）；32 GB 设备默认全常驻以获得更高吞吐。切换后重新加载模型生效。'
        : '强制启用「边推理边加载」（C=144 O_DIRECT 无损流式加载），大幅降低 NPU 内存占用（≤ 11 GB），适用于 24 GB 设备部署或 32 GB 设备多任务省内存场景。切换后重新加载模型生效。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xs })
        .width('100%')
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .padding(Space.xl)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
    .margin({ bottom: Space.md })
  }

  @Builder
  accessCard() {
    Column() {
      Row() {
        Row() {
          IconView({ icon: AppIcon.CONNECT, iconSize: Layout.iconMd, color: $r('app.color.brand') })
        }
        .width(Layout.iconButton)
        .height(Layout.iconButton)
        .borderRadius(Radius.md)
        .backgroundColor($r('app.color.brand_soft'))
        .justifyContent(FlexAlign.Center)
        .alignItems(VerticalAlign.Center)
        .margin({ right: Space.sm })
        Column() {
          Text('API Key 与接入')
            .fontSize(Type.titleSize)
            .lineHeight(Type.titleLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
          Text('API Key 的显示、复制与重置，以及 WorkBuddy 接入和调用示例，都在「接入应用」页统一管理。')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .margin({ top: Space.xxs })
            .width('100%')
        }
        .layoutWeight(1)
        .alignItems(HorizontalAlign.Start)
      }
      .width('100%')
      .alignItems(VerticalAlign.Top)

      Row() {
        AppButton({
          label: '前往「接入应用」',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.ARROW_RIGHT,
          onTap: () => {
            this.onNavigateConnect();
          }
        })
      }
      .margin({ top: Space.md })
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .padding(Space.xl)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
    .margin({ bottom: Space.md })
  }

  @Builder
  aboutCard() {
    Column() {
      Row() {
        Image($r('app.media.brand_logo'))
          .width(Layout.brandMarkLarge)
          .height(Layout.brandMarkLarge)
          .margin({ right: Space.md })
        Column() {
          Text(BRAND_NAME_FULL)
            .fontSize(Type.headingSize)
            .lineHeight(Type.headingLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
          Text(`${BRAND_TAGLINE} · 尝鲜版 v${APP_VERSION}`)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .margin({ top: Space.xxs })
        }
        .layoutWeight(1)
        .alignItems(HorizontalAlign.Start)
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)

      Text('下载、运行本地模型，并通过 OpenAI 兼容接口提供给其他应用。所有推理都在本机完成，对话内容不会上传到任何服务器。')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.md })
        .width('100%')

      Row() {
        AppButton({
          label: '开源许可与模型来源',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.INFO,
          onTap: () => {
            this.licenseOpen = true;
          }
        })
      }
      .margin({ top: Space.md })
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .padding(Space.xl)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
    .margin({ bottom: Space.md })
  }

  @Builder
  licenseContent() {
    Column() {
      Text(`${BRAND_NAME} · ${BRAND_TAGLINE}`)
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .width('100%')
      Text(`版本 v${APP_VERSION} · 仅在本机运行，不收集、不上传对话内容。`)
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xxs })
        .width('100%')

      Text('推理引擎')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
        .width('100%')
      Text('cann-local-lm（CANN Open Software License Agreement Version 2.0）。应用以预编译库集成，仓库内保留本地补丁与构建脚本。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xxs })
        .width('100%')

      Text('第三方组件')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
        .width('100%')
      Text('nlohmann/json（MIT License）；libc++（Apache-2.0 with LLVM Exception）；CMake 辅助模块（BSD-3-Clause）。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xxs })
        .width('100%')

      Text('模型来源')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
        .width('100%')
      Text('模型目录与安装包来自 OpenHarmony Matrix社区（matrix.openharmony.cn）。每个模型遵循其自身许可协议，使用前请阅读对应模型页的许可说明。infiniLLM推理器不修改模型文件。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xxs })
        .width('100%')

      Text('第三方应用标识')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
        .width('100%')
      Text('WorkBuddy 名称及标识归腾讯公司及其关联公司所有。本应用仅在「接入应用」页展示 WorkBuddy 的实际应用图标，用于标识可接入的第三方应用，不代表官方合作、赞助或背书。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xxs })
        .width('100%')

      Text('隐私与权限')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
        .width('100%')
      Text('所有推理在本机完成；对话、提示词和 API Key 不会上传。API 仅监听 127.0.0.1，外部应用需要当前 API Key。应用的联网权限只用于访问 Matrix社区接口与模型下载地址；后台运行权限用于在关闭窗口后保持本地服务。唯一会写入应用外部文件的操作是你主动触发的「接入 WorkBuddy」，且写入前会请求系统授权并保留备份。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xxs })
        .width('100%')
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  licenseFooter() {
    ModalFooter({
      showCancel: false,
      confirmLabel: '知道了',
      confirmVariant: AppButtonKind.PRIMARY,
      onConfirm: () => {
        this.licenseOpen = false;
      }
    })
  }

  build() {
    Stack() {
      Scroll() {
        Row() {
          Column() {
            this.windowCard()
            this.inferenceCard()
            this.accessCard()
            this.aboutCard()
          }
          .width('100%')
          .constraintSize({ maxWidth: Layout.settingsMax })
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .justifyContent(FlexAlign.Center)
        .padding({
          left: Layout.pagePadX,
          right: Layout.pagePadX,
          top: Layout.pagePadY,
          bottom: Layout.pagePadY
        })
      }
      .width('100%')
      .height('100%')
      .scrollBar(BarState.Auto)
      .edgeEffect(EdgeEffect.None)
      .align(Alignment.Top)

      if (this.licenseOpen) {
        ModalFrame({
          title: '开源许可与模型来源',
          subtitle: 'infiniLLM推理器如何运行、使用了什么，以及如何保护你的数据',
          maxWidth: 600,
          contentMaxHeight: 400,
          onClose: () => {
            this.licenseOpen = false;
          }
        }) {
          this.licenseContent()
          this.licenseFooter()
        }
      }
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.bg_page'))
    .clip(true)
  }
}
