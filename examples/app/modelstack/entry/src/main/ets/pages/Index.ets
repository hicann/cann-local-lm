/*
 * infiniLLM推理器 — 应用外壳
 * 左侧：品牌、3 个主导航、下载指示、服务状态、设置；右侧：按任务切换 4 个页面。
 * 侧栏常驻服务状态与下载进度；所有页面共用同一服务层状态源。
 */
import { appService } from '../service/AppService';
import { downloadManager, isActiveDownloadState } from '../service/DownloadManager';
import { DownloadTask } from '../model/Types';
import { BRAND_TAGLINE } from '../model/Brand';
import { Layout, Radius, Space, Type, Weight } from '../view/ui/Theme';
import { AppIcon, IconView } from '../view/ui/Icons';
import { ModelsPage } from '../view/ModelsPage';
import { ChatPage } from '../view/ChatPage';
import { ConnectPage } from '../view/ConnectPage';
import { SettingsPage } from '../view/SettingsPage';
import { toast } from '../view/ui/Dialogs';

@Component
struct SidebarNavItem {
  @Prop label: string = '';
  @Prop icon: AppIcon = AppIcon.MODELS;
  @Prop active: boolean = false;
  onTap: () => void = () => {
  };
  @State hovered: boolean = false;

  build() {
    Row() {
      IconView({
        icon: this.icon,
        iconSize: Layout.iconMd,
        color: this.active ? $r('app.color.brand') : $r('app.color.text_secondary')
      })
        .margin({ right: Space.sm })
      Text(this.label)
        .fontSize(Type.navSize)
        .lineHeight(Type.navLine)
        .fontWeight(this.active ? Weight.emphasis : Weight.body)
        .fontColor(this.active ? $r('app.color.brand') : $r('app.color.text_secondary'))
        .maxLines(1)
    }
    .width('100%')
    .constraintSize({ minHeight: Layout.navItem })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.md)
    .backgroundColor(this.active ? $r('app.color.brand_soft') : (this.hovered ? $r('app.color.bg_hover') : Color.Transparent))
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.BUTTON)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.active)
    .accessibilityText(this.label)
    .onHover((isHover: boolean) => {
      this.hovered = isHover;
    })
    .onClick(() => {
      this.onTap();
    })
  }
}

@Entry
@Component
struct Index {
  @StorageLink('modelsTab') modelsTab: number = 0;
  @State page: number = 1;
  @State serviceRunning: boolean = true;
  @State hostPort: string = '';
  @State loadedCount: number = 0;
  @State defaultModelName: string = '';
  @State downloadVisible: boolean = false;
  @State downloadFailed: boolean = false;
  @State downloadLabel: string = '';
  @State downloadModel: string = '';
  @State downloadTaskId: string = '';

  private timerId: number = -1;
  private alive: boolean = true;

  aboutToAppear(): void {
    this.alive = true;
    const initialTab: number = appService.models().length > 0 ? 0 : 1;
    AppStorage.setOrCreate('modelsTab', initialTab);
    this.modelsTab = initialTab;
    this.refreshSidebar();
    this.timerId = setInterval(() => {
      this.refreshSidebar();
    }, 500);
  }

  aboutToDisappear(): void {
    this.alive = false;
    if (this.timerId >= 0) {
      clearInterval(this.timerId);
      this.timerId = -1;
    }
  }

  private refreshSidebar(): void {
    const status = appService.serviceStatus();
    this.serviceRunning = status.running;
    this.hostPort = appService.hostPort();
    const loaded = appService.loadedModels();
    const defaultModel = appService.defaultModel();
    this.loadedCount = loaded.length;
    this.defaultModelName = defaultModel !== null ? defaultModel.name : '';

    const tasks: DownloadTask[] = downloadManager.list();
    const activeTasks: DownloadTask[] = [];
    let failedTask: DownloadTask | null = null;
    for (const task of tasks) {
      if (isActiveDownloadState(task.state)) {
        activeTasks.push(task);
      } else if (task.state === 'failed' && failedTask === null) {
        failedTask = task;
      }
    }
    if (activeTasks.length > 0) {
      this.downloadVisible = true;
      this.downloadFailed = false;
      const primary: DownloadTask = activeTasks[0];
      this.downloadTaskId = primary.id;
      this.downloadModel = activeTasks.length > 1
        ? `${primary.modelName} 等 ${activeTasks.length} 个模型` : primary.modelName;
      let downloaded: number = 0;
      let total: number = 0;
      let anyRunning: boolean = false;
      let anyPaused: boolean = false;
      let anyInstalling: boolean = false;
      for (const task of activeTasks) {
        downloaded += task.downloadedBytes;
        total += task.totalBytes;
        if (task.state === 'running') {
          anyRunning = true;
        } else if (task.state === 'paused') {
          anyPaused = true;
        } else {
          anyInstalling = true;
        }
      }
      const pct: number = total > 0
        ? Math.max(0, Math.min(100, Math.floor(downloaded * 100 / total))) : 0;
      if (anyRunning) {
        this.downloadLabel = `下载中 ${pct}%`;
      } else if (anyInstalling) {
        this.downloadLabel = '正在校验并安装…';
      } else if (anyPaused) {
        this.downloadLabel = `已暂停 ${pct}%`;
      } else {
        this.downloadLabel = `下载中 ${pct}%`;
      }
    } else if (failedTask !== null) {
      this.downloadVisible = true;
      this.downloadFailed = true;
      this.downloadTaskId = failedTask.id;
      this.downloadModel = failedTask.modelName;
      this.downloadLabel = '下载失败';
    } else {
      this.downloadVisible = false;
      this.downloadFailed = false;
      this.downloadLabel = '';
      this.downloadModel = '';
      this.downloadTaskId = '';
    }
  }

  private goNav(target: number): void {
    if (target === 0) {
      this.modelsTab = appService.models().length > 0 ? 0 : 1;
    }
    this.page = target;
  }

  private goModelsMy(): void {
    this.modelsTab = 0;
    this.page = 0;
  }

  private openModelsFromNav(): void {
    this.page = 0;
    this.modelsTab = appService.models().length > 0 ? 0 : 1;
  }

  private openModelsFromDownload(): void {
    const installed: boolean = appService.models().some((entry) => entry.id === this.downloadTaskId);
    this.modelsTab = installed ? 0 : 1;
    this.page = 0;
  }

  private async toggleService(): Promise<void> {
    if (this.serviceRunning) {
      toast('本地服务随应用运行，如需停止请退出应用');
      return;
    }
    const ok: boolean = await appService.ensureService();
    this.refreshSidebar();
    toast(ok ? '服务已启动' : '服务启动失败，请检查端口是否被占用');
  }

  @Builder
  sidebar() {
    Column() {
      Column() {
        Image($r('app.media.brand_logo'))
          .width(Layout.sidebarLogo)
          .height(Layout.sidebarLogo)
        Text(BRAND_TAGLINE)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .textAlign(TextAlign.Center)
          .margin({ top: Space.md })
      }
      .width('100%')
      .alignItems(HorizontalAlign.Center)
      .padding({ top: Space.sm, bottom: Space.lg })

      Column() {
        SidebarNavItem({
          label: '对话',
          icon: AppIcon.CHAT,
          active: this.page === 1,
          onTap: () => {
            this.page = 1;
          }
        })
        SidebarNavItem({
          label: '模型管理',
          icon: AppIcon.MODELS,
          active: this.page === 0,
          onTap: () => {
            this.openModelsFromNav();
          }
        })
          .margin({ top: Space.xxs })
        SidebarNavItem({
          label: '接入应用',
          icon: AppIcon.CONNECT,
          active: this.page === 2,
          onTap: () => {
            this.page = 2;
          }
        })
          .margin({ top: Space.xxs })
      }
      .width('100%')
      .alignItems(HorizontalAlign.Start)

      Blank()

      if (this.downloadVisible) {
        Row() {
          IconView({
            icon: this.downloadFailed ? AppIcon.WARNING : AppIcon.DOWNLOAD,
            iconSize: Layout.iconMd,
            color: this.downloadFailed ? $r('app.color.danger') : $r('app.color.brand')
          })
            .margin({ right: Space.xs })
          Column() {
            Text(this.downloadLabel)
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontWeight(Weight.emphasis)
              .fontColor(this.downloadFailed ? $r('app.color.danger') : $r('app.color.text_primary'))
              .maxLines(1)
            Text(this.downloadModel)
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontColor($r('app.color.text_tertiary'))
              .maxLines(1)
              .textOverflow({ overflow: TextOverflow.Ellipsis })
              .margin({ top: 1 })
          }
          .layoutWeight(1)
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .padding({ left: Space.sm, right: Space.xs, top: Space.xs, bottom: Space.xs })
        .backgroundColor($r('app.color.bg_surface'))
        .border({ width: 1, color: this.downloadFailed ? $r('app.color.danger_border') : $r('app.color.border') })
        .borderRadius(Radius.lg)
        .margin({ bottom: Space.xs })
        .accessibilityRole(AccessibilityRoleType.BUTTON)
        .accessibilityGroup(true)
        .accessibilityLevel('yes')
        .accessibilityText(`${this.downloadLabel}，${this.downloadModel}，打开模型页`)
        .onClick(() => {
          this.openModelsFromDownload();
        })
      }

      Column() {
        Row() {
          Row()
            .width(8)
            .height(8)
            .borderRadius(4)
            .backgroundColor(this.serviceRunning ? $r('app.color.success') : $r('app.color.danger'))
            .margin({ right: Space.xs })
          Text(this.serviceRunning ? '服务运行中' : '服务未启动')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontWeight(Weight.emphasis)
            .fontColor(this.serviceRunning ? $r('app.color.success') : $r('app.color.danger'))
            .layoutWeight(1)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        Text(this.hostPort)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .margin({ top: Space.xxs })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
        Text(this.loadedCount > 0
          ? (this.loadedCount > 1 ? `${this.loadedCount} 个模型运行中` : `运行中：${this.defaultModelName}`)
          : '未加载模型')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .margin({ top: 1 })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
      }
      .width('100%')
      .alignItems(HorizontalAlign.Start)
      .padding({ left: Space.sm, right: Space.xs, top: Space.sm, bottom: Space.sm })
      .backgroundColor($r('app.color.bg_surface'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.lg)
      .margin({ bottom: Space.xs })
      .accessibilityRole(AccessibilityRoleType.BUTTON)
      .accessibilityGroup(true)
      .accessibilityLevel('yes')
      .accessibilityText(`服务状态：${this.serviceRunning ? '运行中' : '未启动'}，${this.hostPort}，${this.loadedCount > 0 ? this.loadedCount + ' 个模型运行中' : '未加载模型'}，打开接入应用`)
      .onClick(() => {
        this.page = 2;
      })

      SidebarNavItem({
        label: '设置',
        icon: AppIcon.SETTINGS,
        active: this.page === 3,
        onTap: () => {
          this.page = 3;
        }
      })
    }
    .width(Layout.sidebar)
    .height('100%')
    .padding({ left: Space.md, right: Space.md, top: Layout.pagePadY, bottom: Space.lg })
    .backgroundColor($r('app.color.bg_sidebar'))
    .border({ width: { right: 1 }, color: $r('app.color.border') })
  }

  build() {
    Row() {
      this.sidebar()

      Column() {
        if (this.page === 0) {
          ModelsPage()
        } else if (this.page === 1) {
          ChatPage({
            onNavigateModels: () => {
              this.goModelsMy();
            }
          })
        } else if (this.page === 2) {
          ConnectPage({
            onNavigateModels: () => {
              this.goModelsMy();
            }
          })
        } else {
          SettingsPage({
            onNavigateConnect: () => {
              this.goNav(2);
            }
          })
        }
      }
      .layoutWeight(1)
      .height('100%')
      .backgroundColor($r('app.color.bg_page'))
      .clip(true)
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.bg_page'))
    .onAreaChange((oldValue: Area, newValue: Area) => {
      // 根容器只用于可选的响应式调试打点；布局由各页面自行处理
      const w: number = parseFloat(`${newValue.width}`);
      if (isNaN(w) || w <= 0) {
        return;
      }
    })
  }
}
