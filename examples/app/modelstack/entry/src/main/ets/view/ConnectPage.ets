/*
 * infiniLLM推理器 — 接入其他应用页
 * 内容：连接信息（Base URL / API Key / 服务状态） + WorkBuddy 一键接入 + 其他应用调用示例。
 * 状态策略：服务状态/Key/模型/WorkBuddy 状态每 1s 刷新；WorkBuddy 点击接入时自动串联系统授权；
 * 页面离开时清理定时器并自动掩码 API Key。
 */
import { appService } from '../service/AppService';
import { workbuddyService } from '../service/WorkbuddyService';
import { maskApiKey } from '../service/ApiKeyService';
import { ErrorExplanation, explainError, SCENE_WORKBUDDY } from '../service/ErrorCatalog';
import { ModelEntry } from '../model/Types';
import { WbResult, WbState, WB_REASON_NAME, WB_REASON_NONE } from '../model/ThirdParty';
import { Layout, Radius, Space, Type, Weight } from './ui/Theme';
import { AppButton, AppButtonSize, AppButtonVariant, PillBadge, InlineNotice } from './ui/UiKit';
import { AppButtonKind, ModalFooter, ModalFrame } from './ui/Modal';
import { AppIcon, IconView } from './ui/Icons';
import { Tone } from './ui/Tone';
import { copyText, toast } from './ui/Dialogs';

@Component
export struct ConnectPage {
  @State contentW: number = 1000;
  @State serviceRunning: boolean = false;
  @State serviceStarting: boolean = false;
  @State baseUrl: string = '';
  @State apiKeyFull: string = '';
  @State apiKeyMasked: string = '';
  @State keyVisible: boolean = false;
  @State activeModelName: string = '';
  @State loadedCount: number = 0;
  @State loadedSummary: string = '';
  @State loadedPlainNames: string = '';

  @State wbReady: boolean = false;
  @State wbState: WbState = WbState.UNKNOWN;
  @State wbInstalled: boolean = true;
  @State wbAuthorized: boolean = false;
  @State wbFromRecord: boolean = false;
  @State wbDetail: string = '';
  @State wbReasonCode: string = WB_REASON_NONE;
  @State integrating: boolean = false;
  @State wbErrTitle: string = '';
  @State wbErrMsg: string = '';

  @State exampleOpen: boolean = false;
  @State resetOpen: boolean = false;
  @State resetting: boolean = false;
  @State resetError: string = '';

  onNavigateModels: () => void = () => {
  };

  private timerId: number = -1;
  private keyTimer: number = -1;
  private alive: boolean = true;

  aboutToAppear(): void {
    this.alive = true;
    this.refreshAll();
    workbuddyService.prepare().then(() => {
      if (!this.alive) {
        return;
      }
      this.wbReady = true;
      this.refreshAll();
    }).catch(() => {
      if (this.alive) {
        this.wbReady = true;
        this.refreshAll();
      }
    });
    this.timerId = setInterval(() => {
      this.refreshAll();
    }, 1000);
  }

  aboutToDisappear(): void {
    this.alive = false;
    if (this.timerId >= 0) {
      clearInterval(this.timerId);
      this.timerId = -1;
    }
    this.clearKeyTimer();
    this.keyVisible = false;
  }

  private clearKeyTimer(): void {
    if (this.keyTimer >= 0) {
      clearTimeout(this.keyTimer);
      this.keyTimer = -1;
    }
  }

  private refreshAll(): void {
    const status = appService.serviceStatus();
    this.serviceRunning = status.running;
    this.baseUrl = appService.baseUrl();
    const key: string = appService.apiKey();
    this.apiKeyFull = key;
    this.apiKeyMasked = maskApiKey(key);
    const defaultModel: ModelEntry | null = appService.defaultModel();
    const defaultId: string = appService.defaultModelId();
    this.activeModelName = defaultModel !== null ? defaultModel.name : '';
    const loaded: ModelEntry[] = appService.loadedModels();
    this.loadedCount = loaded.length;
    const plain: string[] = [];
    const summary: string[] = [];
    for (const model of loaded) {
      plain.push(model.name);
      summary.push(model.id === defaultId ? `${model.name}（默认）` : model.name);
    }
    this.loadedPlainNames = plain.join('、');
    this.loadedSummary = summary.join('、');
    // 接入流程在服务层进行；页面重建/切页回来时也要同步，避免丢失“正在接入”状态
    this.integrating = workbuddyService.isIntegrating();
    if (this.wbReady) {
      const wb = workbuddyService.status();
      this.wbState = wb.state;
      this.wbInstalled = wb.installed;
      this.wbAuthorized = wb.authorized;
      this.wbFromRecord = wb.fromRecord === true;
      this.wbDetail = wb.detail;
      this.wbReasonCode = wb.reasonCode;
    }
  }

  // ── 连接信息动作 ───────────────────────────────────────────────────────

  private copyBaseUrl(): void {
    copyText(this.baseUrl, 'Base URL 已复制');
  }

  private copyApiKey(): void {
    const key: string = appService.apiKey();
    if (key.length === 0) {
      toast('API Key 暂不可用，请稍后重试');
      return;
    }
    copyText(key, 'API Key 已复制');
  }

  private toggleKeyVisible(): void {
    this.clearKeyTimer();
    if (this.keyVisible) {
      this.keyVisible = false;
      return;
    }
    this.keyVisible = true;
    this.keyTimer = setTimeout(() => {
      this.keyVisible = false;
      this.keyTimer = -1;
    }, 15000);
  }

  private retryService(): void {
    if (this.serviceStarting) {
      return;
    }
    this.serviceStarting = true;
    appService.ensureService().then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      this.serviceStarting = false;
      this.refreshAll();
      toast(ok ? '服务已启动' : '服务启动失败，请检查端口是否被占用');
    }).catch((err: Error) => {
      if (!this.alive) {
        return;
      }
      this.serviceStarting = false;
      this.refreshAll();
      toast('服务启动失败，请重试');
    });
  }

  private copyManualConfig(): void {
    const modelName: string = this.activeModelName.length > 0 ? this.activeModelName : '（尚未加载模型）';
    const key: string = appService.apiKey();
    let text: string = `接口地址（Base URL）：${appService.baseUrl()}\nAPI Key：${key}\n模型名称：${modelName}`;
    if (this.loadedCount > 1) {
      text += `\n已加载模型（model 可填其中任意一个）：${this.loadedPlainNames}`;
    }
    copyText(text, '配置已复制');
  }

  // ── API Key 重置 ────────────────────────────────────────────────────────

  private openReset(): void {
    if (this.integrating || workbuddyService.isIntegrating()) {
      toast('WorkBuddy 正在接入，请稍后再重置');
      return;
    }
    this.clearKeyTimer();
    this.keyVisible = false;
    this.resetError = '';
    this.resetting = false;
    this.exampleOpen = false;
    this.resetOpen = true;
  }

  private closeReset(): void {
    if (this.resetting) {
      return;
    }
    this.resetOpen = false;
  }

  private confirmReset(): void {
    if (this.resetting || this.integrating || workbuddyService.isIntegrating()) {
      return;
    }
    this.resetting = true;
    this.resetError = '';
    appService.regenerateApiKey().then(() => {
      if (!this.alive) {
        return;
      }
      this.resetting = false;
      this.resetOpen = false;
      this.keyVisible = false;
      this.clearKeyTimer();
      this.refreshAll();
      toast('API Key 已重置，已接入的应用需更新接入');
    }).catch((err: Error) => {
      if (!this.alive) {
        return;
      }
      this.resetting = false;
      const exp: ErrorExplanation = explainError(err.message, 'general');
      this.resetError = `${exp.title}：${exp.advice}`;
      this.refreshAll();
    });
  }

  // ── WorkBuddy 动作与文案 ───────────────────────────────────────────────

  private hasModel(): boolean {
    return this.loadedCount > 0;
  }

  private wbBadgeLabel(): string {
    if (this.integrating) {
      return '接入中';
    }
    if (!this.wbReady || this.wbState === WbState.UNKNOWN) {
      return '检测中';
    }
    if (!this.wbInstalled) {
      return '未检测到 WorkBuddy';
    }
    if (!this.hasModel()) {
      return '待加载模型';
    }
    if (this.wbState === WbState.INTEGRATED) {
      return this.wbFromRecord ? '已接入 · 待验证' : '已接入';
    }
    if (this.wbState === WbState.STALE) {
      return this.wbReasonCode === WB_REASON_NAME ? '名称待同步' : '需更新';
    }
    if (this.wbState === WbState.ERROR) {
      return '接入失败';
    }
    return '未接入';
  }

  private wbBadgeTone(): Tone {
    if (this.integrating) {
      return Tone.BRAND;
    }
    if (!this.wbReady || this.wbState === WbState.UNKNOWN || !this.wbInstalled || !this.hasModel()) {
      return Tone.NEUTRAL;
    }
    if (this.wbState === WbState.INTEGRATED) {
      return this.wbFromRecord ? Tone.NEUTRAL : Tone.SUCCESS;
    }
    if (this.wbState === WbState.STALE) {
      return this.wbReasonCode === WB_REASON_NAME ? Tone.NEUTRAL : Tone.WARNING;
    }
    if (this.wbState === WbState.ERROR) {
      return Tone.DANGER;
    }
    return Tone.NEUTRAL;
  }

  private wbBadgeIcon(): AppIcon {
    if (this.wbState === WbState.INTEGRATED && this.wbReady && this.hasModel() && this.wbInstalled &&
      !this.integrating && !this.wbFromRecord) {
      return AppIcon.CHECK;
    }
    if (this.wbState === WbState.STALE && this.wbReasonCode === WB_REASON_NAME &&
      this.wbReady && this.hasModel() && this.wbInstalled) {
      return AppIcon.INFO;
    }
    if ((this.wbState === WbState.STALE || this.wbState === WbState.ERROR) && this.wbReady && this.hasModel() && this.wbInstalled) {
      return AppIcon.WARNING;
    }
    return AppIcon.NONE;
  }

  private wbBodyText(): string {
    if (this.integrating) {
      return '正在写入 WorkBuddy 配置…如出现系统弹窗，请允许访问配置文件。';
    }
    if (!this.wbReady || this.wbState === WbState.UNKNOWN) {
      return '正在检查 WorkBuddy 与接入状态…';
    }
    if (!this.wbInstalled) {
      return '安装 WorkBuddy 后即可一键接入；也可以点击「复制接入信息」手动配置。';
    }
    if (!this.hasModel()) {
      return '先加载一个模型，才能接入 WorkBuddy。';
    }
    if (this.wbState === WbState.INTEGRATED) {
      return this.wbDetail.length > 0
        ? this.wbDetail
        : `已接入。在 WorkBuddy 的模型选择器里选择「${this.activeModelName}」即可使用。`;
    }
    if (this.wbState === WbState.STALE || this.wbState === WbState.ERROR) {
      return this.wbDetail;
    }
    if (this.loadedCount > 1) {
      return `一键把已加载的 ${this.loadedCount} 个模型（${this.loadedPlainNames}）接入 WorkBuddy，每个模型一个条目，无需手动填写地址和 Key。`;
    }
    return `一键把当前模型「${this.activeModelName}」接入 WorkBuddy，无需手动填写地址和 Key。`;
  }

  private showAuthHint(): boolean {
    return this.wbReady && this.wbInstalled && this.hasModel() && !this.wbAuthorized &&
      !this.integrating && this.wbState !== WbState.INTEGRATED;
  }

  private wbPrimaryLabel(): string {
    if (this.integrating) {
      return '正在接入…';
    }
    if (!this.wbReady || this.wbState === WbState.UNKNOWN) {
      return '检测中…';
    }
    if (!this.wbInstalled) {
      return '复制接入信息';
    }
    if (!this.hasModel()) {
      return '去加载模型';
    }
    if (this.wbState === WbState.INTEGRATED) {
      return '打开 WorkBuddy';
    }
    if (this.wbState === WbState.STALE) {
      return this.wbReasonCode === WB_REASON_NAME ? '同步名称' : '更新接入';
    }
    if (this.wbState === WbState.ERROR) {
      return '重试';
    }
    return '一键接入';
  }

  private wbPrimaryIcon(): AppIcon {
    if (!this.wbInstalled) {
      return AppIcon.COPY;
    }
    if (!this.hasModel()) {
      return AppIcon.MODELS;
    }
    if (this.wbState === WbState.INTEGRATED) {
      return AppIcon.EXTERNAL;
    }
    if (this.wbState === WbState.STALE || this.wbState === WbState.ERROR) {
      return AppIcon.REFRESH;
    }
    return AppIcon.CONNECT;
  }

  private wbPrimaryEnabled(): boolean {
    return this.wbReady && this.wbState !== WbState.UNKNOWN && !this.integrating && !this.resetting;
  }

  private wbSecondaryLabel(): string {
    if (this.integrating || !this.wbReady || this.wbState === WbState.UNKNOWN) {
      return '';
    }
    if (!this.wbInstalled) {
      return '';
    }
    if (!this.hasModel()) {
      return '';
    }
    if (this.wbState === WbState.INTEGRATED) {
      return this.wbAuthorized ? '重新接入' : '验证并接入';
    }
    if (this.wbState === WbState.STALE) {
      return '打开 WorkBuddy';
    }
    if (this.wbState === WbState.ERROR) {
      return '复制手动配置';
    }
    if (this.wbState === WbState.NOT_INTEGRATED) {
      return '打开 WorkBuddy';
    }
    return '';
  }

  private wbSecondaryIcon(): AppIcon {
    if (this.wbState === WbState.ERROR) {
      return AppIcon.COPY;
    }
    return AppIcon.EXTERNAL;
  }

  private wbSecondaryAction(): void {
    // 已接入：重新接入/验证（弹授权）；需更新/未接入：打开 WorkBuddy；失败：复制手动配置
    if (this.wbState === WbState.INTEGRATED) {
      this.integrate();
      return;
    }
    if (this.wbState === WbState.STALE || this.wbState === WbState.NOT_INTEGRATED) {
      this.openWorkbuddy();
      return;
    }
    if (this.wbState === WbState.ERROR) {
      this.copyManualConfig();
    }
  }

  private wbPrimaryAction(): void {
    if (this.integrating || !this.wbReady || this.wbState === WbState.UNKNOWN) {
      return;
    }
    if (!this.wbInstalled) {
      this.copyManualConfig();
      return;
    }
    if (!this.hasModel()) {
      this.onNavigateModels();
      return;
    }
    if (this.wbState === WbState.INTEGRATED) {
      this.openWorkbuddy();
      return;
    }
    this.integrate();
  }

  private openWorkbuddy(): void {
    workbuddyService.openApp().then((ok: boolean) => {
      if (!ok) {
        toast('无法打开 WorkBuddy，请确认已安装');
      }
    }).catch(() => {
      toast('无法打开 WorkBuddy，请确认已安装');
    });
  }

  private integrate(): void {
    if (this.integrating) {
      return;
    }
    if (!this.hasModel()) {
      toast('请先到「模型」页加载一个模型');
      return;
    }
    this.integrating = true;
    this.wbErrTitle = '';
    this.wbErrMsg = '';
    workbuddyService.integrateSmart().then((result: WbResult) => {
      if (!this.alive) {
        return;
      }
      this.integrating = false;
      this.refreshAll();
      if (result.ok) {
        toast('已接入 WorkBuddy');
        return;
      }
      if (result.code === 'CANCELLED') {
        toast('已取消授权，未修改 WorkBuddy 配置');
        return;
      }
      if (result.code === 'BUSY') {
        toast('正在接入中，请稍候');
        return;
      }
      const exp: ErrorExplanation = explainError(`${result.code} ${result.message}`, SCENE_WORKBUDDY);
      this.wbErrTitle = exp.title;
      this.wbErrMsg = result.message.length > 0 ? result.message : exp.advice;
      toast(exp.title);
    }).catch((err: Error) => {
      if (!this.alive) {
        return;
      }
      this.integrating = false;
      this.refreshAll();
      const exp: ErrorExplanation = explainError(err.message, SCENE_WORKBUDDY);
      this.wbErrTitle = exp.title;
      this.wbErrMsg = exp.advice;
      toast(exp.title);
    });
  }

  // ── 调用示例 ───────────────────────────────────────────────────────────

  private exampleDisplay(): string {
    const model: string = this.hasModel() ? this.activeModelName : '<模型名>';
    return `curl ${this.baseUrl}/chat/completions \\\n  -H "Authorization: Bearer <API_KEY>" \\\n  -H "Content-Type: application/json" \\\n  -d '{\n    "model": "${model}",\n    "messages": [{"role": "user", "content": "你好"}]\n  }'`;
  }

  private exampleCommand(): string {
    const model: string = this.hasModel() ? this.activeModelName : '<模型名>';
    const key: string = appService.apiKey();
    return `curl ${appService.baseUrl()}/chat/completions \\\n  -H "Authorization: Bearer ${key}" \\\n  -H "Content-Type: application/json" \\\n  -d '{\n    "model": "${model}",\n    "messages": [{"role": "user", "content": "你好"}]\n  }'`;
  }

  private copyExampleCommand(): void {
    copyText(this.exampleCommand(), this.hasModel() ? '调用命令已复制' : '调用命令已复制，请先加载模型并替换模型名');
  }

  @Builder
  baseUrlGroup() {
    Column() {
      Text('BASE URL')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_secondary'))
        .letterSpacing(0.4)
      Text('其他应用调用infiniLLM推理器时使用的地址')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_tertiary'))
        .margin({ top: Space.xxs })
      Row() {
        Text(this.baseUrl)
          .fontSize(Type.monoSize)
          .lineHeight(Type.monoLine)
          .fontColor($r('app.color.text_primary'))
          .copyOption(CopyOptions.LocalDevice)
          .layoutWeight(1)
          .maxLines(2)
        Row() {
          IconView({ icon: AppIcon.COPY, iconSize: 14, color: $r('app.color.text_secondary') })
        }
        .width(24)
        .height(24)
        .borderRadius(Radius.xs)
        .justifyContent(FlexAlign.Center)
        .alignItems(VerticalAlign.Center)
        .margin({ left: Space.xxs })
        .flexShrink(0)
        .onClick(() => {
          this.copyBaseUrl();
        })
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)
      .padding({ left: Space.sm, right: Space.xs, top: Space.xxs, bottom: Space.xxs })
      .backgroundColor($r('app.color.bg_surface_alt'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.lg)
      .margin({ top: Space.xs })
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  apiKeyGroup() {
    Column() {
      Row() {
        Text('API KEY')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.text_secondary'))
          .letterSpacing(0.4)
        Blank()
        AppButton({
          label: '重置 API Key',
          variant: AppButtonVariant.GHOST_DANGER,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.REFRESH,
          enabledState: !this.integrating,
          onTap: () => {
            this.openReset();
          }
        })
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)
      Text('调用时放在 Authorization 请求头中；显示后 15 秒自动隐藏')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_tertiary'))
        .margin({ top: Space.xxs })
      Column() {
        Text(this.keyVisible ? this.apiKeyFull : this.apiKeyMasked)
          .fontSize(Type.monoSize)
          .lineHeight(Type.monoLine)
          .fontColor($r('app.color.text_primary'))
          .copyOption(CopyOptions.LocalDevice)
          .width('100%')
          .maxLines(2)
        Row() {
          Blank()
          Row() {
            IconView({
              icon: this.keyVisible ? AppIcon.EYE_OFF : AppIcon.EYE,
              iconSize: 14,
              color: $r('app.color.text_secondary')
            })
          }
          .width(24)
          .height(24)
          .borderRadius(Radius.xs)
          .justifyContent(FlexAlign.Center)
          .alignItems(VerticalAlign.Center)
          .onClick(() => {
            this.toggleKeyVisible();
          })
          Row() {
            IconView({ icon: AppIcon.COPY, iconSize: 14, color: $r('app.color.text_secondary') })
          }
          .width(24)
          .height(24)
          .borderRadius(Radius.xs)
          .justifyContent(FlexAlign.Center)
          .alignItems(VerticalAlign.Center)
          .margin({ left: Space.xxs })
          .onClick(() => {
            this.copyApiKey();
          })
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.xxs })
      }
      .width('100%')
      .alignItems(HorizontalAlign.Start)
      .padding({ left: Space.sm, right: Space.xs, top: Space.xs, bottom: Space.xs })
      .backgroundColor($r('app.color.bg_surface_alt'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.lg)
      .margin({ top: Space.xs })
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .margin({ top: Space.md })
  }

  @Builder
  connectionCard() {
    Column() {
      Row() {
        Text('连接信息')
          .fontSize(Type.titleSize)
          .lineHeight(Type.titleLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.text_primary'))
          .layoutWeight(1)
        if (this.serviceRunning) {
          PillBadge({ label: '服务运行中', tone: Tone.SUCCESS, icon: AppIcon.CHECK })
        } else {
          PillBadge({ label: '服务未启动', tone: Tone.DANGER, icon: AppIcon.WARNING })
        }
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)

      if (!this.serviceRunning) {
        InlineNotice({
          tone: Tone.WARNING,
          title: '本地服务未启动',
          message: '其他应用暂时无法调用。可以点击重试，或检查端口是否被占用。',
          actionLabel: this.serviceStarting ? '正在启动…' : '重试启动',
          onAction: () => {
            this.retryService();
          }
        })
          .margin({ top: Space.sm })
      }

      Column() {
        this.baseUrlGroup()
        this.apiKeyGroup()
      }
      .width('100%')
      .margin({ top: Space.md })

      Row() {
        IconView({ icon: AppIcon.SHIELD, iconSize: 16, color: $r('app.color.success') })
          .margin({ right: Space.xs })
        Text('仅本机可访问 · 内容不会离开这台设备')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .layoutWeight(1)
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)
      .margin({ top: Space.md })
      .padding({ top: Space.sm })
      .border({ width: { top: 1 }, color: $r('app.color.border') })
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
  otherAppsCard() {
    Column() {
      Text('其他应用')
        .fontSize(Type.titleSize)
        .lineHeight(Type.titleLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
      Text('任何支持 OpenAI API 的应用，填入上面的 Base URL 和 API Key 即可使用。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xxs })
        .width('100%')
      Row() {
        AppButton({
          label: '查看调用示例',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.ARROW_RIGHT,
          onTap: () => {
            this.exampleOpen = true;
          }
        })
      }
      .width('100%')
      .margin({ top: Space.sm })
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
  workbuddyCard() {
    Column() {
      Row() {
        Image($r('app.media.ic_workbuddy'))
          .width(44)
          .height(44)
          .objectFit(ImageFit.Contain)
          .accessibilityLevel('no')
          .margin({ right: Space.sm })

        Column() {
          Text('WorkBuddy')
            .fontSize(Type.titleSize)
            .lineHeight(Type.titleLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
          Text('接入自定义模型')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
            .margin({ top: Space.xxs })
        }
        .layoutWeight(1)
        .alignItems(HorizontalAlign.Start)

        PillBadge({
          label: this.wbBadgeLabel(),
          tone: this.wbBadgeTone(),
          icon: this.wbBadgeIcon()
        })
          .margin({ left: Space.xs })
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)

      Text(this.wbBodyText())
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.md })
        .width('100%')

      if (this.hasModel()) {
        Row() {
          Text(this.loadedCount > 1 ? '默认模型' : '当前模型')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
          Text(this.activeModelName)
            .fontSize(Type.monoSize)
            .lineHeight(Type.monoLine)
            .fontColor($r('app.color.text_primary'))
            .margin({ left: Space.xs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .layoutWeight(1)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.sm })
        .padding({ left: Space.sm, right: Space.sm, top: Space.xs, bottom: Space.xs })
        .backgroundColor($r('app.color.bg_surface_alt'))
        .border({ width: 1, color: $r('app.color.border') })
        .borderRadius(Radius.sm)
        if (this.loadedCount > 1) {
          Row() {
            Text('已加载模型')
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontColor($r('app.color.text_tertiary'))
            Text(this.loadedSummary)
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontColor($r('app.color.text_primary'))
              .margin({ left: Space.xs })
              .maxLines(2)
              .textOverflow({ overflow: TextOverflow.Ellipsis })
              .layoutWeight(1)
          }
          .width('100%')
          .alignItems(VerticalAlign.Top)
          .margin({ top: Space.xs })
          .padding({ left: Space.sm, right: Space.sm, top: Space.xs, bottom: Space.xs })
          .backgroundColor($r('app.color.bg_surface_alt'))
          .border({ width: 1, color: $r('app.color.border') })
          .borderRadius(Radius.sm)
        }
      }

      if (this.showAuthHint()) {
        Row() {
          IconView({ icon: AppIcon.INFO, iconSize: 14, color: $r('app.color.text_tertiary') })
            .margin({ right: Space.xxs, top: 2 })
          Text('首次接入或更新时会弹出系统授权，请允许访问 WorkBuddy 的配置文件。')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
            .layoutWeight(1)
        }
        .width('100%')
        .alignItems(VerticalAlign.Top)
        .margin({ top: Space.sm })
      }

      if (this.wbErrTitle.length > 0) {
        InlineNotice({
          tone: Tone.DANGER,
          title: this.wbErrTitle,
          message: this.wbErrMsg
        })
          .margin({ top: Space.sm })
      }

      Flex({ wrap: FlexWrap.Wrap, alignItems: ItemAlign.Center }) {
        AppButton({
          label: this.wbPrimaryLabel(),
          variant: AppButtonVariant.PRIMARY,
          buttonSize: AppButtonSize.MD,
          icon: this.wbPrimaryIcon(),
          loading: this.integrating,
          enabledState: this.wbPrimaryEnabled(),
          onTap: () => {
            this.wbPrimaryAction();
          }
        })
          .margin({ top: Space.md, right: Space.xs })
        if (this.wbSecondaryLabel().length > 0) {
          AppButton({
            label: this.wbSecondaryLabel(),
            variant: AppButtonVariant.SECONDARY,
            buttonSize: AppButtonSize.MD,
            icon: this.wbSecondaryIcon(),
            enabledState: !this.integrating && !this.resetting,
            onTap: () => {
              this.wbSecondaryAction();
            }
          })
            .margin({ top: Space.md })
        }
      }
      .width('100%')

      Text('接入后，在 WorkBuddy 的模型选择器中选择对应模型名即可。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_tertiary'))
        .margin({ top: Space.sm })
        .width('100%')
      Text('WorkBuddy 为第三方应用，其名称与图标归权利人所有；infiniLLM推理器与 WorkBuddy 无隶属或背书关系。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_tertiary'))
        .margin({ top: Space.xxs })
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
  exampleContent() {
    Column() {
      Text('把 API_KEY 替换为你的 Key，或直接点「复制完整命令」。地址与模型会自动填写。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .width('100%')
        .margin({ bottom: Space.sm })
      Column() {
        Text(this.exampleDisplay())
          .fontSize(Type.codeSize)
          .lineHeight(Type.codeLine)
          .fontColor($r('app.color.code_text'))
          .copyOption(CopyOptions.LocalDevice)
          .width('100%')
      }
      .width('100%')
      .padding(Space.md)
      .backgroundColor($r('app.color.code_bg'))
      .borderRadius(Radius.lg)
      Text('默认返回一次性 JSON；在请求体中加入 "stream": true 可开启流式输出。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_tertiary'))
        .margin({ top: Space.sm })
        .width('100%')
      if (this.loadedCount > 1) {
        Text(`当前已加载模型：${this.loadedSummary}。请求时把 model 换成对应模型名即可同时使用多个模型。`)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .margin({ top: Space.xxs })
          .width('100%')
      }
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  exampleFooter() {
    ModalFooter({
      cancelLabel: '关闭',
      confirmLabel: '复制完整命令',
      confirmVariant: AppButtonKind.PRIMARY,
      onCancel: () => {
        this.exampleOpen = false;
      },
      onConfirm: () => {
        this.copyExampleCommand();
      }
    })
  }

  @Builder
  resetContent() {
    Column() {
      Text('旧 API Key 会立即失效；WorkBuddy 等已接入应用需要点「更新接入」才能继续使用。正在运行的模型和服务不会中断。')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontColor($r('app.color.text_primary'))
        .width('100%')
      if (this.resetError.length > 0) {
        InlineNotice({
          tone: Tone.DANGER,
          title: '重置失败',
          message: this.resetError
        })
          .margin({ top: Space.sm })
      }
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  resetFooter() {
    ModalFooter({
      cancelLabel: '取消',
      confirmLabel: '重置',
      confirmVariant: AppButtonKind.DANGER,
      busy: this.resetting,
      onCancel: () => {
        this.closeReset();
      },
      onConfirm: () => {
        this.confirmReset();
      }
    })
  }

  build() {
    Stack() {
      Scroll() {
        Row() {
          Column() {
            if (this.contentW >= Layout.connectBreakpoint) {
              Row() {
                Column() {
                  this.connectionCard()
                  this.otherAppsCard()
                }
                .layoutWeight(1)
                .alignItems(HorizontalAlign.Start)

                Column() {
                  this.workbuddyCard()
                }
                .layoutWeight(1)
                .alignItems(HorizontalAlign.Start)
                .margin({ left: Space.lg })
              }
              .width('100%')
              .alignItems(VerticalAlign.Top)
            } else {
              Column() {
                this.connectionCard()
                this.workbuddyCard()
                this.otherAppsCard()
              }
              .width('100%')
              .alignItems(HorizontalAlign.Start)
            }
          }
          .width('100%')
          .constraintSize({ maxWidth: Layout.contentMax })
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

      if (this.exampleOpen) {
        ModalFrame({
          title: 'OpenAI 兼容调用示例',
          subtitle: '适用于支持 OpenAI API 的任意应用或脚本',
          maxWidth: 580,
          contentMaxHeight: 360,
          onClose: () => {
            this.exampleOpen = false;
          }
        }) {
          this.exampleContent()
          this.exampleFooter()
        }
      }

      if (this.resetOpen) {
        ModalFrame({
          title: '重置 API Key？',
          maxWidth: Layout.modalConfirm,
          dismissOnScrim: false,
          showClose: !this.resetting,
          onClose: () => {
            this.closeReset();
          }
        }) {
          this.resetContent()
          this.resetFooter()
        }
      }
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.bg_page'))
    .clip(true)
    .onAreaChange((oldValue: Area, newValue: Area) => {
      const w: number = parseFloat(`${newValue.width}`);
      if (!isNaN(w) && w > 0 && Math.abs(w - this.contentW) >= 1) {
        this.contentW = w;
      }
    })
  }
}
