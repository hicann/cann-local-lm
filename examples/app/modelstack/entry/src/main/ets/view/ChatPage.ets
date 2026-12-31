/*
 * infiniLLM推理器 — 对话测试页
 * 应用级 ChatSession 单例保证切页不丢对话/草稿/生成；流式展示 TPS（首字后生成速度）、首字耗时、tokens 与总耗时。
 */
import { common } from '@kit.AbilityKit';
import { fileIo as fs, picker } from '@kit.CoreFileKit';
import { appService } from '../service/AppService';
import { engineService } from '../service/EngineService';
import {
  CHAT_NO_MODEL,
  CHAT_NO_VISION,
  chatSession,
  ChatItem,
  MAX_ATTACHED_IMAGES
} from '../service/ChatSession';
import { ModelEntry, ModelSource } from '../model/Types';
import { formatBytes, formatDuration, formatTps } from '../model/Format';
import { Inset, Layout, Radius, Space, Type, Weight } from './ui/Theme';
import { AppButton, AppButtonSize, AppButtonVariant, EmptyState, IconButton, InlineNotice, PillBadge } from './ui/UiKit';
import { AppButtonKind, ModalFooter, ModalFrame } from './ui/Modal';
import { AppIcon, IconView } from './ui/Icons';
import { Tone } from './ui/Tone';
import { toast } from './ui/Dialogs';
import { MarkdownView } from './ui/MarkdownView';

@Component
export struct ChatPage {
  @State items: ChatItem[] = [];
  @State input: string = '';
  @State streaming: string = '';
  @State generating: boolean = false;
  @State elapsedText: string = '';
  @State elapsedLabel: string = '';
  @State loaded: boolean = false;
  @State loadedModels: ModelEntry[] = [];
  @State modelName: string = '';
  @State currentModelId: string = '';
  @State defaultModelId: string = '';
  @State modelPickerOpen: boolean = false;
  @State transitioning: boolean = false;
  @State transitionModel: string = '';
  @State expandedErrorId: number = 0;
  @State composerFocused: boolean = false;
  @State inputHeight: number = 42;
  @State hasVision: boolean = false;
  @State pendingImages: string[] = [];

  onNavigateModels: () => void = () => {
  };

  private scroller: Scroller = new Scroller();
  private inputController: TextAreaController = new TextAreaController();
  private timerId: number = -1;
  private lastItemCount: number = 0;
  private lastGenerating: boolean = false;
  private lastStreamingLen: number = 0;
  private lastScrollAt: number = 0;
  private scrollScheduled: boolean = false;
  private enterHandledAt: number = 0;

  private sessionListener: () => void = () => {
    this.applySession(false);
  };

  aboutToAppear(): void {
    this.refreshModel();
    chatSession.subscribe(this.sessionListener);
    this.applySession(true);
    this.timerId = setInterval(() => {
      this.refreshModel();
      if (this.generating) {
        this.elapsedLabel = `${(chatSession.elapsedMs() / 1000).toFixed(1)} s`;
      } else if (this.elapsedLabel.length > 0) {
        this.elapsedLabel = '';
      }
    }, 500);
  }

  aboutToDisappear(): void {
    chatSession.unsubscribe(this.sessionListener);
    if (this.timerId >= 0) {
      clearInterval(this.timerId);
      this.timerId = -1;
    }
  }

  private refreshModel(): void {
    this.loaded = engineService.isLoaded();
    this.loadedModels = appService.loadedModels();
    const current: ModelEntry | null = chatSession.currentModel();
    this.modelName = current !== null ? current.name : '';
    this.currentModelId = current !== null ? current.id : '';
    this.defaultModelId = appService.defaultModelId();
    this.hasVision = current !== null && (current.hasVision === true || engineService.supportsVision(current.id));
    this.transitioning = engineService.isTransitioning();
    this.transitionModel = this.transitioning ? engineService.transitionInfo().modelName : '';
  }

  private calcInputHeight(text: string): number {
    if (text.length === 0) {
      return 42;
    }
    const hardLines: number = text.split('\n').length;
    const softLines: number = Math.ceil(text.length / 30);
    const lines: number = Math.min(4, Math.max(1, Math.max(hardLines, softLines)));
    return 42 + (lines - 1) * 22;
  }

  /** 把会话快照同步到页面；新消息/开始生成立即滚到底，流式增长时节流滚动 */
  private applySession(force: boolean): void {
    const prevCount: number = this.lastItemCount;
    const prevGenerating: boolean = this.lastGenerating;
    const prevStreamLen: number = this.lastStreamingLen;
    this.items = chatSession.items.slice();
    this.pendingImages = chatSession.pendingImages.slice();
    this.streaming = chatSession.streaming;
    this.generating = chatSession.generating;
    this.elapsedText = chatSession.elapsedText;
    if (this.input !== chatSession.input) {
      this.input = chatSession.input;
      this.inputHeight = this.calcInputHeight(this.input);
    }
    if (!this.generating) {
      this.elapsedLabel = '';
    }
    this.lastItemCount = this.items.length;
    this.lastGenerating = this.generating;
    this.lastStreamingLen = this.streaming.length;

    if (force || prevCount !== this.items.length || (prevGenerating !== this.generating && this.generating)) {
      this.scrollToBottomSoon();
    } else if (this.generating && prevStreamLen !== this.streaming.length) {
      this.scheduleStreamScroll();
    }
  }

  private scrollToBottomSoon(): void {
    setTimeout(() => {
      try {
        this.scroller.scrollEdge(Edge.Bottom);
      } catch (err) {
        // 滚动失败不影响功能
      }
    }, 40);
  }

  private scheduleStreamScroll(): void {
    const now: number = Date.now();
    if (this.scrollScheduled || now - this.lastScrollAt < 80) {
      return;
    }
    this.scrollScheduled = true;
    this.lastScrollAt = now;
    setTimeout(() => {
      this.scrollScheduled = false;
      try {
        this.scroller.scrollEdge(Edge.Bottom);
      } catch (err) {
        // 忽略滚动异常
      }
    }, 80);
  }

  private sendOrStop(): void {
    if (this.generating) {
      chatSession.stop();
      return;
    }
    const code: string = chatSession.send(this.input);
    if (code === CHAT_NO_MODEL) {
      toast('请先在「模型」页加载一个模型');
    } else if (code === CHAT_NO_VISION) {
      toast('当前模型不支持图片输入');
    }
  }

  private imageDisplayUri(path: string): string {
    if (path.startsWith('file://') || path.startsWith('data:')) {
      return path;
    }
    return `file://${path}`;
  }

  private inferImageExt(uri: string): string {
    const lower: string = uri.toLowerCase();
    if (lower.endsWith('.png')) {
      return '.png';
    }
    if (lower.endsWith('.jpeg')) {
      return '.jpeg';
    }
    if (lower.endsWith('.webp')) {
      return '.webp';
    }
    if (lower.endsWith('.bmp')) {
      return '.bmp';
    }
    return '.jpg';
  }

  private stagePickedImage(uri: string, index: number): string {
    const cacheBase: string = appService.cacheDir();
    if (cacheBase.length === 0) {
      return uri;
    }
    const dir: string = cacheBase.endsWith('/') ? `${cacheBase}chat_images` : `${cacheBase}/chat_images`;
    try {
      if (!fs.accessSync(dir)) {
        fs.mkdirSync(dir, true);
      }
    } catch (dirErr) {
      try {
        fs.mkdirSync(dir, true);
      } catch (mkdirErr) {
        // ignore if already exists
      }
    }
    const target: string = `${dir}/chat_img_${Date.now()}_${index}${this.inferImageExt(uri)}`;
    let srcFd: number = -1;
    let dstFd: number = -1;
    try {
      const src = fs.openSync(uri, fs.OpenMode.READ_ONLY);
      srcFd = src.fd;
      const dst = fs.openSync(target, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
      dstFd = dst.fd;
      const buffer = new ArrayBuffer(64 * 1024);
      let offset: number = 0;
      let total: number = 0;
      while (true) {
        const readLen: number = fs.readSync(srcFd, buffer, { offset: offset });
        if (readLen <= 0) {
          break;
        }
        const slice: ArrayBuffer = buffer.slice(0, readLen);
        fs.writeSync(dstFd, slice);
        offset += readLen;
        total += readLen;
      }
      if (total <= 0) {
        return '';
      }
      return target;
    } catch (err) {
      return '';
    } finally {
      if (srcFd >= 0) {
        try {
          fs.closeSync(srcFd);
        } catch (closeErr) {
          // ignore
        }
      }
      if (dstFd >= 0) {
        try {
          fs.closeSync(dstFd);
        } catch (closeErr) {
          // ignore
        }
      }
    }
  }

  private async pickImages(): Promise<void> {
    if (!this.loaded || this.generating || !this.hasVision) {
      return;
    }
    const remaining: number = MAX_ATTACHED_IMAGES - this.pendingImages.length;
    if (remaining <= 0) {
      toast(`单次最多添加 ${MAX_ATTACHED_IMAGES} 张图片`);
      return;
    }
    const context: common.Context | null = appService.context();
    if (context === null) {
      toast('当前无法打开图片选择器');
      return;
    }
    try {
      const docPicker = new picker.DocumentViewPicker(context);
      const options: picker.DocumentSelectOptions = {
        maxSelectNumber: remaining,
        fileSuffixFilters: ['图片(.png,.jpg,.jpeg,.webp,.bmp)|.png,.jpg,.jpeg,.webp,.bmp']
      };
      const chosen: string[] = await docPicker.select(options);
      if (chosen === undefined || chosen === null || chosen.length === 0) {
        return;
      }
      const staged: string[] = [];
      for (let i = 0; i < chosen.length; i++) {
        const localPath: string = this.stagePickedImage(chosen[i], i);
        if (localPath.length > 0) {
          staged.push(localPath);
        }
      }
      if (staged.length > 0) {
        chatSession.addPendingImages(staged);
      } else {
        toast('未能读取所选图片文件');
      }
    } catch (err) {
      toast('打开图片选择器失败');
    }
  }

  private sendExample(text: string): void {
    const code: string = chatSession.send(text);
    if (code === CHAT_NO_MODEL) {
      toast('请先在「模型」页加载一个模型');
    }
  }

  private clearChat(): void {
    if (this.generating) {
      return;
    }
    chatSession.clearAll();
    this.expandedErrorId = 0;
  }

  private retryItem(id: number): void {
    if (!chatSession.retry(id)) {
      toast('请先加载模型，或等待当前生成结束');
    }
  }

  private metricsText(item: ChatItem): string {
    const modelPart: string = item.modelName.length > 0 ? `${item.modelName} · ` : '';
    if (item.stopped) {
      return `${modelPart}已停止 · 总耗时 ${formatDuration(item.durationMs)}`;
    }
    return `${modelPart}TPS ${formatTps(item.tps)} · 首字 ${formatDuration(item.ttftMs)} · ${item.tokens} tokens · 总耗时 ${formatDuration(item.durationMs)}`;
  }

  private openModelPicker(): void {
    if (this.generating) {
      toast('正在生成，请先停止再切换模型');
      return;
    }
    this.refreshModel();
    this.modelPickerOpen = true;
  }

  private pickModel(modelId: string): void {
    if (!chatSession.setModel(modelId)) {
      toast('正在生成，请先停止再切换模型');
      return;
    }
    this.modelPickerOpen = false;
    this.refreshModel();
  }

  private onComposerKey(event: KeyEvent): boolean {
    if (event.keyCode !== 2054 && event.keyCode !== 2119) {
      return false;
    }
    if (event.type !== KeyType.Down) {
      return false;
    }
    this.enterHandledAt = Date.now();
    let shift: boolean = false;
    if (event.getModifierKeyState !== undefined) {
      shift = event.getModifierKeyState(['Shift']);
    }
    if (shift) {
      try {
        const caret: CaretOffset = this.inputController.getCaretOffset();
        const offset: number = caret.index >= 0 ? caret.index : this.input.length;
        this.inputController.addText('\n', { offset: offset });
      } catch (err) {
        // 插入换行失败不影响发送
      }
      return true;
    }
    if (!this.generating && (this.input.trim().length > 0 || this.pendingImages.length > 0)) {
      this.sendOrStop();
    }
    return true;
  }

  // ── UI ────────────────────────────────────────────────────────────────

  @Builder
  modelBar() {
    Row() {
      Row() {
        PillBadge({ label: '选择模型', tone: Tone.BRAND, icon: AppIcon.CHEVRON_RIGHT })
      }
      .margin({ right: Space.sm })
      .onClick(() => {
        if (this.generating) {
          toast('正在生成，请先停止再更换模型');
          return;
        }
        this.openModelPicker();
      })
      Row()
        .width(8)
        .height(8)
        .borderRadius(4)
        .backgroundColor($r('app.color.success'))
        .margin({ right: Space.xs })
      Text(this.modelName)
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .maxLines(1)
        .textOverflow({ overflow: TextOverflow.Ellipsis })
        .constraintSize({ maxWidth: '46%' })
        .flexShrink(0)
      if (this.currentModelId.length > 0 && this.currentModelId === this.defaultModelId) {
        PillBadge({ label: '默认', tone: Tone.BRAND })
          .margin({ left: Space.xs })
      }
      if (this.hasVision) {
        PillBadge({ label: '视觉', tone: Tone.SUCCESS })
          .margin({ left: Space.xs })
      }
      Blank()
      Text(this.loadedModels.length > 1 ? `运行中 · 共 ${this.loadedModels.length} 个` : '运行中')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.success'))
        .fontWeight(Weight.emphasis)
        .margin({ left: Space.xs })
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.md, right: Space.md, top: Space.xxs, bottom: Space.xxs })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.lg)
    .margin({ bottom: Space.sm })
  }

  @Builder
  modelPickerContent() {
    Column() {
      Text('选择本次对话使用的模型；已加载模型可同时服务其他调用方。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ bottom: Space.sm })
        .width('100%')
      ForEach(this.loadedModels, (entry: ModelEntry) => {
        Row() {
          Row() {
            if (entry.id === this.currentModelId) {
              Row()
                .width(8)
                .height(8)
                .borderRadius(4)
                .backgroundColor($r('app.color.brand'))
            }
          }
          .width(18)
          .height(18)
          .borderRadius(9)
          .border({ width: entry.id === this.currentModelId ? 2 : 1, color: entry.id === this.currentModelId ? $r('app.color.brand') : $r('app.color.border_strong') })
          .justifyContent(FlexAlign.Center)
          .alignItems(VerticalAlign.Center)
          .margin({ right: Space.sm })

          Column() {
            Row() {
              Text(entry.name)
                .fontSize(Type.bodySize)
                .lineHeight(Type.bodyLine)
                .fontWeight(Weight.emphasis)
                .fontColor($r('app.color.text_primary'))
                .maxLines(1)
                .textOverflow({ overflow: TextOverflow.Ellipsis })
                .layoutWeight(1)
              if (entry.id === this.defaultModelId) {
                PillBadge({ label: '默认模型', tone: Tone.BRAND })
                  .margin({ left: Space.xs })
              }
            }
            .width('100%')
            .alignItems(VerticalAlign.Center)
            Text(`${formatBytes(entry.size)} · ${entry.source === ModelSource.LOCAL ? '本地模型' : 'Matrix社区'}`)
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontColor($r('app.color.text_tertiary'))
              .margin({ top: Space.xxs })
              .maxLines(1)
              .textOverflow({ overflow: TextOverflow.Ellipsis })
              .width('100%')
          }
          .layoutWeight(1)
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .padding(Space.sm)
        .backgroundColor(entry.id === this.currentModelId ? $r('app.color.brand_soft') : $r('app.color.bg_surface'))
        .border({
          width: 1,
          color: entry.id === this.currentModelId ? $r('app.color.brand_border') : $r('app.color.border')
        })
        .borderRadius(Radius.lg)
        .margin({ bottom: Space.xs })
        .accessibilityRole(AccessibilityRoleType.RADIO)
        .accessibilityGroup(true)
        .accessibilityLevel('yes')
        .accessibilitySelected(entry.id === this.currentModelId)
        .accessibilityText(`${entry.name}${entry.id === this.defaultModelId ? '，默认模型' : ''}`)
        .onClick(() => {
          this.pickModel(entry.id);
        })
      }, (entry: ModelEntry) => `${entry.id}|${entry.id === this.currentModelId}|${entry.id === this.defaultModelId}`)
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  modelPickerFooter() {
    ModalFooter({
      cancelLabel: '管理模型',
      confirmLabel: '完成',
      confirmVariant: AppButtonKind.PRIMARY,
      onCancel: () => {
        this.modelPickerOpen = false;
        this.onNavigateModels();
      },
      onConfirm: () => {
        this.modelPickerOpen = false;
      }
    })
  }

  @Builder
  welcome() {
    Column() {
      Column() {
        IconView({ icon: AppIcon.SPARK, iconSize: 28, color: $r('app.color.brand') })
      }
      .width(60)
      .height(60)
      .borderRadius(20)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)

      Text('和模型说句话，验证一下')
        .fontSize(Type.headingSize)
        .lineHeight(Type.headingLine)
        .fontWeight(Weight.emphasis)
        .fontColor($r('app.color.text_primary'))
        .margin({ top: Space.md })
      Text('回答只保留在本次会话中，内容不会离开这台设备。')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.xs })
        .textAlign(TextAlign.Center)

      Flex({ wrap: FlexWrap.Wrap, justifyContent: FlexAlign.Center, alignItems: ItemAlign.Center }) {
        AppButton({
          label: '用一句话介绍你自己',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          onTap: () => {
            this.sendExample('用一句话介绍你自己');
          }
        })
          .margin({ left: Space.xxs, right: Space.xxs, top: Space.sm })
        AppButton({
          label: '用 Python 写一个快速排序',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          onTap: () => {
            this.sendExample('用 Python 写一个快速排序，并用 Markdown 代码块展示。');
          }
        })
          .margin({ left: Space.xxs, right: Space.xxs, top: Space.sm })
        AppButton({
          label: '推荐一个周末放松的方法',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          onTap: () => {
            this.sendExample('推荐一个周末放松的方法');
          }
        })
          .margin({ left: Space.xxs, right: Space.xxs, top: Space.sm })
      }
      .width('100%')
      .margin({ top: Space.xs })
    }
    .width('100%')
    .padding({ top: Space.xxl, bottom: Space.xl, left: Space.lg, right: Space.lg })
    .alignItems(HorizontalAlign.Center)
  }

  @Builder
  userBubble(item: ChatItem) {
    Row() {
      Blank()
      Column() {
        if (item.images !== undefined && item.images.length > 0) {
          Row() {
            ForEach(item.images, (imgPath: string, idx: number) => {
              Image(this.imageDisplayUri(imgPath))
                .width(72)
                .height(72)
                .objectFit(ImageFit.Cover)
                .borderRadius(Radius.sm)
                .margin({ left: idx > 0 ? Space.xs : 0 })
            }, (imgPath: string, idx: number) => `${item.id}-img-${idx}-${imgPath}`)
          }
        }
        if (item.content.length > 0) {
          Text(item.content)
            .fontSize(Type.bodySize)
            .lineHeight(Type.bodyLine)
            .fontColor($r('app.color.bubble_user_text'))
            .textAlign(TextAlign.Start)
            .copyOption(CopyOptions.LocalDevice)
            .margin({ top: item.images !== undefined && item.images.length > 0 ? Space.xs : 0 })
        }
      }
      .alignItems(HorizontalAlign.Start)
      .constraintSize({ maxWidth: '78%' })
      .padding({ left: Space.md, right: Space.md, top: Space.xs, bottom: Space.xs })
      .backgroundColor($r('app.color.bubble_user_bg'))
      .borderRadius({ topLeft: Radius.md, topRight: Radius.md, bottomLeft: Radius.md, bottomRight: Radius.xs })
    }
    .width('100%')
    .margin({ bottom: Space.md })
  }

  @Builder
  errorBubble(item: ChatItem) {
    Row() {
      Column() {
        Row() {
          IconView({ icon: AppIcon.WARNING, iconSize: Layout.iconMd, color: $r('app.color.danger') })
            .margin({ right: Space.xs, top: Inset.hair })
          Text(item.errorTitle.length > 0 ? item.errorTitle : '生成失败')
            .fontSize(Type.bodySize)
            .lineHeight(Type.bodyLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
            .layoutWeight(1)
        }
        .width('100%')
        .alignItems(VerticalAlign.Top)
        Text(item.errorAdvice.length > 0 ? item.errorAdvice : '请稍后重试。')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
          .width('100%')
        if (this.expandedErrorId === item.id && item.error.length > 0) {
          Text(item.error)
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
        Row() {
          AppButton({
            label: '重试',
            variant: AppButtonVariant.SECONDARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.REFRESH,
            enabledState: this.loaded && !this.generating,
            onTap: () => {
              this.retryItem(item.id);
            }
          })
            .margin({ right: Space.xs })
          if (item.error.length > 0) {
            AppButton({
              label: this.expandedErrorId === item.id ? '收起' : '查看详情',
              variant: AppButtonVariant.GHOST,
              buttonSize: AppButtonSize.SM,
              onTap: () => {
                this.expandedErrorId = this.expandedErrorId === item.id ? 0 : item.id;
              }
            })
          }
        }
        .margin({ top: Space.sm })
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
      .padding(Space.sm)
      .backgroundColor($r('app.color.danger_soft'))
      .border({ width: 1, color: $r('app.color.danger_border') })
      .borderRadius(Radius.lg)
    }
    .width('100%')
    .margin({ bottom: Space.md })
  }

  @Builder
  assistantBubble(item: ChatItem) {
    Row() {
      Column() {
        IconView({ icon: AppIcon.SPARK, iconSize: 16, color: $r('app.color.brand') })
      }
      .width(Layout.avatar)
      .height(Layout.avatar)
      .borderRadius(9)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.xs, top: Inset.hair })

      Column() {
        if (item.error.length > 0) {
          this.errorBubble(item)
        } else {
          Column() {
            if (item.content.trim().length === 0) {
              Text('模型没有返回内容')
                .fontSize(Type.bodySize)
                .lineHeight(Type.bodyLine)
                .fontColor($r('app.color.text_tertiary'))
                .constraintSize({ maxWidth: '100%' })
            } else {
              MarkdownView({ content: item.content })
            }
          }
          .alignItems(HorizontalAlign.Start)
          .constraintSize({ maxWidth: '100%' })
          .padding({ left: Space.sm, right: Space.sm, top: Space.xs, bottom: Space.xs })
          .backgroundColor($r('app.color.bg_surface_alt'))
          .border({ width: 1, color: $r('app.color.border') })
          .borderRadius(Radius.lg)

          Text(this.metricsText(item))
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
            .maxLines(2)
            .constraintSize({ maxWidth: '100%' })
            .margin({ top: Space.xxs })
        }
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
    }
    .width('100%')
    .alignItems(VerticalAlign.Top)
    .margin({ bottom: Space.md })
  }

  @Builder
  streamingBubble() {
    Row() {
      Column() {
        IconView({ icon: AppIcon.SPARK, iconSize: 16, color: $r('app.color.brand') })
      }
      .width(Layout.avatar)
      .height(Layout.avatar)
      .borderRadius(9)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.xs, top: Inset.hair })

      Column() {
        Column() {
          if (this.streaming.length > 0) {
            MarkdownView({ content: this.streaming, allowCopy: false })
          } else {
            Text(this.elapsedText.indexOf('思考') >= 0 ? '正在思考…' : '正在准备回答…')
              .fontSize(Type.bodySize)
              .lineHeight(Type.bodyLine)
              .fontColor($r('app.color.text_tertiary'))
              .constraintSize({ maxWidth: '100%' })
          }
        }
        .alignItems(HorizontalAlign.Start)
        .constraintSize({ maxWidth: '100%' })
        .padding({ left: Space.sm, right: Space.sm, top: Space.xs, bottom: Space.xs })
        .backgroundColor($r('app.color.bg_surface_alt'))
        .border({ width: 1, color: $r('app.color.border') })
        .borderRadius(Radius.lg)

        Row() {
          LoadingProgress()
            .width(14)
            .height(14)
            .color($r('app.color.brand'))
            .margin({ right: Space.xs })
          Text(`${this.elapsedText.length > 0 ? this.elapsedText : '生成中…'} ${this.elapsedLabel}`)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
        }
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.xxs })
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
    }
    .width('100%')
    .alignItems(VerticalAlign.Top)
    .margin({ bottom: Space.md })
  }

  @Builder
  messagesArea() {
    Scroll(this.scroller) {
      Column() {
        if (this.items.length === 0 && !this.generating) {
          this.welcome()
        } else {
          ForEach(this.items, (item: ChatItem) => {
            if (item.role === 'user') {
              this.userBubble(item)
            } else {
              this.assistantBubble(item)
            }
          }, (item: ChatItem) => `${item.id}|${item.stopped}|${item.error.length > 0 ? this.expandedErrorId === item.id : false}`)
          if (this.generating) {
            this.streamingBubble()
          }
        }
      }
      .width('100%')
      .alignItems(HorizontalAlign.Start)
      .padding({ left: Space.md, right: Space.md, top: Space.xs, bottom: Space.md })
    }
    .width('100%')
    .layoutWeight(1)
    .scrollBar(BarState.Auto)
    .edgeEffect(EdgeEffect.None)
    .align(Alignment.Top)
  }

  @Builder
  composer() {
    Column() {
      Column() {
        if (this.pendingImages.length > 0) {
          Row() {
            ForEach(this.pendingImages, (imgPath: string, idx: number) => {
              Stack({ alignContent: Alignment.TopEnd }) {
                Image(this.imageDisplayUri(imgPath))
                  .width(56)
                  .height(56)
                  .objectFit(ImageFit.Cover)
                  .borderRadius(Radius.sm)
                  .border({ width: 1, color: $r('app.color.border') })
                Row() {
                  IconView({ icon: AppIcon.CLOSE, iconSize: 12, color: $r('app.color.danger_on') })
                }
                .width(18)
                .height(18)
                .borderRadius(9)
                .backgroundColor($r('app.color.danger'))
                .justifyContent(FlexAlign.Center)
                .alignItems(VerticalAlign.Center)
                .margin({ top: 2, right: 2 })
                .onClick(() => {
                  if (!this.generating) {
                    chatSession.removePendingImage(idx);
                  }
                })
              }
              .margin({ right: Space.xs })
            }, (imgPath: string, idx: number) => `pending-${idx}-${imgPath}`)
          }
          .width('100%')
          .padding({ top: Space.xs, bottom: Space.xxs })
        }

        TextArea({ placeholder: this.loaded ? '输入问题…' : '加载模型后可继续对话', text: this.input, controller: this.inputController })
          .width('100%')
          .height(this.inputHeight)
          .padding({ left: 0, right: 0, top: Space.xs, bottom: Space.xxs })
          .backgroundColor(Color.Transparent)
          .border({ width: 0, color: Color.Transparent })
          .fontSize(Type.bodySize)
          .lineHeight(Type.bodyLine)
          .fontColor($r('app.color.text_primary'))
          .placeholderColor($r('app.color.text_tertiary'))
          .caretColor($r('app.color.brand'))
          .enabled(this.loaded && !this.generating)
          .enterKeyType(EnterKeyType.Send)
          .maxLength(2000)
          .onFocus(() => {
            this.composerFocused = true;
          })
          .onBlur(() => {
            this.composerFocused = false;
          })
          .onSubmit(() => {
            // 物理键盘 Enter 已由 onKeyEvent 处理；同一按键的 onSubmit 不重复发送
            // 也不允许 Enter 在生成中触发停止（停止只由按钮负责）
            if (Date.now() - this.enterHandledAt < 300) {
              return;
            }
            if (!this.generating && (this.input.trim().length > 0 || this.pendingImages.length > 0)) {
              this.sendOrStop();
            }
          })
          .onKeyEvent((event: KeyEvent): boolean => {
            return this.onComposerKey(event);
          })
          .onChange((value: string) => {
            this.input = value;
            chatSession.setInput(value);
            this.inputHeight = this.calcInputHeight(value);
          })

        Row() {
          if (this.hasVision) {
            IconButton({
              icon: AppIcon.IMAGE,
              label: '添加图片',
              iconColor: $r('app.color.text_secondary'),
              enabledState: this.loaded && !this.generating && this.pendingImages.length < MAX_ATTACHED_IMAGES,
              onTap: () => {
                this.pickImages();
              }
            })
              .margin({ right: Space.xs })
          }
          Text('Enter 发送 · Shift+Enter 换行 · TPS=首字后速度')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
            .layoutWeight(1)
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
          AppButton({
            label: this.generating ? '停止' : '发送',
            variant: this.generating ? AppButtonVariant.GHOST_DANGER : AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: this.generating ? AppIcon.STOP : AppIcon.SEND,
            enabledState: this.generating ||
              (this.loaded && (this.input.trim().length > 0 || this.pendingImages.length > 0)),
            onTap: () => {
              this.sendOrStop();
            }
          })
            .margin({ left: Space.xs })
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
      }
      .width('100%')
      .padding({ left: Space.md, right: Space.sm, top: Space.xxs, bottom: Space.xs })
      .backgroundColor($r('app.color.bg_surface'))
      .border({ width: 1, color: this.composerFocused ? $r('app.color.brand') : $r('app.color.border_strong') })
      .borderRadius(Radius.lg)
      .onFocus(() => {
        this.composerFocused = true;
      })
      .onBlur(() => {
        this.composerFocused = false;
      })
    }
    .width('100%')
    .padding({ left: Space.md, right: Space.md, bottom: Space.md, top: Space.xxs })
  }

  @Builder
  chatCard() {
    Column() {
      if (!this.loaded) {
        InlineNotice({
          tone: Tone.WARNING,
          title: '模型已停止运行',
          message: '历史内容仍可查看；加载模型后可继续对话。',
          actionLabel: '去加载模型',
          onAction: () => {
            this.onNavigateModels();
          }
        })
          .margin({ left: Space.md, right: Space.md, top: Space.md })
      }
      Row() {
        Text('本次会话')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .fontWeight(Weight.emphasis)
          .layoutWeight(1)
        if (this.items.length > 0 || this.generating) {
          AppButton({
            label: '清空对话',
            variant: AppButtonVariant.GHOST,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.TRASH,
            enabledState: !this.generating,
            onTap: () => {
              this.clearChat();
            }
          })
        }
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)
      .padding({ left: Space.lg, right: Space.md, top: Space.xs, bottom: Space.xxs })

      this.messagesArea()
      this.composer()
    }
    .width('100%')
    .layoutWeight(1)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
    .clip(true)
  }

  @Builder
  noModelCard() {
    Column() {
      if (this.transitioning) {
        EmptyState({
          icon: AppIcon.SPARK,
          title: '模型正在加载中',
          message: '加载完成后就可以开始对话，请稍候。'
        })
      } else {
        EmptyState({
          icon: AppIcon.CHAT,
          title: '先运行一个模型，再开始对话',
          message: '到「模型」页点击「加载运行」，就能在这里测试回答速度和效果。',
          actionLabel: '去加载模型',
          onAction: () => {
            this.onNavigateModels();
          }
        })
      }
    }
    .width('100%')
    .layoutWeight(1)
    .justifyContent(FlexAlign.Center)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
  }

  build() {
    Stack() {
      Row() {
        Column() {
          if (this.loaded) {
            this.modelBar()
          }
          if (this.loaded || this.items.length > 0 || this.generating) {
            this.chatCard()
          } else {
            this.noModelCard()
          }
        }
        .height('100%')
        .width('100%')
        .constraintSize({ maxWidth: Layout.contentMax })
        .alignItems(HorizontalAlign.Start)
      }
      .width('100%')
      .height('100%')
      .justifyContent(FlexAlign.Center)
      .padding({
        left: Layout.pagePadX,
        right: Layout.pagePadX,
        top: Layout.pagePadY,
        bottom: Space.lg
      })

      if (this.modelPickerOpen) {
        ModalFrame({
          title: '切换对话模型',
          subtitle: '选择本次对话使用的已加载模型',
          maxWidth: Layout.modalMax,
          onClose: () => {
            this.modelPickerOpen = false;
          }
        }) {
          this.modelPickerContent()
          this.modelPickerFooter()
        }
      }
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.bg_page'))
  }
}
