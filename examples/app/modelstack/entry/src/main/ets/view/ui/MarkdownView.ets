/*
 * infiniLLM推理器 — 助手回复的 Markdown 渲染（原生 Text/Span，不执行模型输出）
 *
 * 支持：段落、标题、列表、引用、分隔线、围栏代码块、行内代码、粗体。
 * 代码块：深色代码卡 + 语言标签 + 语法高亮 + 横向滚动 + 独立复制按钮。
 * 不支持 HTML/图片/远程资源；所有内容都只作为文本显示。
 */
import {
  CodeLine, CodeToken, displayLanguage, highlightCode, MdBlock, MdInline, parseInline, parseMarkdown
} from '../../model/Markdown';
import { AppButton, AppButtonSize, AppButtonVariant } from './UiKit';
import { AppIcon } from './Icons';
import { Radius, Space, Type, Weight } from './Theme';
import { copyText } from './Dialogs';

@Component
export struct MarkdownView {
  @Prop content: string = '';
  /** 流式生成中暂不允许复制不完整的代码块 */
  @Prop allowCopy: boolean = true;

  private headingSize(level: number): number {
    if (level <= 1) {
      return Type.headingSize;
    }
    if (level === 2) {
      return Type.titleSize;
    }
    return Type.bodySize;
  }

  private headingLine(level: number): number {
    if (level <= 1) {
      return Type.headingLine;
    }
    if (level === 2) {
      return Type.titleLine;
    }
    return Type.bodyLine;
  }

  private blockKey(block: MdBlock, index: number): string {
    return `${index}|${block.type}|${block.level}|${block.marker}|${block.lang}|${block.text}|${block.code}`;
  }

  private lineKey(line: CodeLine, index: number): string {
    return `${index}|${JSON.stringify(line.tokens)}`;
  }

  private tokenKey(token: CodeToken, index: number): string {
    return `${index}|${token.kind}|${token.text}`;
  }

  private displayCode(text: string): string {
    return text.replace(/\t/g, '\u00A0\u00A0').replace(/ /g, '\u00A0');
  }

  private tokenColor(kind: string): ResourceColor {
    switch (kind) {
      case 'keyword':
        return $r('app.color.code_keyword');
      case 'function':
        return $r('app.color.code_function');
      case 'string':
        return $r('app.color.code_string');
      case 'number':
        return $r('app.color.code_number');
      case 'type':
        return $r('app.color.code_type');
      case 'comment':
        return $r('app.color.code_comment');
      case 'punct':
        return $r('app.color.code_punct');
      default:
        return $r('app.color.code_text');
    }
  }

  /** 行内文字：普通 / 粗体 / 行内代码；不解析 HTML 或链接。 */
  @Builder
  inlineText(text: string, fontSize: number, lineHeight: number, weight: FontWeight, color: ResourceColor) {
    Text() {
      ForEach(parseInline(text), (segment: MdInline, index: number) => {
        if (segment.kind === 'code') {
          Span(segment.text)
            .fontSize(Type.monoSize)
            .fontFamily('monospace')
            .fontWeight(Weight.body)
            .fontColor($r('app.color.brand'))
            .textBackgroundStyle({ color: $r('app.color.brand_soft'), radius: Radius.xs })
        } else if (segment.kind === 'bold') {
          Span(segment.text)
            .fontSize(fontSize)
            .fontWeight(Weight.strong)
            .fontColor(color)
        } else {
          Span(segment.text)
            .fontSize(fontSize)
            .fontWeight(weight)
            .fontColor(color)
        }
      }, (segment: MdInline, index: number) => `${index}|${segment.kind}|${segment.text}`)
    }
    .constraintSize({ maxWidth: '100%' })
    .fontSize(fontSize)
    .lineHeight(lineHeight)
    .fontWeight(weight)
    .fontColor(color)
    .copyOption(CopyOptions.LocalDevice)
  }

  @Builder
  paragraphBlock(block: MdBlock) {
    Column() {
      this.inlineText(block.text, Type.bodySize, Type.bodyLine, Weight.body, $r('app.color.text_primary'))
    }
    .alignItems(HorizontalAlign.Start)
    .constraintSize({ maxWidth: '100%' })
    .margin({ bottom: Space.xs })
  }

  @Builder
  headingBlock(block: MdBlock) {
    Column() {
      this.inlineText(block.text, this.headingSize(block.level), this.headingLine(block.level),
        Weight.strong, $r('app.color.text_primary'))
    }
    .alignItems(HorizontalAlign.Start)
    .constraintSize({ maxWidth: '100%' })
    .margin({ top: Space.xxs, bottom: Space.xs })
  }

  @Builder
  listBlock(block: MdBlock) {
    Column() {
      this.inlineText(`${block.marker} ${block.text}`, Type.bodySize, Type.bodyLine,
        Weight.body, $r('app.color.text_primary'))
    }
    .alignItems(HorizontalAlign.Start)
    .constraintSize({ maxWidth: '100%' })
    .padding({ left: block.level * Space.md })
    .margin({ bottom: Space.xxs })
  }

  @Builder
  quoteBlock(block: MdBlock) {
    Column() {
      this.inlineText(block.text, Type.bodySize, Type.bodyLine, Weight.body, $r('app.color.text_secondary'))
    }
    .alignItems(HorizontalAlign.Start)
    .constraintSize({ maxWidth: '100%' })
    .padding({ left: Space.sm })
    .border({ width: { left: 2 }, color: $r('app.color.brand_border') })
    .margin({ bottom: Space.xs })
  }

  @Builder
  ruleBlock() {
    Column() {
      Row()
        .width('100%')
        .height(1)
        .backgroundColor($r('app.color.border'))
    }
    .width('100%')
    .margin({ top: Space.xxs, bottom: Space.sm })
  }

  @Builder
  codeLine(line: CodeLine) {
    Text() {
      if (line.tokens.length === 0) {
        Span('\u00A0')
          .fontFamily('monospace')
          .fontSize(Type.codeSize)
          .fontColor($r('app.color.code_text'))
      } else {
        ForEach(line.tokens, (token: CodeToken, index: number) => {
          Span(this.displayCode(token.text))
            .fontFamily('monospace')
            .fontSize(Type.codeSize)
            .fontWeight(Weight.body)
            .fontColor(this.tokenColor(token.kind))
            .fontStyle(token.kind === 'comment' ? FontStyle.Italic : FontStyle.Normal)
        }, (token: CodeToken, index: number) => this.tokenKey(token, index))
      }
    }
    .fontFamily('monospace')
    .fontSize(Type.codeSize)
    .lineHeight(Type.codeLine)
    .fontColor($r('app.color.code_text'))
    .maxLines(1)
  }

  @Builder
  codeBlock(block: MdBlock) {
    Column() {
      Row() {
        Text(displayLanguage(block.lang))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.code_muted'))
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .layoutWeight(1)
        AppButton({
          label: '复制代码',
          variant: AppButtonVariant.CODE_GHOST,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.COPY,
          enabledState: block.code.length > 0 && this.allowCopy,
          onTap: () => {
            if (block.code.length > 0 && this.allowCopy) {
              copyText(block.code, '代码已复制');
            }
          }
        })
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)
      .padding({ left: Space.sm, right: Space.xs, top: 1, bottom: 1 })
      .backgroundColor($r('app.color.code_header_bg'))
      .border({ width: { bottom: 1 }, color: $r('app.color.code_border') })

      if (block.code.length === 0) {
        Text('（空代码块）')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.code_muted'))
          .padding({ left: Space.sm, right: Space.sm, top: Space.xs, bottom: Space.xs })
          .width('100%')
      } else {
        Scroll() {
          Column() {
            ForEach(highlightCode(block.code, block.lang), (line: CodeLine, index: number) => {
              this.codeLine(line)
            }, (line: CodeLine, index: number) => this.lineKey(line, index))
          }
          .alignItems(HorizontalAlign.Start)
          .constraintSize({ minWidth: '100%' })
          .padding({ left: Space.sm, right: Space.sm, top: Space.xs, bottom: Space.xs })
        }
        .width('100%')
        .scrollable(ScrollDirection.Horizontal)
        .scrollBar(BarState.Auto)
        .edgeEffect(EdgeEffect.None)
      }
    }
    .width('100%')
    .backgroundColor($r('app.color.code_bg'))
    .border({ width: 1, color: $r('app.color.code_border') })
    .borderRadius(Radius.lg)
    .clip(true)
    .margin({ top: Space.xxs, bottom: Space.sm })
  }

  build() {
    Column() {
      ForEach(parseMarkdown(this.content), (block: MdBlock, index: number) => {
        if (block.type === 'heading') {
          this.headingBlock(block)
        } else if (block.type === 'list') {
          this.listBlock(block)
        } else if (block.type === 'quote') {
          this.quoteBlock(block)
        } else if (block.type === 'rule') {
          this.ruleBlock()
        } else if (block.type === 'code') {
          this.codeBlock(block)
        } else {
          this.paragraphBlock(block)
        }
      }, (block: MdBlock, index: number) => this.blockKey(block, index))
    }
    .constraintSize({ maxWidth: '100%' })
    .alignItems(HorizontalAlign.Start)
  }
}
