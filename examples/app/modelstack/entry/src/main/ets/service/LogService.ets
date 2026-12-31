/*
 * infiniLLM推理器 — 日志总线
 *
 * 进程内环形缓冲 + 订阅广播；UI 用它渲染「最近日志」，HTTP 层用它记录请求。
 */

import { hilog } from '@kit.PerformanceAnalysisKit';
import { LogItem, LogLevel } from '../model/Types';

const DOMAIN: number = 0x0C1A;
const MAX_ITEMS: number = 300;

export type LogListener = (item: LogItem) => void;

class LogServiceClass {
  private items: LogItem[] = [];
  private listeners: LogListener[] = [];
  private seq: number = 1;
  private minLevel: LogLevel = LogLevel.INFO;

  setLevel(level: LogLevel): void {
    this.minLevel = level;
  }

  private weight(level: LogLevel): number {
    switch (level) {
      case LogLevel.DEBUG:
        return 0;
      case LogLevel.INFO:
        return 1;
      case LogLevel.WARN:
        return 2;
      case LogLevel.ERROR:
        return 3;
      default:
        return 1;
    }
  }

  log(level: LogLevel, tag: string, message: string): void {
    if (this.weight(level) < this.weight(this.minLevel)) {
      return;
    }
    const item: LogItem = {
      id: this.seq++,
      time: Date.now(),
      level: level,
      tag: tag,
      message: message
    };
    this.items.push(item);
    if (this.items.length > MAX_ITEMS) {
      this.items.shift();
    }
    switch (level) {
      case LogLevel.ERROR:
        hilog.error(DOMAIN, tag, '%{public}s', message);
        break;
      case LogLevel.WARN:
        hilog.warn(DOMAIN, tag, '%{public}s', message);
        break;
      case LogLevel.DEBUG:
        hilog.debug(DOMAIN, tag, '%{public}s', message);
        break;
      default:
        hilog.info(DOMAIN, tag, '%{public}s', message);
        break;
    }
    for (const listener of this.listeners) {
      listener(item);
    }
  }

  debug(tag: string, message: string): void {
    this.log(LogLevel.DEBUG, tag, message);
  }

  info(tag: string, message: string): void {
    this.log(LogLevel.INFO, tag, message);
  }

  warn(tag: string, message: string): void {
    this.log(LogLevel.WARN, tag, message);
  }

  error(tag: string, message: string): void {
    this.log(LogLevel.ERROR, tag, message);
  }

  /** 倒序（最新在前） */
  recent(limit: number): LogItem[] {
    const out: LogItem[] = [];
    for (let i = this.items.length - 1; i >= 0 && out.length < limit; i--) {
      out.push(this.items[i]);
    }
    return out;
  }

  subscribe(listener: LogListener): void {
    this.listeners.push(listener);
  }

  unsubscribe(listener: LogListener): void {
    const index = this.listeners.indexOf(listener);
    if (index >= 0) {
      this.listeners.splice(index, 1);
    }
  }
}

export const LogService: LogServiceClass = new LogServiceClass();
