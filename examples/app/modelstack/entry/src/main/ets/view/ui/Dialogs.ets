/*
 * infiniLLM推理器 — 轻提示 / 剪贴板（统一入口）
 */
import { promptAction } from '@kit.ArkUI';
import { pasteboard } from '@kit.BasicServicesKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { LogService } from '../../service/LogService';

const TAG: string = 'Dialogs';

/** 轻提示（2 秒） */
export function toast(message: string): void {
  try {
    promptAction.showToast({ message: message, duration: 2000 });
  } catch (err) {
    const error: BusinessError = err as BusinessError;
    LogService.warn(TAG, `Toast 失败：${error.message}`);
  }
}

/** 复制到剪贴板 + 提示（successMessage 为完整提示语，如「Base URL 已复制」） */
export function copyText(text: string, successMessage: string): void {
  try {
    const data = pasteboard.createData(pasteboard.MIMETYPE_TEXT_PLAIN, text);
    pasteboard.getSystemPasteboard().setDataSync(data);
    toast(successMessage);
  } catch (err) {
    const error: BusinessError = err as BusinessError;
    LogService.warn(TAG, `复制失败：${error.message}`);
    toast('复制失败，请重试');
  }
}
