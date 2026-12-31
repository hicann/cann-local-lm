/*
 * infiniLLM推理器 — 右下角状态栏（托盘）接入
 *
 * 2in1 设备上把应用图标加到系统状态栏（右下角托盘），使关闭主窗口、进程常驻后
 * 仍可从托盘找到并恢复窗口。依赖 Desktop Extension Kit（PC/2in1 专属能力）：
 *   - SystemCapability.PCService.StatusBarManager
 *   - 图标：rawfile 下 24vp×24vp 的 tray_white.svg / tray_black.svg，按深浅壁纸切换；
 *   - 左键：quickOperation.abilityName 传空串，改由 statusBarIconClick 事件恢复主窗口；
 *   - 右键：自定义「打开主窗口」菜单项，系统自动附加「退出」。
 *
 * 托盘图标随进程销毁而消失，因此仅在 MINIMIZE（常驻）模式下接入，真正退出时移除。
 */

import { common, Want } from '@kit.AbilityKit';
import { statusBarManager } from '@kit.DeskTopExtensionKit';
import { image } from '@kit.ImageKit';
import { BusinessError, emitter } from '@kit.BasicServicesKit';
import { BRAND_NAME, BRAND_NAME_FULL, BUNDLE_NAME } from '../model/Brand';
import { LogService } from './LogService';

const TAG: string = 'StatusBarTray';
const ABILITY_NAME: string = 'EntryAbility';

function errorText(err: BusinessError | Error): string {
  return err.message !== undefined && err.message.length > 0 ? err.message : `${err}`;
}

class StatusBarTrayClass {
  private attached: boolean = false;
  private clickListener: ((data: emitter.EventData) => void) | null = null;

  /** 载入 rawfile SVG 并转为 24vp PixelMap */
  private async loadIcon(context: common.Context, name: string): Promise<image.PixelMap> {
    const data: Uint8Array = context.resourceManager.getRawFileContentSync(name);
    const source: image.ImageSource = image.createImageSource(data.buffer as ArrayBuffer);
    return await source.createPixelMap();
  }

  /**
   * 接入右下角状态栏图标。
   * @param context UIAbilityContext（须为主线程调用）
   * @param onRestore 左键点击托盘时的恢复窗口回调
   */
  async attach(context: common.Context, onRestore: () => void): Promise<boolean> {
    if (this.attached) {
      return true;
    }
    try {
      const white: image.PixelMap = await this.loadIcon(context, 'tray_white.svg');
      const black: image.PixelMap = await this.loadIcon(context, 'tray_black.svg');
      const icons: statusBarManager.StatusBarIcon = { white: white, black: black };

      // abilityName 传空串 → 左键点击走 statusBarIconClick 事件，不弹定制面板
      const quickOperation: statusBarManager.QuickOperation = {
        title: BRAND_NAME,
        height: 1,
        abilityName: ''
      };

      const openItem: statusBarManager.StatusBarMenuItem = {
        title: '打开主窗口',
        menuAction: { abilityName: ABILITY_NAME }
      };
      const groupMenus: statusBarManager.StatusBarGroupMenu[] = [[openItem]];

      const item: statusBarManager.StatusBarItem = {
        icons: icons,
        quickOperation: quickOperation,
        statusBarGroupMenu: groupMenus,
        hoverTips: BRAND_NAME_FULL
      };

      statusBarManager.addToStatusBar(context, item);
      this.clickListener = (eventData: emitter.EventData): void => {
        const data = eventData.data;
        if (data !== undefined && data !== null && String(data['iconClickType']) === 'leftClick') {
          LogService.info(TAG, '托盘左键点击，恢复主窗口');
          onRestore();
        }
      };
      statusBarManager.on('statusBarIconClick', this.clickListener);
      this.attached = true;
      LogService.info(TAG, '已接入右下角状态栏托盘');
      return true;
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `接入状态栏托盘失败：code=${error.code} ${errorText(error)}`);
      return false;
    }
  }

  /** 显示已隐藏的主窗口（仅 showAbility，不回退 startAbility，避免 onNewWant 递归） */
  async show(context: common.UIAbilityContext): Promise<void> {
    try {
      await context.showAbility();
      LogService.info(TAG, '已通过 showAbility 恢复主窗口');
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.debug(TAG, `showAbility 无需恢复或不可用：code=${error.code} ${errorText(error)}`);
    }
  }

  /** 从托盘恢复主窗口：优先 showAbility（已隐藏的 WindowStage），失败则显式拉起 EntryAbility */
  async restore(context: common.UIAbilityContext): Promise<void> {
    try {
      await context.showAbility();
      LogService.info(TAG, '已通过 showAbility 恢复主窗口');
      return;
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.debug(TAG, `showAbility 不可用，回退 startAbility：code=${error.code}`);
    }
    const want: Want = {
      bundleName: BUNDLE_NAME,
      abilityName: ABILITY_NAME
    };
    try {
      await context.startAbility(want);
      LogService.info(TAG, '已通过 startAbility 拉起主窗口');
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `恢复主窗口失败：code=${error.code} ${errorText(error)}`);
    }
  }

  /** 移除托盘图标并注销点击监听（真正退出应用时调用） */
  detach(context: common.Context): void {
    if (!this.attached) {
      return;
    }
    try {
      if (this.clickListener !== null) {
        statusBarManager.off('statusBarIconClick', this.clickListener);
        this.clickListener = null;
      }
      statusBarManager.removeFromStatusBar(context);
      LogService.info(TAG, '已移除状态栏托盘图标');
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      LogService.warn(TAG, `移除状态栏托盘失败：code=${error.code} ${errorText(error)}`);
    }
    this.attached = false;
  }

  isAttached(): boolean {
    return this.attached;
  }
}

export const statusBarTray: StatusBarTrayClass = new StatusBarTrayClass();
