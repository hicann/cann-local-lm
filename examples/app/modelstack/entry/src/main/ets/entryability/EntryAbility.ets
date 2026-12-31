/*
 * infiniLLM推理器 — 主 Ability
 *
 * 关键行为：
 *   - 首帧前只做轻量初始化（设置、模型库、API Key、HTTP 服务），模型自动加载推迟到首帧后；
 *   - 默认窗口 1280×800vp，最小窗口 960×640vp（按密度换算 px，避免排版被压缩坏）；
 *   - 关闭窗口默认最小化并保持后台服务（模型服务继续供 WorkBuddy 等调用）；
 *     用户选择「退出应用」时停止服务并放行终止。
 */
import { AbilityConstant, ConfigurationConstant, UIAbility, Want } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { display, window } from '@kit.ArkUI';
import { BusinessError } from '@kit.BasicServicesKit';
import { appService } from '../service/AppService';
import { statusBarTray } from '../service/StatusBarTray';
import { DEBUG } from 'BuildProfile';
import { DockTest } from '../service/DockTest';
import { LogService } from '../service/LogService';
import { CloseAction } from '../model/Types';
import { Layout } from '../view/ui/Theme';

const DOMAIN: number = 0x0C1A;
const TAG: string = 'EntryAbility';

export default class EntryAbility extends UIAbility {
  private windowStageRef: window.WindowStage | null = null;
  private terminating: boolean = false;
  /** aa start --ps dockTest <suite> 触发的无头测试模式：不初始化 UI/HTTP，直接走服务层 */
  private testMode: boolean = false;
  private testRunning: boolean = false;

  onCreate(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    if (DEBUG && DockTest.requested(want)) {
      this.testMode = true;
      this.startDockTest(want);
      return;
    }
    try {
      this.context.getApplicationContext().setColorMode(ConfigurationConstant.ColorMode.COLOR_MODE_NOT_SET);
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'setColorMode failed: %{public}s', JSON.stringify(err));
    }
    appService.init(this.context).then(() => {
      LogService.info(TAG, '应用初始化完成');
    }).catch((err: BusinessError) => {
      LogService.error(TAG, `应用初始化失败：${err.message}`);
    });
  }

  onNewWant(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    if (DEBUG && DockTest.requested(want)) {
      this.testMode = true;
      this.startDockTest(want);
      return;
    }
    LogService.debug(TAG, '应用收到新的启动参数（非无头测试，不切换页面）');
    // 托盘右键「打开主窗口」或再次点击桌面图标时，确保隐藏的主窗口被恢复
    statusBarTray.show(this.context);
  }

  /** 无头测试：在 Ability 上下文运行正式 ModelStore/EngineService 测试，结束后退出以恢复普通启动 */
  private startDockTest(want: Want): void {
    if (this.testRunning) {
      hilog.warn(DOMAIN, TAG, '无头测试已在进行，忽略重复的 aa start 请求');
      return;
    }
    this.testRunning = true;
    LogService.info(TAG, '进入无头测试模式：跳过 UI 与 AppService 初始化');
    DockTest.run(this.context, want).then(() => {
      LogService.info(TAG, '无头测试执行结束');
      this.finishDockTest();
    }).catch((err: BusinessError) => {
      LogService.error(TAG, `无头测试执行异常：${err.message}`);
      this.finishDockTest();
    });
  }

  private finishDockTest(): void {
    this.testRunning = false;
    setTimeout(() => {
      try {
        this.context.terminateSelf().catch((err: BusinessError) => {
          hilog.warn(DOMAIN, TAG, 'terminateSelf failed: %{public}s', JSON.stringify(err));
        });
      } catch (err) {
        hilog.warn(DOMAIN, TAG, 'terminateSelf failed: %{public}s', JSON.stringify(err));
      }
    }, 200);
  }

  onWindowStageCreate(windowStage: window.WindowStage): void {
    if (this.testMode) {
      LogService.info(TAG, '无头测试模式：不加载 pages/Index');
      return;
    }
    this.windowStageRef = windowStage;
    // 移除系统启动页：启动页按系统默认尺寸显示会与后续主窗口尺寸不一致，产生启动跳变
    try {
      windowStage.removeStartingWindow();
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'removeStartingWindow failed: %{public}s', JSON.stringify(err));
    }
    // 在首帧内容加载前设置窗口最小限制（初始尺寸已由 module.json5 metadata 配置）
    this.applyWindowGeometry(windowStage);
    appService.init(this.context).then(() => {
      windowStage.loadContent('pages/Index', (err: BusinessError) => {
        if (err !== undefined && err.code !== 0) {
          LogService.error(TAG, `加载首页失败：${err.message}`);
          return;
        }
        LogService.info(TAG, '首页加载完成');
        this.attachTray();
      });
    }).catch((err: BusinessError) => {
      LogService.error(TAG, `初始化失败：${err.message}`);
      windowStage.loadContent('pages/Index');
      this.attachTray();
    });
  }

  /**
   * 最小窗口限制：window 接口按 px 生效，需先按屏幕密度把 vp 换算成 px。
   * 初始尺寸由 module.json5 的 ohos.ability.window.width/height metadata 在窗口创建时生效，
   * 不再在 onWindowStageCreate 中调用 resize（华为官方说明 resize 异步回调会造成启动窗口闪跳）。
   */
  private applyWindowGeometry(windowStage: window.WindowStage): void {
    try {
      const density: number = display.getDefaultDisplaySync().densityPixels;
      const safeDensity: number = density > 0 ? density : 1;
      const mainWindow: window.Window = windowStage.getMainWindowSync();
      mainWindow.setWindowLimits({
        minWidth: Math.round(Layout.minW * safeDensity),
        minHeight: Math.round(Layout.minH * safeDensity)
      }).catch((err: BusinessError) => {
        hilog.warn(DOMAIN, TAG, 'setWindowLimits failed: %{public}s', JSON.stringify(err));
      });
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'setWindowLimits failed: %{public}s', JSON.stringify(err));
    }
  }

  onWindowStageDestroy(): void {
    this.windowStageRef = null;
  }

  onForeground(): void {
    LogService.debug(TAG, '应用回到前台');
  }

  onBackground(): void {
    LogService.debug(TAG, '应用进入后台');
    if (this.testMode) {
      return;
    }
    if (appService.getSettings().closeAction === CloseAction.MINIMIZE) {
      appService.enterBackground();
    }
  }

  /** 应用启动后接入右下角状态栏托盘，左键点击恢复主窗口 */
  private attachTray(): void {
    statusBarTray.attach(this.context, () => {
      statusBarTray.restore(this.context);
    });
  }

  /**
   * 2in1 关闭窗口拦截：
   *   true  = 取消终止（隐藏窗口到右下角托盘，服务在后台保持）
   *   false = 允许终止（退出应用）
   */
  onPrepareToTerminateAsync(): Promise<boolean> {
    LogService.info(TAG, '收到关闭窗口预终止回调');
    if (this.testMode) {
      return Promise.resolve(false);
    }
    if (this.terminating) {
      return Promise.resolve(true);
    }
    const settings = appService.getSettings();
    if (settings.closeAction !== CloseAction.MINIMIZE) {
      return this.shutdown();
    }
    this.terminating = true;
    return appService.enterBackground().then(async (ok: boolean) => {
      // 隐藏主窗口但保留进程与服务；托盘图标提供右下角找回入口。
      // hideAbility 要求应用已接入状态栏；若启动时 attach 尚未完成（如立刻关窗），此处补接一次。
      if (!statusBarTray.isAttached()) {
        await statusBarTray.attach(this.context, () => {
          statusBarTray.restore(this.context);
        });
      }
      // 若该能力不可用则回退到 minimize（仍可从托盘与 Dock 找回）。
      let hidden: boolean = false;
      try {
        await this.context.hideAbility();
        hidden = true;
      } catch (err) {
        const error: BusinessError = err as BusinessError;
        LogService.warn(TAG, `hideAbility 失败：code=${error.code}，回退 minimize`);
        const stage = this.windowStageRef;
        if (stage !== null) {
          try {
            stage.getMainWindowSync().minimize();
          } catch (e) {
            hilog.warn(DOMAIN, TAG, 'minimize failed: %{public}s', JSON.stringify(e));
          }
        }
      }
      LogService.info(TAG,
        `${hidden ? '窗口已隐藏到托盘' : '窗口已最小化'}，${ok ? '服务后台常驻' : '后台常驻未生效，服务仍在运行'}`);
      setTimeout(() => {
        this.terminating = false;
      }, 1000);
      return true;
    });
  }

  private async shutdown(): Promise<boolean> {
    try {
      statusBarTray.detach(this.context);
      await appService.stopService();
      await appService.leaveBackground();
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'shutdown error: %{public}s', JSON.stringify(err));
    }
    return false;
  }

  onDestroy(): void {
    LogService.info(TAG, '应用退出');
  }
}
