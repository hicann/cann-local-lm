import core from 'libcannlmcore.so';
import fs from '@ohos.file.fs';
import { ModelEntry } from '../model/Types';

/**
 * 当前机器的系统模型设备代号（K0100/K0200）。
 * 与模型清单中的 chip_type、社区包文件名中的 K 代号同源；读取失败或格式异常时返回空串。
 */
export function currentDeviceCode(): string {
  try {
    const code: string = core.getModelDeviceCode().trim().toUpperCase();
    return /^K\d{3,4}$/.test(code) ? code : '';
  } catch (err) {
    console.warn('DockPlatform failed to read model device code');
    return '';
  }
}

export function matchesPlatform(entry: ModelEntry): boolean {
  const root: string = entry.packageRoot !== undefined && entry.packageRoot.length > 0
    ? entry.packageRoot : entry.dir;
  const paths: string[] = [entry.prefillOmc];
  if (entry.decodeOmc) {
    paths.push(entry.decodeOmc);
  }
  const visionCandidates: string[] = [];
  if (entry.visionOmc !== undefined && entry.visionOmc.length > 0) {
    visionCandidates.push(entry.visionOmc);
  } else {
    visionCandidates.push(root + '/vision/vision.omc');
    visionCandidates.push(root + '/vision.omc');
  }
  for (const vision of visionCandidates) {
    try {
      if (fs.accessSync(vision)) {
        paths.push(vision);
        break;
      }
    } catch (err) {
      // ignore accessSync errors for optional vision.omc
    }
  }
  for (const path of paths) {
    if (!core.checkSoc(path)) {
      console.warn('DockPlatform rejected ' + path);
      return false;
    }
  }
  console.info('DockPlatform accepted ' + entry.prefillOmc);
  return true;
}
