/*
 * 本地模型管家 — 存储空间工具
 *
 * 下载前预检与诊断共用，避免两处各写一份 statvfs 逻辑。
 */

import { statfs } from '@kit.CoreFileKit';

/** 下载 + 解压峰值系数（压缩包 + 解压结果） */
export const STORAGE_PEAK_FACTOR: number = 2.3;
/** 低于该可用空间时给出告警（4GB） */
export const STORAGE_WARN_BYTES: number = 4 * 1024 * 1024 * 1024;

/** 目录可用空间（字节）；读取失败返回 -1 */
export function freeBytes(path: string): number {
  try {
    return statfs.getFreeSizeSync(path);
  } catch (err) {
    return -1;
  }
}

/** 目录总容量（字节）；读取失败返回 -1 */
export function totalBytes(path: string): number {
  try {
    return statfs.getTotalSizeSync(path);
  } catch (err) {
    return -1;
  }
}

/** 安装一个包所需的可用空间估算 */
export function requiredBytes(packageSize: number): number {
  return Math.floor(packageSize * STORAGE_PEAK_FACTOR);
}

/** 字节数转可读字符串 */
