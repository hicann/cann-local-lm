/*
 * 本地模型管家 — 数字与时间格式化（唯一实现）
 *
 * 之前字节/时间格式在 4 个视图里各写一份，容易出现「1.2 GB / 1.20GB / 1.2GB」这类不一致。
 * 所有展示数字必须走这里，保证同一类数据在全应用里长得一样。
 */

/** 字节 → 可读（1 位小数，1024 进制） */
export function formatBytes(bytes: number): string {
  if (bytes <= 0) {
    return '0 B';
  }
  const units: string[] = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value: number = bytes;
  let index: number = 0;
  while (value >= 1024 && index < units.length - 1) {
    value = value / 1024;
    index++;
  }
  return `${value.toFixed(1)} ${units[index]}`;
}

/** 计数 → 可读（≥10000 用「万」，≥1000 保留千分位） */
export function formatCount(value: number): string {
  if (value < 1000) {
    return `${value}`;
  }
  if (value < 10000) {
    const thousands: number = Math.floor(value / 100) / 10;
    return `${thousands}k`;
  }
  const wan: number = Math.floor(value / 1000) / 10;
  return `${wan} 万`;
}

/** 百分比（整数，向下取整，避免出现 100% 但未完成） */
export function formatPercent(done: number, total: number): string {
  if (total <= 0) {
    return '0%';
  }
  const pct: number = Math.floor(done * 100 / total);
  // 下载进度来自网络字节计数，理论上不应超过 100%；异常时夹紧，避免出现 244% 这类误导数字
  return `${Math.max(0, Math.min(100, pct))}%`;
}

/** 传输速度 → 可读（如 12.3 MB/s） */
export function formatSpeed(bytesPerSec: number): string {
  if (bytesPerSec <= 0) {
    return '';
  }
  return `${formatBytes(bytesPerSec)}/s`;
}

/** 预计剩余时间（秒）→ 中文可读文案（如 2 分 15 秒） */
export function formatEta(seconds: number): string {
  if (seconds <= 0) {
    return '即将完成';
  }
  const totalSeconds: number = Math.ceil(seconds);
  if (totalSeconds < 60) {
    return `${totalSeconds} 秒`;
  }
  const minutes: number = Math.floor(totalSeconds / 60);
  if (minutes < 60) {
    return `${minutes} 分 ${totalSeconds % 60} 秒`;
  }
  return `${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分`;
}

/**
 * 下载进度明细（百分比 + 已下载/总量；运行中可附速度与 ETA）。
 * 空串表示没有可展示的数据（例如 total 未知且还未下载到字节）。
 */
export function formatProgressDetail(downloaded: number, total: number, bytesPerSec: number, showSpeed: boolean): string {
  const parts: string[] = [];
  if (total > 0) {
    parts.push(`${formatPercent(downloaded, total)} · ${formatBytes(downloaded)} / ${formatBytes(total)}`);
  } else if (downloaded > 0) {
    parts.push(`已下载 ${formatBytes(downloaded)}`);
  }
  if (showSpeed && bytesPerSec > 0) {
    const speed: string = formatSpeed(bytesPerSec);
    if (speed.length > 0) {
      parts.push(speed);
    }
    if (total > downloaded) {
      parts.push(`剩余约 ${formatEta((total - downloaded) / bytesPerSec)}`);
    }
  }
  return parts.join(' · ');
}

/** 时刻 → HH:mm:ss */
export function formatClock(time: number): string {
  const date = new Date(time);
  return `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;
}

/** 日期时间 → YYYY-MM-DD HH:mm */
export function formatDateTime(time: number): string {
  const date = new Date(time);
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())} `
    + `${pad2(date.getHours())}:${pad2(date.getMinutes())}`;
}

/** 耗时 → 12 ms / 1.2 s / 3m 20s / 1h 05m */
export function formatDuration(ms: number): string {
  if (ms < 1000) {
    return `${Math.round(ms)} ms`;
  }
  const seconds: number = Math.floor(ms / 1000);
  if (seconds < 60) {
    return `${(ms / 1000).toFixed(1)} s`;
  }
  const minutes: number = Math.floor(seconds / 60);
  if (minutes < 60) {
    return `${minutes}m ${pad2(seconds % 60)}s`;
  }
  const hours: number = Math.floor(minutes / 60);
  return `${hours}h ${pad2(minutes % 60)}m`;
}

function pad2(value: number): string {
  return value < 10 ? `0${value}` : `${value}`;
}

/** 字节 → 精确到 2 位小数（用于版本选择器/文件大小确认） */
export function formatBytesPrecise(bytes: number): string {
  if (bytes <= 0) {
    return '0 B';
  }
  const units: string[] = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value: number = bytes;
  let index: number = 0;
  while (value >= 1024 && index < units.length - 1) {
    value = value / 1024;
    index++;
  }
  return index === 0 ? `${Math.round(value)} B` : `${value.toFixed(2)} ${units[index]}`;
}

/** TPS（生成速度）→ 一位小数；无有效值返回「—」 */
export function formatTps(tps: number): string {
  if (tps === undefined || tps === null || !isFinite(tps) || tps <= 0) {
    return '—';
  }
  return tps.toFixed(1);
}

/** 短日期（MM-DD HH:mm） */
export function formatShortDateTime(time: number): string {
  const date = new Date(time);
  return `${pad2(date.getMonth() + 1)}-${pad2(date.getDate())} ${pad2(date.getHours())}:${pad2(date.getMinutes())}`;
}

/** 日期字符串（如 2025-09-23 16:14:39）→ YYYY-MM-DD；解析失败返回原字符串 */
export function formatDateOnly(text: string): string {
  if (text.length >= 10 && text.charAt(4) === '-' && text.charAt(7) === '-') {
    return text.substring(0, 10);
  }
  return text;
}
