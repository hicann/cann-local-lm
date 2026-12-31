/*
 * infiniLLM推理器 — API Key 生成
 *
 * 使用系统加密随机数生成 192bit 密钥，形如 sk-ms-<48 hex>。
 */

import { cryptoFramework } from '@kit.CryptoArchitectureKit';
import { LogService } from './LogService';

const TAG: string = 'ApiKey';
const PREFIX: string = 'sk-ms-';

export function generateApiKey(): string {
  try {
    const random = cryptoFramework.createRandom();
    const blob = random.generateRandomSync(24);
    let hex = '';
    const bytes = blob.data;
    for (let i = 0; i < bytes.length; i++) {
      const value = bytes[i];
      hex += (value < 16 ? '0' : '') + value.toString(16);
    }
    return PREFIX + hex;
  } catch (err) {
    LogService.error(TAG, `安全随机数生成失败，尝试 SHA-256 混合回落：${JSON.stringify(err)}`);
    return PREFIX + fallbackHashHex();
  }
}

/**
 * 极低概率回落：随机源不可用时，用当前时间 + 多次 Math.random 的 SHA-256 输出取 48 hex。
 * 优先仍然走系统密码学随机数；这里仅避免应用因随机源异常而无法生成 Key。
 */
function fallbackHashHex(): string {
  let seed: string = `${Date.now()}-${Math.random()}-${Math.random()}-${Date.now()}-${Math.random()}`;
  try {
    const md = cryptoFramework.createMd('SHA256');
    const bytes = new Uint8Array(seed.length);
    for (let i = 0; i < seed.length; i++) {
      bytes[i] = seed.charCodeAt(i) & 0xFF;
    }
    md.updateSync({ data: bytes });
    const digest = md.digestSync();
    let hex: string = '';
    for (let i = 0; i < digest.data.length; i++) {
      const value: number = digest.data[i];
      hex += (value < 16 ? '0' : '') + value.toString(16);
    }
    return hex.substring(0, 48);
  } catch (err) {
    let hex: string = '';
    for (let i = 0; i < 12; i++) {
      hex += Math.floor(Math.random() * 0xFFFFFFFF).toString(16).padStart(8, '0');
    }
    return hex.substring(0, 48);
  }
}

/** 展示用掩码：保留前缀与后 4 位（sk-ms-abcd…wxyz） */
export function maskApiKey(key: string): string {
  if (key.length <= 16) {
    return key;
  }
  return `${key.substring(0, 14)}…${key.substring(key.length - 4)}`;
}
