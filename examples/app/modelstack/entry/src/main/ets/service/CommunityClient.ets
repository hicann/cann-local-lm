/*
 * infiniLLM推理器 — 模型社区客户端（matrix.openharmony.cn）
 *
 * 接口：
 *   POST /api/model_base/model/list                       模型列表（分页）
 *   GET  /api/model_base/model/files/list/{enName}        版本文件（含 downloadUrl / sha / size）
 *
 * 与其他客户端不同：这里返回结构化结果（ok/message），不把网络失败伪装成空列表；
 * 列表会按 count 自动分页拉全，供白名单筛选使用。
 */

import { http } from '@kit.NetworkKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { MarketModelItem, ModelFileItem } from '../model/Types';
import { COMMUNITY_BASE, COMMUNITY_LANGUAGE } from '../model/Constants';
import { LogService } from './LogService';

const TAG: string = 'Community';
const PAGE_SIZE: number = 100;
const MAX_PAGES: number = 20;

interface RawCategory {
  cnName?: string;
  enName?: string;
}

interface RawOrganization {
  name?: string;
}

interface RawModel {
  id?: string;
  name?: string;
  enName?: string;
  description?: string;
  license?: string;
  download?: number;
  favor?: number;
  view?: number;
  updateTime?: string;
  repository?: string;
  organization?: RawOrganization | null;
  categoryList?: RawCategory[] | null;
}

interface RawModelListData {
  count?: number;
  list?: RawModel[];
}

interface RawEnvelope<T> {
  code?: string | number;
  message?: string;
  data?: T;
}

interface RawFile {
  name?: string;
  size?: string | number;
  sha?: string;
  downloadUrl?: string;
  htmlUrl?: string;
}

interface RawFileData {
  total?: number;
  list?: RawFile[];
}

interface TextResult {
  ok: boolean;
  text: string;
  message: string;
}

export interface CommunityListResult {
  ok: boolean;
  total: number;
  items: MarketModelItem[];
  message: string;
}

export interface CommunityFilesResult {
  ok: boolean;
  files: ModelFileItem[];
  message: string;
}

function str(value: string | undefined | null): string {
  return value === undefined || value === null ? '' : value;
}

function num(value: number | undefined | null): number {
  return value === undefined || value === null ? 0 : value;
}

function mapModel(raw: RawModel): MarketModelItem {
  const categories: string[] = [];
  if (raw.categoryList !== undefined && raw.categoryList !== null) {
    for (const category of raw.categoryList) {
      if (category === undefined || category === null) {
        continue;
      }
      const label: string = category.cnName !== undefined && category.cnName !== null
        ? category.cnName : (category.enName !== undefined && category.enName !== null ? category.enName : '');
      if (label.length > 0) {
        categories.push(label);
      }
    }
  }
  let organization: string = '';
  if (raw.organization !== undefined && raw.organization !== null) {
    organization = str(raw.organization.name);
  }
  return {
    id: str(raw.id),
    name: str(raw.name),
    enName: str(raw.enName),
    description: str(raw.description),
    license: str(raw.license),
    downloads: num(raw.download),
    favors: num(raw.favor),
    views: num(raw.view),
    updateTime: str(raw.updateTime),
    organization: organization,
    categories: categories,
    repository: str(raw.repository),
    files: [],
    filesLoading: false,
    filesLoaded: false
  };
}

export class CommunityClient {
  private async requestText(url: string, method: http.RequestMethod, body: string): Promise<TextResult> {
    const request = http.createHttp();
    try {
      const header: Record<string, string> = {
        'Content-Type': 'application/json',
        'x-language': COMMUNITY_LANGUAGE
      };
      const options: http.HttpRequestOptions = {
        method: method,
        header: header,
        connectTimeout: 15000,
        readTimeout: 30000,
        expectDataType: http.HttpDataType.STRING
      };
      if (body.length > 0) {
        options.extraData = body;
      }
      const response = await request.request(url, options);
      if (response.responseCode !== 200) {
        const message: string = `HTTP ${response.responseCode}`;
        LogService.warn(TAG, `${message} for ${url}`);
        return { ok: false, text: '', message: message };
      }
      return { ok: true, text: response.result as string, message: '' };
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      const message: string = error.message !== undefined && error.message.length > 0
        ? error.message : '网络请求失败';
      LogService.error(TAG, `请求失败 ${url}：${message}`);
      return { ok: false, text: '', message: message };
    } finally {
      request.destroy();
    }
  }

  /**
   * 拉取全部模型（按 count 分页；最多 20 页保护）。
   * 任一页失败即返回 ok=false（避免把半截目录当成完整列表）。
   */
  async listAllModels(): Promise<CommunityListResult> {
    const items: MarketModelItem[] = [];
    let total: number = 0;
    for (let page = 1; page <= MAX_PAGES; page++) {
      const url: string = `${COMMUNITY_BASE}/api/model_base/model/list`;
      const body: string = JSON.stringify({ pageNum: page, pageSize: PAGE_SIZE });
      const result: TextResult = await this.requestText(url, http.RequestMethod.POST, body);
      if (!result.ok) {
        return { ok: false, total: 0, items: [], message: result.message };
      }
      let envelope: RawEnvelope<RawModelListData> | null = null;
      try {
        envelope = JSON.parse(result.text) as RawEnvelope<RawModelListData>;
      } catch (err) {
        LogService.error(TAG, '模型列表 JSON 解析失败');
        return { ok: false, total: 0, items: [], message: '模型社区返回的数据无法解析' };
      }
      const data = envelope.data;
      if (data === undefined || data === null) {
        return { ok: false, total: 0, items: [], message: '模型社区返回为空' };
      }
      if (data.count !== undefined && data.count !== null && data.count > 0) {
        total = data.count;
      }
      const rawList: RawModel[] = data.list !== undefined && data.list !== null ? data.list : [];
      for (const raw of rawList) {
        if (raw !== undefined && raw !== null) {
          const mapped = mapModel(raw);
          if (mapped.id.length > 0) {
            items.push(mapped);
          }
        }
      }
      if (rawList.length === 0) {
        break;
      }
      if (total > 0 && items.length >= total) {
        break;
      }
      if (total === 0 && rawList.length < PAGE_SIZE) {
        break;
      }
    }
    return { ok: true, total: total > 0 ? total : items.length, items: items, message: '' };
  }

  /** 拉取模型版本文件（仅返回结构化结果；安装包过滤/排序见 ModelPolicy） */
  async listFiles(enName: string): Promise<CommunityFilesResult> {
    if (enName.length === 0) {
      return { ok: false, files: [], message: '模型标识为空' };
    }
    const url: string = `${COMMUNITY_BASE}/api/model_base/model/files/list/${encodeURIComponent(enName)}?pageNum=1&pageSize=50`;
    const result: TextResult = await this.requestText(url, http.RequestMethod.GET, '');
    if (!result.ok) {
      return { ok: false, files: [], message: result.message };
    }
    const files: ModelFileItem[] = [];
    let envelope: RawEnvelope<RawFileData> | null = null;
    try {
      envelope = JSON.parse(result.text) as RawEnvelope<RawFileData>;
    } catch (err) {
      LogService.error(TAG, '模型文件列表解析失败');
      return { ok: false, files: [], message: '版本列表数据无法解析' };
    }
    const data = envelope.data;
    if (data === undefined || data === null) {
      return { ok: false, files: [], message: '版本列表返回为空' };
    }
    const rawList: RawFile[] = data.list !== undefined && data.list !== null ? data.list : [];
    for (const raw of rawList) {
      if (raw === undefined || raw === null) {
        continue;
      }
      const rawSize: string | number = raw.size !== undefined && raw.size !== null ? raw.size : 0;
      const size: number = typeof rawSize === 'number' ? rawSize : parseInt(rawSize, 10);
      files.push({
        name: raw.name !== undefined ? raw.name : '',
        size: isNaN(size) ? 0 : size,
        sha: raw.sha !== undefined ? raw.sha : '',
        downloadUrl: raw.downloadUrl !== undefined ? raw.downloadUrl : '',
        htmlUrl: raw.htmlUrl !== undefined ? raw.htmlUrl : ''
      });
    }
    return { ok: true, files: files, message: '' };
  }
}

export const communityClient: CommunityClient = new CommunityClient();
