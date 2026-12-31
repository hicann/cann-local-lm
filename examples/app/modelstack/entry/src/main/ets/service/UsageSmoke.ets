// Debug-only loopback probe. No persistent settings or user API key are needed.
import { http } from '@kit.NetworkKit';
import { InferenceUsage } from '../model/Types';
import { LISTEN_HOST } from '../model/Constants';
import { generateApiKey } from './ApiKeyService';
import { HttpServer } from './HttpServer';

interface ProbeChoice {
  finish_reason?: string | null;
}

interface ProbeResponse {
  id: string;
  choices: ProbeChoice[];
  usage?: InferenceUsage | null;
}

function parseSummary(body: string, stream: boolean): ProbeResponse {
  if (!stream) {
    const response = JSON.parse(body) as ProbeResponse;
    if (response.choices.length !== 1 || !response.choices[0].finish_reason) {
      throw new Error('Missing completed response');
    }
    return response;
  }
  const lines = body.trim().split('\n').filter((line: string) => line.startsWith('data: '));
  if (lines.length < 3 || lines.pop() !== 'data: [DONE]') {
    throw new Error('Incomplete SSE response');
  }
  const summary = JSON.parse(lines[lines.length - 1].substring(6)) as ProbeResponse;
  if (summary.choices.length !== 0) {
    throw new Error('Missing usage-only chunk');
  }
  for (let i = 0; i < lines.length - 1; i++) {
    const chunk = JSON.parse(lines[i].substring(6)) as ProbeResponse;
    if (chunk.id !== summary.id || chunk.usage !== null || chunk.choices.length !== 1 ||
      (i === lines.length - 2 && !chunk.choices[0].finish_reason)) {
      throw new Error('Invalid SSE chunk order or usage');
    }
  }
  return summary;
}

export async function checkHttpUsage(modelId: string, stream: boolean): Promise<InferenceUsage> {
  const server = new HttpServer();
  const port = stream ? 21438 : 21437;
  const key = generateApiKey();
  if (!await server.start(LISTEN_HOST, port, key)) {
    throw new Error('Loopback test port unavailable');
  }
  const client = http.createHttp();
  try {
    const headers: Record<string, string> = {};
    headers['Content-Type'] = 'application/json';
    headers['Authorization'] = 'Bearer ' + key;
    const data: Record<string, Object> = {};
    data['model'] = modelId;
    const message: Record<string, string> = {
      'role': 'user',
      'content': 'What is two plus three? Answer with a number.'
    };
    data['messages'] = [message];
    data['max_tokens'] = 32;
    data['stream'] = stream;
    if (stream) {
      const options: Record<string, boolean> = { 'include_usage': true };
      data['stream_options'] = options;
    }
    const response = await client.request(`http://${LISTEN_HOST}:${port}/v1/chat/completions`, {
      method: http.RequestMethod.POST,
      header: headers,
      extraData: JSON.stringify(data),
      expectDataType: http.HttpDataType.STRING,
      usingCache: false,
      readTimeout: 60000
    });
    if (response.responseCode !== 200) {
      throw new Error('Loopback HTTP status ' + response.responseCode);
    }
    const usage = parseSummary(response.result as string, stream).usage;
    if (!usage || !usage.prompt_tokens || !(usage.completion_tokens > 0) ||
      usage.total_tokens !== usage.prompt_tokens + usage.completion_tokens) {
      throw new Error('Invalid token accounting: ' + JSON.stringify(usage));
    }
    return usage;
  } finally {
    client.destroy();
    await server.stop();
  }
}
