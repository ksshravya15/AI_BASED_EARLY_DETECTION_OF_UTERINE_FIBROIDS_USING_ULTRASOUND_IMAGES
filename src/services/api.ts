import type {
  AnalysisRecord,
  AnalyzeResponse,
  DashboardStats,
  HealthStatus,
  HistoryListResponse,
  PerformanceData,
  RobustnessResponse,
} from '../types/fibrolens';

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
const API_BASE =
  RAW_API_BASE.startsWith('http://') ||
  RAW_API_BASE.startsWith('https://') ||
  RAW_API_BASE.startsWith('/')
    ? RAW_API_BASE
    : '';

export class ApiError extends Error {
  status: number;
  code?: string;
  payload?: Record<string, unknown>;

  constructor(
    message: string,
    status: number,
    code?: string,
    payload?: Record<string, unknown>,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.payload = payload;
  }
}

async function requestJson<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (options.body && !(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  const text = await response.text();
  let parsed: Record<string, unknown> = {};
  let jsonValid = false;
  if (text) {
    try {
      parsed = JSON.parse(text) as Record<string, unknown>;
      jsonValid = true;
    } catch {
      parsed = { detail: text };
    }
  }

  if (!response.ok || !jsonValid) {
    const detail =
      typeof parsed.detail === 'string' && jsonValid
        ? parsed.detail
        : typeof parsed.message === 'string' && jsonValid
          ? parsed.message
          : `Request failed (${response.status})`;
    const code = typeof parsed.code === 'string' ? parsed.code : undefined;
    throw new ApiError(detail, response.status, code, parsed);
  }

  return parsed as unknown as T;
}

export const fibrolensApi = {
  getHealth(): Promise<HealthStatus> {
    return requestJson<HealthStatus>('/api/health');
  },

  getDashboardStats(): Promise<DashboardStats> {
    return requestJson<DashboardStats>('/api/dashboard/stats');
  },

  analyzeImage(file: File, mmPerPixel?: number | null): Promise<AnalyzeResponse> {
    const formData = new FormData();
    formData.append('file', file);
    if (typeof mmPerPixel === 'number' && Number.isFinite(mmPerPixel) && mmPerPixel > 0) {
      formData.append('mm_per_pixel', String(mmPerPixel));
    }
    return requestJson<AnalyzeResponse>('/api/analyze', {
      method: 'POST',
      body: formData,
    });
  },

  getHistory(): Promise<HistoryListResponse> {
    return requestJson<HistoryListResponse>('/api/history');
  },

  getHistoryItem(id: number): Promise<AnalysisRecord> {
    return requestJson<AnalysisRecord>(`/api/history/${id}`);
  },

  deleteHistoryItem(id: number): Promise<{ message: string }> {
    return requestJson<{ message: string }>(`/api/history/${id}`, {
      method: 'DELETE',
    });
  },

  getModelPerformance(): Promise<PerformanceData> {
    return requestJson<PerformanceData>('/api/model/performance');
  },

  runRobustnessTest(file: File): Promise<RobustnessResponse> {
    const formData = new FormData();
    formData.append('file', file);
    return requestJson<RobustnessResponse>('/api/analyze/robustness', {
      method: 'POST',
      body: formData,
    });
  },
};

export function resolveApiUrl(relativePath: string | null): string | null {
  if (!relativePath) return null;
  if (relativePath.startsWith('http://') || relativePath.startsWith('https://')) {
    return relativePath;
  }
  return `${API_BASE}${relativePath}`;
}
