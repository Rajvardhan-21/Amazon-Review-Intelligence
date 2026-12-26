const API_BASE = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '');

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`;
  const isFormData = options.body instanceof FormData;
  const headers = {
    ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
    ...(options.headers || {}),
  };

  let res;
  try {
    res = await fetch(url, { ...options, headers });
  } catch (err) {
    throw new Error(`Unable to reach API at ${API_BASE}. Make sure the FastAPI backend is running.`);
  }

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      detail = data.detail || data.message || detail;
    } catch {
      const txt = await res.text();
      if (txt) detail = txt;
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }

  const contentType = res.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    return res.json();
  }
  return res;
}

export const api = {
  baseUrl: API_BASE,
  health: () => request('/api/health'),

  // Dataset & Big Data
  datasetInfo: () => request('/api/dataset/info'),
  downloadDataset: (payload) =>
    request('/api/dataset/download', { method: 'POST', body: JSON.stringify(payload) }),
  uploadDataset: (file, actorRole = 'Admin', maxRows = 150000) => {
    const fd = new FormData();
    fd.append('file', file);
    return request(
      `/api/dataset/upload?actor_role=${encodeURIComponent(actorRole)}&max_rows=${maxRows}`,
      { method: 'POST', body: fd }
    );
  },
  updateSchemaMap: (schemaMap, actorRole = 'Admin') =>
    request(`/api/dataset/schema-map?actor_role=${encodeURIComponent(actorRole)}`, {
      method: 'PUT',
      body: JSON.stringify({ schema_map: schemaMap }),
    }),
  cleanDataset: (payload = {}) =>
    request('/api/dataset/clean', { method: 'POST', body: JSON.stringify(payload) }),
  exportDatasetUrl: (format = 'csv', actorRole = 'Analyst') =>
    `${API_BASE}/api/dataset/export?format=${encodeURIComponent(format)}&actor_role=${encodeURIComponent(actorRole)}`,
  rawPreview: (params = {}) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') q.set(k, String(v));
    });
    return request(`/api/dataset/raw-preview?${q.toString()}`);
  },
  exportRawDatasetUrl: (format = 'parquet', actorRole = 'Analyst') =>
    `${API_BASE}/api/dataset/export-raw?format=${encodeURIComponent(format)}&actor_role=${encodeURIComponent(actorRole)}`,
  bigDataMetrics: () => request('/api/bigdata/metrics'),
  uploadSparkScreenshot: (file) => {
    const fd = new FormData();
    fd.append('file', file);
    return request('/api/bigdata/spark-screenshot', { method: 'POST', body: fd });
  },
  sparkScreenshotUrl: () => `${API_BASE}/api/bigdata/spark-screenshot`,

  // Reviews Explorer
  getReviews: (params = {}) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '' && v !== 'all') {
        q.set(k, String(v));
      }
    });
    return request(`/api/reviews?${q.toString()}`);
  },

  // Overview
  overview: () => request('/api/overview'),

  // Hypothesis Testing
  correlation: (maxScatter = 500) => request(`/api/stats/correlation?max_scatter=${maxScatter}`),
  anova: (maxCategories = 12) => request(`/api/stats/anova?max_categories=${maxCategories}`),
  sampling: (sampleSizes = [500, 1000, 5000], seed = 42) =>
    request('/api/stats/sampling', {
      method: 'POST',
      body: JSON.stringify({ sample_sizes: sampleSizes, seed }),
    }),

  // Sentiment, ABSA & ML
  analyzeSentiment: (text) =>
    request('/api/sentiment/analyze', { method: 'POST', body: JSON.stringify({ text }) }),
  absa: (maxRows = 25000) => request(`/api/sentiment/absa?max_rows=${maxRows}`),
  mlTrain: (payload) =>
    request('/api/ml/train', { method: 'POST', body: JSON.stringify(payload) }),
  mlStatus: () => request('/api/ml/status'),
  mlSavedModels: () => request('/api/ml/saved-models'),
  mlComparePredict: (text) =>
    request('/api/ml/compare-predict', { method: 'POST', body: JSON.stringify({ text }) }),
  mlResults: () => request('/api/ml/results'),
  mlErrors: (category = 'all') =>
    request(`/api/ml/errors?category=${encodeURIComponent(category)}`),

  // ISM Governance
  ismOverview: () => request('/api/ism/overview'),
  moderateReview: (payload) =>
    request('/api/ism/moderate', { method: 'POST', body: JSON.stringify(payload) }),
  auditLog: (params = {}) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v && v !== 'all') q.set(k, String(v));
    });
    return request(`/api/ism/audit-log?${q.toString()}`);
  },

  // Reports
  pdfReportUrl: (actorRole = 'Analyst') =>
    `${API_BASE}/api/reports/pdf?actor_role=${encodeURIComponent(actorRole)}`,

  // ReviewGPT (Technical KB, Chat & Viva Mode)
  reviewGptKb: () => request('/api/reviewgpt/knowledge-base'),
  reviewGptChat: (payload) =>
    request('/api/reviewgpt/chat', { method: 'POST', body: JSON.stringify(payload) }),
  reviewGptViva: (level = 'all') =>
    request(`/api/reviewgpt/viva?level=${encodeURIComponent(level)}`),

  // Source Code Browser & ZIP Download
  codeFiles: () => request('/api/code/files'),
  codeFile: (path) => request(`/api/code/file?path=${encodeURIComponent(path)}`),
  codeDownloadUrl: (actorRole = 'Analyst') =>
    `${API_BASE}/api/code/download?actor_role=${encodeURIComponent(actorRole)}`,
};
