export type Health = {
  status: string
  run: string
  labels: string[]
  display_names: Record<string, string>
  backends: Record<string, string>
  default_backend: string
  examples: Record<string, string>
  max_chars: number
  max_batch: number
}

export type Prediction = {
  text: string
  label: string
  display: string
  confidence: number
  probs: Record<string, number>
}

export type PredictResponse = Prediction & { backend: string; model_time_ms: number }

export type BatchResponse = { results: Prediction[]; backend: string; model_time_ms: number }

export type LabelScore = { precision: number; recall: number; f1: number; support: number }

export type EpochLog = { epoch: number; train_loss: number; val_macro_f1: number; lr: number; seconds: number }

export type Metrics = {
  accuracy: number
  macro_f1: number
  per_label: Record<string, LabelScore>
  confusion_matrix: number[][]
  labels: string[]
  best_epoch?: number
  history?: EpochLog[]
  macro_f1_95ci?: [number, number]
}

export type BenchmarkRow = {
  model: string
  test_macro_f1: number
  f1_drop: number
  size_mb: number
  cpu_latency_ms: number
  speedup: number
}

export type ModelsInfo = {
  run: string
  train_args: Record<string, unknown> | null
  val: Metrics | null
  test: Metrics | null
  ensemble: {
    run: string
    runs?: string[]
    weight: number
    val_macro_f1: number
    test_macro_f1: Record<string, number>
  } | null
  benchmark: { run: string; tolerance: number; rows: BenchmarkRow[]; verdict: string } | null
  baselines: { linear: number | null; fasttext: number | null }
}

export class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...init?.headers },
    })
  } catch {
    throw new ApiError('连不上预测服务')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new ApiError(body?.error ?? `请求失败（HTTP ${response.status}）`)
  }
  return body as T
}

export const api = {
  health: () => request<Health>('/api/health'),
  models: () => request<ModelsInfo>('/api/models'),
  predict: (text: string, backend: string) =>
    request<PredictResponse>('/api/predict', { method: 'POST', body: JSON.stringify({ text, backend }) }),
  predictBatch: (texts: string[], backend: string) =>
    request<BatchResponse>('/api/predict_batch', { method: 'POST', body: JSON.stringify({ texts, backend }) }),
}
