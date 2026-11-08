import type { ModelMetadata, ModelStatus, Reports, ScoringResult } from './types'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init)
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const payload = await response.json()
      message = payload.detail || message
    } catch {
      // Keep the useful status message when an error response is not JSON.
    }
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

export const api = {
  health: () => request<ModelStatus>('/api/health'),
  models: () => request<{ models: Record<string, ModelMetadata> }>('/api/models'),
  reports: () => request<Reports>('/api/reports'),
  score: (model: string, file: File) => {
    const form = new FormData()
    form.append('model', model)
    form.append('file', file)
    return request<ScoringResult>('/api/score', { method: 'POST', body: form })
  },
}

export { API_BASE }
