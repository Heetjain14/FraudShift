import type { ModelMetadata, ModelStatus, Reports, ScoringResult } from './types'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const SESSION_TOKEN_KEY = 'fraudshift.session_token'
let sessionToken = typeof window !== 'undefined' ? window.sessionStorage.getItem(SESSION_TOKEN_KEY) || '' : ''
export function getSessionToken() { return sessionToken }
export function setSessionToken(token: string) {
  sessionToken = token.trim()
  if (typeof window !== 'undefined') {
    if (sessionToken) window.sessionStorage.setItem(SESSION_TOKEN_KEY, sessionToken)
    else window.sessionStorage.removeItem(SESSION_TOKEN_KEY)
  }
}
export function clearSessionToken() { setSessionToken('') }

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message); this.name = 'ApiError' }
}
export async function downloadDataset(path: string) {
  const response = await fetch(`${API_BASE}${path}`, { headers: sessionToken ? { Authorization: `Bearer ${sessionToken}` } : {} })
  if (!response.ok) throw new ApiError(`Export failed (${response.status})`, response.status)
  return response.blob()
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (sessionToken) headers.set('Authorization', `Bearer ${sessionToken}`)
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers })
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const payload = await response.json()
      message = typeof payload.detail === 'string' ? payload.detail : Array.isArray(payload.detail)
        ? payload.detail.map((item: { msg?: string }) => item.msg || 'Invalid input').join('; ') : message
    } catch {
      // Keep the useful status message when an error response is not JSON.
    }
    throw new ApiError(message, response.status)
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

export { API_BASE, request }
