// ---------------------------------------------------------------------------
// Centralized API client with token auth. Every request carries the logged-in
// user's Bearer token, so the backend scopes all data to that user.
// ---------------------------------------------------------------------------

import type {
  HealthResponse, IngestResponse, FilesResponse, DeleteFileResponse,
  QueryResponse, ImageQueryResponse, AudioQueryResponse, TranscribeResponse,
  SourceDetail, ModalityFilter, SessionSummary, SessionDetail,
  AuthUser, AuthResponse, ProvidersResponse, ProviderName,
} from './types'

// ---- token -----------------------------------------------------------------
let TOKEN = ''
try { TOKEN = localStorage.getItem('token') || '' } catch { /* ignore */ }

export function setToken(t: string) {
  TOKEN = t
  try { localStorage.setItem('token', t) } catch { /* ignore */ }
}
export function clearToken() {
  TOKEN = ''
  try { localStorage.removeItem('token') } catch { /* ignore */ }
}
export function hasToken() { return !!TOKEN }

// ---- core fetch ------------------------------------------------------------
async function request<T>(url: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (TOKEN) headers.set('Authorization', `Bearer ${TOKEN}`)

  let res: Response
  try {
    res = await fetch(url, { ...init, headers })
  } catch (err) {
    throw new Error(`Cannot reach the backend. Is the server running? (${(err as Error).message})`)
  }

  if (res.status === 401) {
    // Token missing/expired — force re-login.
    clearToken()
    window.dispatchEvent(new CustomEvent('auth-expired'))
    throw new Error('Your session expired. Please log in again.')
  }
  if (!res.ok) {
    let detail = ''
    try {
      const body = await res.json()
      detail = body?.detail || body?.error || JSON.stringify(body)
    } catch { detail = await res.text().catch(() => '') }
    throw new Error(`Request failed (${res.status}): ${detail || res.statusText}`)
  }
  return (await res.json()) as T
}

const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

// ---- auth ------------------------------------------------------------------
export const register = (email: string, password: string) =>
  request<AuthResponse>('/api/auth/register', json({ email, password }))

export const login = (email: string, password: string) =>
  request<AuthResponse>('/api/auth/login', json({ email, password }))

export const me = () => request<{ user: AuthUser }>('/api/auth/me').then((r) => r.user)

// ---- health ----------------------------------------------------------------
export const health = () => request<HealthResponse>('/api/health')

// ---- sessions --------------------------------------------------------------
export const listSessions = () =>
  request<{ sessions: SessionSummary[] }>('/api/sessions').then((r) => r.sessions)
export const createSession = (title = 'New chat') =>
  request<SessionDetail>('/api/sessions', json({ title }))
export const getSession = (id: string) =>
  request<SessionDetail>(`/api/sessions/${encodeURIComponent(id)}`)
export const renameSession = (id: string, title: string) =>
  request<SessionDetail>(`/api/sessions/${encodeURIComponent(id)}`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  })
export const deleteSession = (id: string) =>
  request<{ status: string }>(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' })

// ---- ingestion -------------------------------------------------------------
export function ingest(sessionId: string, files: File[]): Promise<IngestResponse> {
  const form = new FormData()
  form.append('session_id', sessionId)
  for (const f of files) form.append('files', f)
  return request<IngestResponse>('/api/ingest', { method: 'POST', body: form })
}
export const listFiles = (sessionId: string) =>
  request<FilesResponse>(`/api/files?session_id=${encodeURIComponent(sessionId)}`)
export const deleteFile = (sessionId: string, name: string) =>
  request<DeleteFileResponse>(
    `/api/files/${encodeURIComponent(name)}?session_id=${encodeURIComponent(sessionId)}`,
    { method: 'DELETE' })

// ---- querying --------------------------------------------------------------
export function query(sessionId: string, q: string, topK: number,
                      modality: ModalityFilter, files: string[],
                      provider?: ProviderName): Promise<QueryResponse> {
  return request<QueryResponse>('/api/query', json({
    session_id: sessionId, query: q, top_k: topK, modality,
    files: files.length ? files : null,
    provider: provider ?? null,
  }))
}
export function queryImage(sessionId: string, file: File, topK: number, files: string[],
                           provider?: ProviderName): Promise<ImageQueryResponse> {
  const form = new FormData()
  form.append('session_id', sessionId); form.append('file', file); form.append('top_k', String(topK))
  if (files.length) form.append('files', files.join(','))
  if (provider) form.append('provider', provider)
  return request<ImageQueryResponse>('/api/query/image', { method: 'POST', body: form })
}
export function queryAudio(sessionId: string, file: File, topK: number, files: string[],
                           provider?: ProviderName): Promise<AudioQueryResponse> {
  const form = new FormData()
  form.append('session_id', sessionId); form.append('file', file); form.append('top_k', String(topK))
  if (files.length) form.append('files', files.join(','))
  if (provider) form.append('provider', provider)
  return request<AudioQueryResponse>('/api/query/audio', { method: 'POST', body: form })
}
export function transcribe(sessionId: string, blob: Blob): Promise<TranscribeResponse> {
  const form = new FormData()
  form.append('session_id', sessionId); form.append('file', blob, 'recording.webm')
  return request<TranscribeResponse>('/api/transcribe', { method: 'POST', body: form })
}

// ---- sources ---------------------------------------------------------------
export const getSource = (id: string) =>
  request<SourceDetail>(`/api/source/${encodeURIComponent(id)}`)

// ---- providers -------------------------------------------------------------
export const getProviders = () =>
  request<ProvidersResponse>('/api/providers')

export const setProviderKey = (provider: ProviderName, apiKey: string) =>
  request<{ status: string; provider: string; has_key: boolean }>(
    '/api/providers/key', json({ provider, api_key: apiKey }))

export const deleteProviderKey = (provider: ProviderName) =>
  request<{ status: string; provider: string; has_key: boolean }>(
    `/api/providers/key/${encodeURIComponent(provider)}`, { method: 'DELETE' })

export const validateProviderKey = (provider: ProviderName, apiKey: string) =>
  request<{ provider: string; valid: boolean }>(
    '/api/providers/validate', json({ provider, api_key: apiKey }))

// ---- media ---------------------------------------------------------------
export async function getMediaUrl(url: string): Promise<string> {
  const headers = new Headers();

  if (TOKEN) {
    headers.set("Authorization", `Bearer ${TOKEN}`);
  }

  const res = await fetch(url, { headers });

  if (res.status === 401) {
    clearToken();
    window.dispatchEvent(new CustomEvent("auth-expired"));
    throw new Error("Your session expired.");
  }

  if (!res.ok) {
    throw new Error(`Failed to load media (${res.status})`);
  }

  const blob = await res.blob();

  return URL.createObjectURL(blob);
}