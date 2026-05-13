const API_BASE = '/api'

export async function fetchSessions() {
  const res = await fetch(`${API_BASE}/sessions`)
  if (!res.ok) return []
  const data = await res.json()
  return data.sessions || []
}

export async function fetchSessionMessages(sessionId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}`)
  if (!res.ok) return { messages: [], title: '' }
  return await res.json()
}

export async function deleteSessionApi(sessionId) {
  await fetch(`${API_BASE}/sessions/${sessionId}`, { method: 'DELETE' })
}
