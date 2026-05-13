import { useState, useEffect, useCallback } from 'react'
import { fetchSessions, deleteSessionApi } from '../lib/api'

export function useSessions() {
  const [sessions, setSessions] = useState([])

  const refresh = useCallback(async () => {
    const data = await fetchSessions()
    setSessions(data)
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const deleteSession = useCallback(async (sessionId) => {
    await deleteSessionApi(sessionId)
    setSessions(prev => prev.filter(s => s.session_id !== sessionId))
  }, [])

  return { sessions, refresh, deleteSession }
}
