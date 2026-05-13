import { useState, useCallback, useRef } from 'react'
import { streamChat } from '../lib/sse'
import { fetchSessionMessages } from '../lib/api'

export function useChat(sessionId) {
  const [messages, setMessages] = useState([])
  const [isStreaming, setIsStreaming] = useState(false)
  const sessionRef = useRef(sessionId)
  sessionRef.current = sessionId

  const sendMessage = useCallback(async (text) => {
    if (!text.trim() || isStreaming) return

    // Add user message
    const userMsg = { role: 'user', content: text, timestamp: new Date().toISOString() }
    setMessages(prev => [...prev, userMsg])

    // Add placeholder assistant message
    const assistantIdx = messages.length + 1
    setMessages(prev => [...prev, { role: 'assistant', content: '', timestamp: new Date().toISOString() }])
    setIsStreaming(true)

    await streamChat(
      sessionRef.current,
      text,
      // onDelta — append token to last assistant message
      (delta) => {
        setMessages(prev => {
          const updated = [...prev]
          const last = updated[updated.length - 1]
          updated[updated.length - 1] = { ...last, content: last.content + delta }
          return updated
        })
      },
      // onDone
      () => {
        setIsStreaming(false)
      },
      // onError
      (error) => {
        setMessages(prev => {
          const updated = [...prev]
          const last = updated[updated.length - 1]
          updated[updated.length - 1] = { ...last, content: `[Error] ${error}` }
          return updated
        })
        setIsStreaming(false)
      }
    )
  }, [isStreaming, messages.length])

  const loadSession = useCallback(async (sid) => {
    const data = await fetchSessionMessages(sid)
    if (data.messages) {
      setMessages(data.messages.map(m => ({
        role: m.role,
        content: m.content,
        timestamp: m.timestamp,
      })))
    }
  }, [])

  const clearMessages = useCallback(() => {
    setMessages([])
  }, [])

  return { messages, isStreaming, sendMessage, loadSession, clearMessages }
}
