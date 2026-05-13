/**
 * SSE stream consumer for /api/chat/stream
 */
export async function streamChat(sessionId, message, onDelta, onDone, onError) {
  try {
    const response = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, message }),
    })

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`)
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let fullText = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() // Keep incomplete line in buffer

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue
        const payload = line.slice(6).trim()

        if (payload === '[DONE]') {
          onDone(fullText)
          return
        }

        try {
          const event = JSON.parse(payload)
          if (event.type === 'text-delta') {
            fullText += event.delta
            onDelta(event.delta)
          }
        } catch {
          // Skip malformed JSON lines
        }
      }
    }

    // Stream ended without [DONE] — still finish cleanly
    onDone(fullText)
  } catch (err) {
    onError(err.message || 'Stream connection failed')
  }
}
