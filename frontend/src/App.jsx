import { useState, useCallback } from 'react'
import Sidebar from './components/Sidebar'
import ChatArea from './components/ChatArea'
import { useChat } from './hooks/useChat'
import { useSessions } from './hooks/useSessions'

export default function App() {
  const [currentSessionId, setCurrentSessionId] = useState(() => crypto.randomUUID())
  const [sidebarOpen, setSidebarOpen] = useState(true)

  const { sessions, refresh: refreshSessions, deleteSession } = useSessions()
  const { messages, isStreaming, sendMessage, loadSession, clearMessages } = useChat(currentSessionId)

  const handleNewChat = useCallback(() => {
    const newId = crypto.randomUUID()
    setCurrentSessionId(newId)
    clearMessages()
  }, [clearMessages])

  const handleSelectSession = useCallback((sessionId) => {
    setCurrentSessionId(sessionId)
    loadSession(sessionId)
  }, [loadSession])

  const handleDeleteSession = useCallback(async (sessionId) => {
    await deleteSession(sessionId)
    if (sessionId === currentSessionId) {
      handleNewChat()
    }
  }, [deleteSession, currentSessionId, handleNewChat])

  const handleSend = useCallback(async (text) => {
    await sendMessage(text)
    refreshSessions()
  }, [sendMessage, refreshSessions])

  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar
        open={sidebarOpen}
        onToggle={() => setSidebarOpen(!sidebarOpen)}
        sessions={sessions}
        currentSessionId={currentSessionId}
        onNewChat={handleNewChat}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
      />
      <ChatArea
        messages={messages}
        isStreaming={isStreaming}
        onSend={handleSend}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen(true)}
      />
    </div>
  )
}
