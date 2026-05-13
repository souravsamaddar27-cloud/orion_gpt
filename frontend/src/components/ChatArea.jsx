import { useRef, useEffect } from 'react'
import MessageBubble from './MessageBubble'
import InputBar from './InputBar'

export default function ChatArea({ messages, isStreaming, onSend, sidebarOpen, onToggleSidebar }) {
  const scrollRef = useRef(null)

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [messages])

  return (
    <div className="flex-1 flex flex-col h-full relative bg-gradient-to-br from-blue-8/30 via-neutral-0 to-blue-8/20">
      {/* Expand sidebar button (shown when sidebar is collapsed) */}
      {!sidebarOpen && (
        <button
          onClick={onToggleSidebar}
          className="absolute top-4 left-4 z-10 p-2 rounded-full hover:bg-blue-8 text-blue-70 transition-colors"
          title="Open sidebar"
        >
          <svg width="20" height="20" viewBox="0 0 32 32" fill="currentColor">
            <path d="M28 4H4C2.9 4 2 4.9 2 6V26C2 27.1 2.9 28 4 28H28C29.1 28 30 27.1 30 26V6C30 4.9 29.1 4 28 4ZM10 26H4V6H10V26ZM28 26H12V6H28V26Z" />
          </svg>
        </button>
      )}

      {/* Chat card */}
      <div className="flex-1 flex flex-col m-4 bg-white/80 backdrop-blur-sm rounded-lg border border-black-10 shadow-lg overflow-hidden">
        {/* Messages */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto mask-scroll-fade p-6 space-y-4">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full text-black-55">
              <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" className="mb-4 text-blue-70/50">
                <path d="M12 22c5.523 0 10-4.477 10-10S17.523 2 12 2 2 6.477 2 12s4.477 10 10 10z" />
                <path d="M8 12h8M12 8v8" />
              </svg>
              <p className="text-lg font-semibold text-black-77">Orion GPT</p>
              <p className="text-sm mt-1">Ask me anything about the Orion platform</p>
            </div>
          )}
          {messages.map((msg, i) => (
            <MessageBubble key={i} message={msg} isLast={i === messages.length - 1} isStreaming={isStreaming} />
          ))}
        </div>

        {/* Input bar */}
        <InputBar onSend={onSend} disabled={isStreaming} />
      </div>
    </div>
  )
}
