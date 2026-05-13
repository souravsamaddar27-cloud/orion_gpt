import { useState, useMemo } from 'react'

export default function Sidebar({
  open,
  onToggle,
  sessions,
  currentSessionId,
  onNewChat,
  onSelectSession,
  onDeleteSession,
}) {
  const [search, setSearch] = useState('')

  const filtered = useMemo(() => {
    if (!search.trim()) return sessions
    const q = search.toLowerCase()
    return sessions.filter(s => s.title.toLowerCase().includes(q))
  }, [sessions, search])

  if (!open) return null

  return (
    <div className="w-[332px] flex-shrink-0 flex flex-col bg-neutral-0 border-r border-black-10 h-full">
      {/* Header */}
      <div className="flex justify-between items-center px-4 pt-4 pb-2">
        <h2 className="text-base font-semibold">Conversations</h2>
        <button
          onClick={onToggle}
          className="p-2 rounded-full hover:bg-blue-8 text-blue-70 transition-colors"
          title="Collapse sidebar"
        >
          <svg width="20" height="20" viewBox="0 0 32 32" fill="currentColor">
            <path d="M28 4H4C2.9 4 2 4.9 2 6V26C2 27.1 2.9 28 4 28H28C29.1 28 30 27.1 30 26V6C30 4.9 29.1 4 28 4ZM10 26H4V6H10V26ZM28 15H17.8L21.4 11.4L20 10L14 16L20 22L21.4 20.6L17.8 17H28V26H12V6H28V15Z" />
          </svg>
        </button>
      </div>

      {/* New Chat button */}
      <div className="px-4 pb-2">
        <button
          onClick={onNewChat}
          className="w-full h-8 flex items-center justify-center gap-2 bg-blue-70 text-white rounded-full text-sm font-semibold hover:bg-blue-80 active:bg-blue-100 transition-colors"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
            <path fillRule="evenodd" clipRule="evenodd" d="M11 6.707L14 3.707V6H15V2H11V3H13.293L10.293 6L11 6.707ZM6 11H2V4H8V3H2C1.73478 3 1.48043 3.10536 1.29289 3.29289C1.10536 3.48043 1 3.73478 1 4V11C1 11.2652 1.10536 11.5196 1.29289 11.7071C1.48043 11.8946 1.73478 12 2 12H6V11ZM5.94765 14.4L6.74765 15L9 12H12C12.2651 11.9997 12.5193 11.8942 12.7068 11.7068C12.8942 11.5193 12.9997 11.2651 13 11V8H12V11H8.5L5.94765 14.4Z" />
          </svg>
          New chat
        </button>
      </div>

      {/* Search */}
      <div className="px-4 pb-2">
        <div className="relative">
          <div className="absolute left-3 top-1/2 -translate-y-1/2 text-blue-70">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
              <path d="M14.5 13.7931L10.724 10.017C11.6313 8.9277 12.0838 7.5305 11.9872 6.11608C11.8907 4.70165 11.2525 3.37891 10.2055 2.423C9.15856 1.4671 7.78335 0.951637 6.366 0.983845C4.94866 1.01605 3.59829 1.59345 2.59581 2.59593C1.59333 3.5984 1.01593 4.94877 0.983727 6.36612C0.951519 7.78347 1.46698 9.15867 2.42289 10.2057C3.37879 11.2526 4.70154 11.8908 6.11596 11.9873C7.53038 12.0839 8.92758 11.6314 10.0169 10.7241L13.7929 14.5001L14.5 13.7931ZM2 6.50012C2 5.6101 2.26392 4.74007 2.75839 4.00005C3.25285 3.26003 3.95566 2.68325 4.77792 2.34266C5.60019 2.00207 6.50499 1.91295 7.37791 2.08658C8.25082 2.26022 9.05264 2.6888 9.68198 3.31814C10.3113 3.94747 10.7399 4.7493 10.9135 5.62221C11.0872 6.49513 10.9981 7.39993 10.6575 8.22219C10.3169 9.04446 9.74009 9.74726 9.00007 10.2417C8.26004 10.7362 7.39002 11.0001 6.5 11.0001C5.30693 10.9988 4.16311 10.5243 3.31948 9.68064C2.47585 8.83701 2.00132 7.69319 2 6.50012Z" />
            </svg>
          </div>
          <input
            type="text"
            placeholder="Search conversations..."
            value={search}
            onChange={e => setSearch(e.target.value)}
            className="w-full pl-10 pr-3 py-2 rounded-full border border-blue-70 bg-neutral-0 text-sm text-black-77 placeholder:text-black-55 outline-none focus:border-blue-70"
          />
        </div>
      </div>

      {/* Conversation List */}
      <div className="flex-1 overflow-y-auto no-scrollbar px-2">
        {filtered.length === 0 && (
          <p className="text-center text-sm text-black-55 mt-8">No conversations yet</p>
        )}
        {filtered.map(session => (
          <div
            key={session.session_id}
            className={`group flex items-center rounded transition-all cursor-pointer ${
              session.session_id === currentSessionId
                ? 'bg-blue-8'
                : 'hover:bg-neutral-50'
            }`}
          >
            <button
              onClick={() => onSelectSession(session.session_id)}
              className="flex-1 py-3 px-3 text-left text-sm text-black-77 truncate"
              title={session.title}
            >
              <span className={session.session_id === currentSessionId ? 'font-semibold' : ''}>
                {session.title}
              </span>
            </button>
            <button
              onClick={(e) => { e.stopPropagation(); onDeleteSession(session.session_id) }}
              className="opacity-0 group-hover:opacity-100 p-2 mr-1 hover:bg-blue-8 rounded transition-opacity"
              title="Delete conversation"
            >
              <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" className="text-black-55">
                <path d="M12 4.7L11.3 4L8 7.3L4.7 4L4 4.7L7.3 8L4 11.3L4.7 12L8 8.7L11.3 12L12 11.3L8.7 8L12 4.7Z" />
              </svg>
            </button>
          </div>
        ))}
      </div>
    </div>
  )
}
