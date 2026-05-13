import { useState, useCallback } from 'react'
import Markdown from 'react-markdown'

export default function MessageBubble({ message, isLast, isStreaming }) {
  const [copied, setCopied] = useState(false)
  const isUser = message.role === 'user'

  const handleCopy = useCallback(() => {
    navigator.clipboard.writeText(message.content)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }, [message.content])

  const timestamp = message.timestamp
    ? new Date(message.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    : ''

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] bg-blue-8 rounded-lg p-4">
          <div className="flex items-center gap-2 mb-1">
            <div className="h-6 w-6 bg-blue-70 text-white rounded-full flex items-center justify-center text-xs font-semibold">
              U
            </div>
            <span className="text-xs font-semibold text-black-77">You</span>
            {timestamp && <span className="text-xs text-black-55">{timestamp}</span>}
          </div>
          <div className="text-sm text-black-77 whitespace-pre-wrap">{message.content}</div>
        </div>
      </div>
    )
  }

  // Assistant message
  return (
    <div className="flex justify-start">
      <div className="max-w-[85%]">
        <div className="prose text-sm text-black-77">
          {isLast && isStreaming ? (
            <span className="whitespace-pre-wrap">
              {message.content}
              <span className="inline-block w-2 h-4 bg-blue-70 animate-pulse ml-0.5" />
            </span>
          ) : (
            <Markdown>{message.content}</Markdown>
          )}
        </div>

        {/* Action buttons — only show when not streaming */}
        {!(isLast && isStreaming) && message.content && (
          <div className="flex items-center gap-1 mt-2">
            <button
              onClick={handleCopy}
              className="flex items-center gap-1 px-3 py-1 text-xs text-black-77 border border-black-10 rounded-full hover:border-black-30 transition-colors"
              title="Copy"
            >
              <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
                <path fillRule="evenodd" clipRule="evenodd" d="M1 9H2V2H9V1H2C1.73478 1 1.48043 1.10536 1.29289 1.29289C1.10536 1.48043 1 1.73478 1 2V9ZM14 14V5H5V14H14ZM5 4H14C14.2652 4 14.5196 4.10536 14.7071 4.29289C14.8946 4.48043 15 4.73478 15 5V14C15 14.2652 14.8946 14.5196 14.7071 14.7071C14.5196 14.8946 14.2652 15 14 15H5C4.73478 15 4.48043 14.8946 4.29289 14.7071C4.10536 14.5196 4 14.2652 4 14V5C4 4.73478 4.10536 4.48043 4.29289 4.29289C4.48043 4.10536 4.73478 4 5 4Z" />
              </svg>
              {copied ? 'Copied!' : 'Copy'}
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
