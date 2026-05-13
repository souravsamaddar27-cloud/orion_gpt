import { useState, useRef, useCallback, useEffect } from 'react'

export default function InputBar({ onSend, disabled }) {
  const [text, setText] = useState('')
  const textareaRef = useRef(null)

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current
    if (el) {
      el.style.height = 'auto'
      el.style.height = Math.min(el.scrollHeight, 250) + 'px'
    }
  }, [text])

  const handleSubmit = useCallback((e) => {
    e?.preventDefault()
    if (!text.trim() || disabled) return
    onSend(text.trim())
    setText('')
  }, [text, disabled, onSend])

  const handleKeyDown = useCallback((e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit()
    }
  }, [handleSubmit])

  return (
    <form onSubmit={handleSubmit} className="relative border-t border-black-10 bg-white px-4 py-4">
      <div className="relative">
        <textarea
          ref={textareaRef}
          value={text}
          onChange={e => setText(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Start typing..."
          disabled={disabled}
          rows={1}
          className="w-full resize-none rounded-lg border border-black-10 bg-transparent px-4 py-3 pr-12 text-sm text-black-77 placeholder:text-black-55 outline-none focus:border-blue-70 disabled:cursor-not-allowed disabled:text-black-30 min-h-[51px] max-h-[250px] transition-colors"
        />
        <button
          type="submit"
          disabled={disabled || !text.trim()}
          className="absolute bottom-3 right-3 h-8 w-8 flex items-center justify-center rounded-full bg-blue-70 text-white hover:bg-blue-80 active:bg-blue-100 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          title="Send message"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
            <path d="M1 1L15 8L1 15V9L10 8L1 7V1Z" />
          </svg>
        </button>
      </div>
      <div className="flex items-center mt-2 text-xs text-black-55">
        <span>llama3.1:8b</span>
        <span className="mx-2">•</span>
        <span>Orion GPT</span>
      </div>
    </form>
  )
}
