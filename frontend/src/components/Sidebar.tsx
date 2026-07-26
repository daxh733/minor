import { Plus, MessageSquare, Trash2, Boxes, X } from 'lucide-react'
import type { SessionSummary } from '../types'

/**
 * Left sidebar: New chat button + saved chat history (ChatGPT-style).
 * Static column on desktop; slide-over drawer on mobile (controlled by `open`).
 * Each chat keeps its OWN library + messages, restored on click.
 */
export default function Sidebar({
  sessions, currentId, onNew, onSelect, onDelete, open, onClose,
}: {
  sessions: SessionSummary[]
  currentId: string | null
  onNew: () => void
  onSelect: (id: string) => void
  onDelete: (id: string) => void
  open: boolean
  onClose: () => void
}) {
  return (
    <>
      {/* Mobile backdrop */}
      {open && (
        <div className="fixed inset-0 z-30 bg-slate-900/40 backdrop-blur-sm md:hidden" onClick={onClose} />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 transform flex-col border-r border-slate-200 bg-white transition-transform duration-300 dark:border-slate-800 dark:bg-slate-900 md:static md:z-auto md:translate-x-0 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Brand + close (mobile) */}
        <div className="flex items-center justify-between px-4 py-3">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-accent-500 to-accent-700 text-white">
              <Boxes className="h-5 w-5" />
            </div>
            <span className="text-sm font-semibold text-slate-800 dark:text-slate-100">Multimodal RAG</span>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 md:hidden">
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* New chat */}
        <div className="px-3">
          <button
            onClick={onNew}
            className="flex w-full items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm font-medium text-slate-700 transition hover:border-accent-300 hover:bg-accent-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-accent-500/40 dark:hover:bg-slate-800/60"
          >
            <Plus className="h-4 w-4" /> New chat
          </button>
        </div>

        {/* Chat list */}
        <div className="scroll-thin mt-3 flex-1 overflow-y-auto px-2 pb-4">
          <p className="px-2 py-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">Chats</p>
          {sessions.length === 0 ? (
            <p className="px-2 py-3 text-xs text-slate-400">No saved chats yet.</p>
          ) : (
            <ul className="space-y-1">
              {sessions.map((s) => (
                <li key={s.id}>
                  <div
                    className={`group flex items-center gap-2 rounded-lg px-2.5 py-2 text-sm transition ${
                      currentId === s.id
                        ? 'bg-accent-50 text-accent-800 dark:bg-accent-500/15 dark:text-accent-100'
                        : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'
                    }`}
                  >
                    <button onClick={() => onSelect(s.id)} className="flex min-w-0 flex-1 items-center gap-2 text-left">
                      <MessageSquare className="h-4 w-4 shrink-0 opacity-60" />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate">{s.title}</span>
                        <span className="block truncate text-[10px] text-slate-400">
                          {s.file_count} file(s) · {s.message_count} msg
                        </span>
                      </span>
                    </button>
                    <button
                      onClick={() => onDelete(s.id)}
                      className="rounded p-1 text-slate-400 opacity-0 transition hover:bg-red-50 hover:text-red-500 group-hover:opacity-100 dark:hover:bg-red-500/10"
                      title="Delete chat"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </aside>
    </>
  )
}
