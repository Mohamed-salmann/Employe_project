import { BookOpen, ClipboardCheck, HardHat, LayoutDashboard, ShieldCheck } from 'lucide-react'
import { backendLabel, formatClock } from '../format.js'

const ICONS = { overview: LayoutDashboard, sop: ClipboardCheck, ppe: HardHat, library: BookOpen }

export default function Sidebar({ views, view, onNavigate, counts = {}, meta, updatedAt }) {
  const backend = backendLabel(meta)
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-logo">
          <ShieldCheck size={20} />
        </div>
        <div>
          <div className="brand-name">Compliance Monitor</div>
          <div className="brand-sub">SOP and PPE analysis</div>
        </div>
      </div>
      <nav className="nav" aria-label="Main">
        {Object.entries(views).map(([key, item]) => {
          const Icon = ICONS[key]
          return (
            <button
              key={key}
              type="button"
              className="nav-item"
              aria-current={view === key ? 'page' : undefined}
              onClick={() => onNavigate(key)}
            >
              <Icon size={17} /> {item.title}
              {counts[key] > 0 && <span className="nav-count" title="Alerts waiting for review">{counts[key]}</span>}
            </button>
          )
        })}
      </nav>
      <div className="sidebar-foot">
        <div className="sidebar-model">
          <span className={`status-dot tone-${backend.tone}`} /> {backend.label}
        </div>
        {updatedAt && <div>Updated {formatClock(updatedAt)}</div>}
      </div>
    </aside>
  )
}
