import { Activity, ChevronDown, RefreshCw, ShieldCheck, Video } from 'lucide-react'
import { backendLabel, formatClock, jobStatusTone } from '../format.js'

export default function Header({ meta, dashboard, scope, onScopeChange, onRefresh, refreshing }) {
  const jobs = dashboard?.jobs || []
  const backend = backendLabel(meta)
  const active = dashboard?.active_job
  const lastUpdated = dashboard?.generated_at

  return (
    <header className="app-header">
      <div className="header-top">
        <div className="brand">
          <div className="brand-logo">
            <ShieldCheck size={26} strokeWidth={2.2} />
          </div>
          <div className="brand-text">
            <h1>AI-Based Employee PPE Compliance Monitoring</h1>
            <p>Pose detection · ByteTrack tracking · PPE detection · SOP rules · VideoChat3-4B</p>
          </div>
        </div>

        <div className="header-controls">
          <span
            className={`chip tone-${backend.tone}`}
            title="VideoChat3-4B is supplementary and never overrides detector/SOP decisions."
          >
            <Video size={14} /> {backend.label}
          </span>

          <div className="scope-select">
            <label htmlFor="scope-select">
              <Activity size={14} /> Dashboard scope
            </label>
            <div className="select-wrap">
              <select id="scope-select" value={scope} onChange={(event) => onScopeChange(event.target.value)}>
                <option value="all">All videos ({jobs.length})</option>
                {jobs.map((job) => (
                  <option key={job.id} value={job.id}>
                    {job.original_filename} · {job.status.toUpperCase()}
                  </option>
                ))}
              </select>
              <ChevronDown size={15} className="select-caret" />
            </div>
          </div>

          <button className="btn btn-ghost refresh-btn" onClick={onRefresh} disabled={refreshing} title="Refresh now">
            <RefreshCw size={16} className={refreshing ? 'spin' : ''} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      <div className="live-line">
        <span className="live-dot" />
        <span>Live updates every 2s</span>
        {lastUpdated && <span className="muted">· updated {formatClock(lastUpdated)}</span>}
        {active && (
          <span className="active-pill">
            <span className={`mini-dot tone-${jobStatusTone(active.status)}`} />
            {active.status === 'processing'
              ? `Processing ${active.original_filename} — ${Math.round((active.progress || 0) * 100)}%`
              : `Queued: ${active.original_filename}`}
          </span>
        )}
      </div>
    </header>
  )
}