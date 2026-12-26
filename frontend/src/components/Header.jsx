import { RefreshCw } from 'lucide-react'

export default function Header({ title, description, jobs, scope, onScopeChange, onRefresh, refreshing }) {
  return (
    <header className="app-header">
      <div className="page-title">
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      <div className="header-controls">
        <div className="scope-select">
          <label htmlFor="scope-select">Video</label>
          <select id="scope-select" aria-label="Video" value={scope} onChange={(event) => onScopeChange(event.target.value)}>
            <option value="all">All videos ({jobs.length})</option>
            {jobs.map((job) => (
              <option key={job.id} value={job.id}>
                {job.original_filename} ({job.status})
              </option>
            ))}
          </select>
        </div>
        <button type="button" className="btn btn-ghost" onClick={onRefresh} disabled={refreshing}>
          <RefreshCw size={15} className={refreshing ? 'spin' : ''} /> Refresh
        </button>
      </div>
    </header>
  )
}
