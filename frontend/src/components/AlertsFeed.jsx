import { AlertTriangle, Clock, Eye, Film, Loader2, Radio, ShieldAlert, Sparkles } from 'lucide-react'
import { formatConfidence, isRecent, ppeLabel, ppeStatusTone, ppeStatusLabel, videoChatMeta, reviewTone } from '../format.js'

function VerdictChip({ videochat }) {
  const meta = videoChatMeta(videochat)
  return (
    <span className={`chip chip-sm tone-${meta.tone}`} title={meta.detail}>
      {meta.label}
    </span>
  )
}

function AlertCard({ alert, onSelect }) {
  const vc = videoChatMeta(alert.videochat)
  const recent = isRecent(alert.created_at)
  const accent = ppeStatusTone(alert.ppe_status)

  return (
    <article className={`alert-card ${alert.severity === 'high' ? 'high-confidence' : ''}`}>
      <div className="alert-media">
        <button
          type="button"
          className="alert-media-btn"
          onClick={() => onSelect(alert)}
          aria-label={`Open incident ${alert.alert_id}`}
        >
          {alert.screenshot_url ? (
            <img src={alert.screenshot_url} alt={`Incident screenshot for ${alert.alert_id}`} loading="lazy" />
          ) : (
            <span className="media-fallback">
              <AlertTriangle size={26} />
            </span>
          )}
          <span className="alert-id-badge">{alert.alert_id}</span>
          {alert.severity === 'high' && (
            <span className="hc-badge">
              <ShieldAlert size={12} /> High
            </span>
          )}
          {recent && <span className="new-badge">NEW</span>}
          <span className="alert-media-zoom">
            <Eye size={15} /> View
          </span>
        </button>
      </div>

      <div className="alert-body">
        <div className="alert-top">
          <div className="alert-plate-wrap">
            <div className={`alert-plate tone-${accent}`}>{ppeLabel(alert.missing_ppe_item)}</div>
            <div className="alert-plate-sub">
              {ppeStatusLabel(alert.ppe_status)} · {alert.violation_category}
            </div>
          </div>
          <span className={`chip chip-sm tone-${reviewTone(alert.review_status)}`}>
            {alert.review_status}
          </span>
        </div>

        <div className="alert-direction">
          <AlertTriangle size={15} />
          <strong>{alert.missing_ppe_label} not compliant</strong>
        </div>

        <div className="alert-meta-grid">
          <div>
            <span>Employee</span>
            <strong>{alert.employee_tracking_id}</strong>
          </div>
          <div>
            <span>SOP rule</span>
            <strong>{alert.sop_rule_code || '—'}</strong>
          </div>
          <div>
            <span>Video time</span>
            <strong className="mono">
              <Clock size={12} /> {alert.timestamp_label}
            </strong>
          </div>
          <div>
            <span>Detection confidence</span>
            <strong>{formatConfidence(alert.detection_confidence)}</strong>
          </div>
        </div>

        <div className="alert-vc">
          <div className="vc-head">
            <span className="vc-title">
              <Sparkles size={14} /> VideoChat3-4B
            </span>
            <VerdictChip videochat={alert.videochat} />
          </div>
          <p>{alert.videochat?.analysis || vc.detail}</p>
        </div>

        <div className="alert-actions">
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => onSelect(alert)}>
            <Eye size={14} /> View details
          </button>
          {alert.clip_url && (
            <a className="btn btn-ghost btn-sm" href={alert.clip_url} target="_blank" rel="noreferrer">
              <Film size={14} /> Incident clip
            </a>
          )}
        </div>
      </div>
    </article>
  )
}

export default function AlertsFeed({ alerts, activeJob, onSelectAlert, scopeLabel }) {
  const progress = Math.max(0, Math.min(1, activeJob?.progress || 0))

  return (
    <section className="panel alerts-panel">
      <div className="panel-header">
        <div>
          <h2>
            <Radio size={18} /> PPE Violation Alerts
          </h2>
          <p className="panel-sub">{scopeLabel}</p>
        </div>
        <div className="header-badges">
          <span className="count-pill">
            {alerts.length} incident{alerts.length === 1 ? '' : 's'}
          </span>
          <span className="chip chip-sm tone-danger live-chip">
            <span className="live-dot" /> Live
          </span>
        </div>
      </div>

      {activeJob && (
        <div className="progress-panel">
          <div className="progress-top">
            <Loader2 size={16} className={activeJob.status === 'processing' ? 'spin' : ''} />
            <strong>{activeJob.original_filename}</strong>
            <span className="progress-stage">{activeJob.stage}</span>
            <span className="spacer" />
            <span className="mono">{Math.round(progress * 100)}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${progress * 100}%` }} />
          </div>
          <div className="progress-sub">
            Frame {activeJob.processed_frames}/{activeJob.total_frames || '—'} · {Math.round(progress * 100)}%
          </div>
        </div>
      )}

      {alerts.length === 0 ? (
        <div className="empty-state">
          <ShieldAlert size={34} />
          <strong>No PPE violations in this scope</strong>
          <p>
            Alerts appear after an employee has a confirmed missing or incorrectly worn PPE item under the active SOP rules.
          </p>
        </div>
      ) : (
        <div className="alerts-grid">
          {alerts.map((alert) => (
            <AlertCard key={`${alert.job_id}-${alert.alert_id}`} alert={alert} onSelect={onSelectAlert} />
          ))}
        </div>
      )}
    </section>
  )
}