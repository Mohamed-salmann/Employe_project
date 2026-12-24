import { useEffect, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Film,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  ScanLine,
  ShieldAlert,
  Sparkles,
  Video,
  X,
} from 'lucide-react'
import { apiPatch, apiPost } from '../api.js'
import {
  complianceTone,
  formatConfidence,
  formatDateTime,
  formatDuration,
  ppeLabel,
  ppeStatusTone,
  ppeStatusLabel,
  reviewTone,
  videoChatMeta,
} from '../format.js'

export default function AlertModal({ alert, onClose, onUpdated }) {
  const [reviewStatus, setReviewStatus] = useState(alert.review_status || 'pending')
  const [notes, setNotes] = useState(alert.review_notes || '')
  const [busy, setBusy] = useState(false)
  const [reanalyzing, setReanalyzing] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    setReviewStatus(alert.review_status || 'pending')
    setNotes(alert.review_notes || '')
  }, [alert.id, alert.review_status, alert.review_notes])

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      document.body.style.overflow = previousOverflow
    }
  }, [onClose])

  const vc = alert.videochat || {}
  const vcMeta = videoChatMeta(vc)
  const details = alert.evidence || {}

  const submitReview = async () => {
    setBusy(true)
    setError('')
    try {
      const updated = await apiPatch(`/api/alerts/${alert.id}/review`, {
        review_status: reviewStatus,
        review_notes: notes || null,
      })
      onUpdated?.(updated)
    } catch (err) {
      setError(err.message || 'Could not update review')
    } finally {
      setBusy(false)
    }
  }

  const reanalyze = async () => {
    setReanalyzing(true)
    setError('')
    try {
      const updated = await apiPost(`/api/alerts/${alert.id}/reanalyze`)
      onUpdated?.(updated)
    } catch (err) {
      setError(err.message || 'Could not reanalyze')
    } finally {
      setReanalyzing(false)
    }
  }

  return (
    <div
      className="modal-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="alert-modal-title">
        <div className="modal-header">
          <div>
            <span className="eyebrow">PPE violation incident</span>
            <h3 id="alert-modal-title">
              {alert.alert_id} <span className="muted">· {alert.employee_tracking_id}</span>
            </h3>
            <div className="modal-header-chips">
              <span className={`chip chip-sm ${alert.severity === 'high' ? 'tone-high' : 'tone-muted'}`}>
                {alert.severity === 'high' && <ShieldAlert size={13} />}
                {alert.severity} · {formatConfidence(alert.detection_confidence)}
              </span>
              <span className={`chip chip-sm tone-${ppeStatusTone(alert.ppe_status)}`}>
                {ppeLabel(alert.missing_ppe_item)}: {ppeStatusLabel(alert.ppe_status)}
              </span>
              <span className="chip chip-sm tone-info">
                <Clock size={12} /> {alert.timestamp_label}
              </span>
            </div>
          </div>
          <button type="button" className="icon-btn modal-close" onClick={onClose} aria-label="Close incident details">
            <X size={20} />
          </button>
        </div>

        <div className="modal-body">
          <div className="modal-media">
            {alert.screenshot_url ? (
              <a href={alert.screenshot_url} target="_blank" rel="noreferrer" className="screenshot-link" title="Open full-size screenshot">
                <img src={alert.screenshot_url} alt={`Annotated incident screenshot for ${alert.alert_id}`} />
              </a>
            ) : (
              <div className="media-placeholder">
                <ImageIcon size={26} /> Screenshot not available
              </div>
            )}

            {alert.clip_url ? (
              <div className="modal-clip">
                <div className="modal-caption">
                  <Film size={14} /> Incident clip sent to VideoChat3-4B
                </div>
                <video key={alert.clip_url} controls playsInline preload="metadata" src={alert.clip_url}>
                  Clip unavailable in this browser.
                </video>
              </div>
            ) : (
              <div className="mini-empty">
                <Film size={16} /> Incident clip is not available for this alert.
              </div>
            )}

            <p className="modal-note">
              Detection is authoritative: it comes from employee pose tracking, PPE detection and SOP rules. VideoChat3-4B is supplementary.
            </p>
          </div>

          <div className="modal-details">
            <section>
              <h4>Incident fields</h4>
              <dl className="detail-grid">
                <DetailItem label="Alert ID">
                  <span className="mono">{alert.alert_id}</span>
                </DetailItem>
                <DetailItem label="Job ID">
                  <span className="mono">{alert.job_id}</span>
                </DetailItem>
                <DetailItem label="Employee">{alert.employee_tracking_id}</DetailItem>
                <DetailItem label="PPE item">{ppeLabel(alert.missing_ppe_item)}</DetailItem>
                <DetailItem label="PPE status">{ppeStatusLabel(alert.ppe_status)}</DetailItem>
                <DetailItem label="Violation category">{alert.violation_category}</DetailItem>
                <DetailItem label="SOP rule">{alert.sop_rule_code || '—'}</DetailItem>
                <DetailItem label="SOP rule violated" wide>
                  {alert.sop_rule_violated || '—'}
                </DetailItem>
                <DetailItem label="Zone">{alert.zone_name || 'Global'}</DetailItem>
                <DetailItem label="Severity">{alert.severity}</DetailItem>
                <DetailItem label="Video time">
                  <span className="mono">{alert.timestamp_label}</span> ({Number(alert.timestamp_sec).toFixed(3)} s)
                </DetailItem>
                <DetailItem label="Frame">
                  <span className="mono">#{alert.frame_number}</span>
                </DetailItem>
                <DetailItem label="Detection confidence">
                  {formatConfidence(alert.detection_confidence)}
                </DetailItem>
                <DetailItem label="Created at">{formatDateTime(alert.created_at)}</DetailItem>
              </dl>
            </section>

            <section className={`vc-section tone-${vcMeta.tone}`}>
              <h4>
                <Sparkles size={15} /> VideoChat3-4B supplementary analysis
              </h4>
              <div className="vc-meta-row">
                <span className={`chip chip-sm tone-${vcMeta.tone}`}>{vcMeta.label}</span>
                <span className="muted small">
                  <Video size={12} /> {vc.model_id || 'MCG-NJU/VideoChat3-4B'}
                  {vc.backend ? ` · backend: ${vc.backend}` : ''}
                  {vc.latency_ms !== null && vc.latency_ms !== undefined ? ` · ${(vc.latency_ms / 1000).toFixed(2)} s` : ''}
                </span>
              </div>
              {vc.analysis ? (
                <p className="vc-analysis">{vc.analysis}</p>
              ) : (
                <p className="vc-analysis muted">
                  {vc.status === 'pending'
                    ? 'Analysis is pending — the clip is being prepared and sent after the video finishes.'
                    : vc.error || vcMeta.detail}
                </p>
              )}
              {vc.analysis && vc.error && <p className="vc-error">Note: {vc.error}</p>}
              <div className="vc-foot">
                <span>Status: {vc.status || 'pending'}</span>
                {vc.verdict && <span>Verdict: {vc.verdict}</span>}
                {vc.supports_incident !== null && vc.supports_incident !== undefined && (
                  <span>Supports incident: {vc.supports_incident ? 'yes' : 'no'}</span>
                )}
                {vc.analyzed_at && <span>Analysed: {formatDateTime(vc.analyzed_at)}</span>}
              </div>
              <button type="button" className="btn btn-ghost btn-sm" onClick={reanalyze} disabled={reanalyzing}>
                {reanalyzing ? <Loader2 size={14} className="spin" /> : <RefreshCw size={14} />}
                {reanalyzing ? 'Reanalyzing…' : 'Re-run VideoChat3 analysis'}
              </button>
            </section>

            <section>
              <h4>Review workflow</h4>
              <div className="review-grid">
                <label className="field">
                  <span>Status</span>
                  <select value={reviewStatus} onChange={(event) => setReviewStatus(event.target.value)} disabled={busy}>
                    <option value="pending">Pending</option>
                    <option value="confirmed">Confirmed</option>
                    <option value="dismissed">Dismissed</option>
                  </select>
                </label>
                <label className="field">
                  <span>Notes</span>
                  <textarea
                    value={notes}
                    onChange={(event) => setNotes(event.target.value)}
                    rows={4}
                    placeholder="Reviewer notes (optional)"
                    disabled={busy}
                  />
                </label>
              </div>
              {error && <div className="inline-error" role="alert">{error}</div>}
              <div className="review-actions">
                <button type="button" className="btn btn-primary btn-sm" onClick={submitReview} disabled={busy}>
                  {busy ? <Loader2 size={14} className="spin" /> : <CheckCircle2 size={14} />}
                  Save review
                </button>
                <button type="button" className="btn btn-ghost btn-sm" onClick={onClose} disabled={busy}>
                  Close
                </button>
              </div>
            </section>

            <section>
              <h4>Tracking evidence (authoritative)</h4>
              <dl className="detail-grid evidence-grid">
                {Object.entries(details).map(([key, value]) => (
                  <DetailItem key={key} label={key}>
                    {String(value)}
                  </DetailItem>
                ))}
              </dl>
            </section>
          </div>
        </div>
      </div>
    </div>
  )
}

function DetailItem({ label, children, wide = false }) {
  return (
    <div className={`detail-item ${wide ? 'wide' : ''}`}>
      <span>{label}</span>
      <strong>{children}</strong>
    </div>
  )
}