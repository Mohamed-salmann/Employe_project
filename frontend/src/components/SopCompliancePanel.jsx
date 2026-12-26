import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, ClipboardCheck, Clock, Loader2, Play } from 'lucide-react'
import { apiPatch, apiPut } from '../api.js'
import { formatConfidence, sopStatusLabel, sopStatusTone } from '../format.js'
import ResultBar from './ResultBar.jsx'

const FILTERS = ['ALL', 'NON_COMPLIANT', 'COMPLIANT', 'NOT_VERIFIABLE', 'PENDING']

function StatusChip({ status }) {
  return <span className={`chip chip-sm tone-${sopStatusTone(status)}`}>{sopStatusLabel(status)}</span>
}

function sourceLabel(result) {
  if (result.source === 'visual') return 'Verified from video'
  if (result.source === 'external') return 'Confirmed manually'
  return result.verification === 'external' ? 'Needs external confirmation' : 'Not verified'
}

function SeekButton({ item, onSeek }) {
  if (item.timestamp_sec === null || item.timestamp_sec === undefined) return <span className="muted">—</span>
  return (
    <button type="button" className="btn btn-ghost btn-xs mono" onClick={() => onSeek(item.timestamp_sec)} title="Play this moment">
      <Play size={12} /> {item.timestamp}
    </button>
  )
}

function SopAlertCard({ alert, busy, onSeek, onReview }) {
  return (
    <article className="alert-card high-confidence">
      {alert.evidence_url && (
        <div className="alert-media">
          <button type="button" className="alert-media-btn" onClick={() => onSeek(alert.timestamp_sec)} aria-label={`Play evidence at ${alert.timestamp}`}>
            <img src={alert.evidence_url} alt={`Video frame at ${alert.timestamp}`} loading="lazy" />
          </button>
        </div>
      )}
      <div className="alert-body">
        <div className="alert-top">
          <div className="alert-plate tone-danger">Violation in step {alert.step_number}</div>
          <span className={`chip chip-sm tone-${alert.review_status === 'pending' ? 'warn' : 'muted'}`}>
            {alert.review_status === 'pending' ? 'Requires review' : alert.review_status}
          </span>
        </div>
        <div className="alert-meta-grid sop-alert-meta">
          <div><span>Section</span><strong>{alert.sop_section}</strong></div>
          <div><span>Required condition</span><strong>{alert.requirement}</strong></div>
          <div><span>Violation</span><strong>{alert.reason || alert.verified_note || 'Recorded manually'}</strong></div>
          {alert.observed_activity && <div><span>Observed activity</span><strong>{alert.observed_activity}</strong></div>}
          <div><span>Model confidence</span><strong>{alert.source === 'external' ? 'Confirmed manually' : formatConfidence(alert.confidence)}</strong></div>
        </div>
        <div className="alert-actions">
          <SeekButton item={alert} onSeek={onSeek} />
          {alert.review_status === 'pending' ? (
            <>
              <button type="button" className="btn btn-secondary btn-xs" disabled={busy} onClick={() => onReview(alert, 'confirmed')}>Confirm</button>
              <button type="button" className="btn btn-ghost btn-xs" disabled={busy} onClick={() => onReview(alert, 'dismissed')}>Dismiss</button>
            </>
          ) : (
            <button type="button" className="btn btn-ghost btn-xs" disabled={busy} onClick={() => onReview(alert, 'pending')}>Reopen</button>
          )}
        </div>
      </div>
    </article>
  )
}

function StepRow({ result, busy, locked, onSeek, onVerify }) {
  const [note, setNote] = useState(result.verified_note || '')
  return (
    <details className="sop-step">
      <summary>
        <span className="sop-step-number mono">{result.step_number}</span>
        <span className="sop-step-text">{result.requirement}</span>
        <StatusChip status={result.status} />
      </summary>
      <div className="sop-step-detail">
        {result.evidence_url && <img src={result.evidence_url} alt={`Evidence at ${result.timestamp}`} loading="lazy" />}
        <div className="sop-step-info">
          {result.reason && <p>{result.reason}</p>}
          {result.observed_activity && <p className="muted">Observed: {result.observed_activity}</p>}
          <p className="muted small">
            {sourceLabel(result)}
            {result.confidence !== null && ` · model confidence ${formatConfidence(result.confidence)}`}
          </p>
          {result.external_note && <p className="muted small">{result.external_note}</p>}
          <SeekButton item={result} onSeek={onSeek} />
          <div className="sop-verify">
            <input
              value={note}
              onChange={(event) => setNote(event.target.value)}
              placeholder="Evidence, e.g. logbook entry"
              aria-label={`Evidence note for step ${result.step_number}`}
              disabled={busy || locked}
            />
            <button type="button" className="btn btn-secondary btn-xs" disabled={busy || locked} onClick={() => onVerify(result, 'COMPLIANT', note)}>Compliant</button>
            <button type="button" className="btn btn-ghost btn-xs" disabled={busy || locked} onClick={() => onVerify(result, 'NON_COMPLIANT', note)}>Not compliant</button>
            {result.source === 'external' && (
              <button type="button" className="btn btn-ghost btn-xs" disabled={busy || locked} onClick={() => onVerify(result, null, null)}>Undo</button>
            )}
          </div>
        </div>
      </div>
    </details>
  )
}

export default function SopCompliancePanel({ sop, job, onChanged }) {
  const videoRef = useRef(null)
  const [filter, setFilter] = useState('ALL')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const jobId = sop.video_id

  useEffect(() => {
    setFilter('ALL')
    setError('')
  }, [jobId])

  const running = sop.analysis_status === 'queued' || sop.analysis_status === 'processing'
  const failed = sop.analysis_status === 'failed' || job?.status === 'failed'
  const videoUrl = job?.preview_url || job?.processed_video_url || job?.source_url
  const progress = Math.round((job?.progress || 0) * 100)
  const results = filter === 'ALL' ? sop.results : sop.results.filter((result) => result.status === filter)

  const seek = (seconds) => {
    const video = videoRef.current
    if (!video) return
    video.currentTime = seconds
    video.play().catch(() => {})
    video.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }

  const send = async (request) => {
    setBusy(true)
    setError('')
    try {
      await request()
      await onChanged()
    } catch (err) {
      setError(err.message || 'Could not save the change')
    } finally {
      setBusy(false)
    }
  }

  const verify = (result, status, note) =>
    send(() => apiPut(`/api/jobs/${jobId}/sop/steps/${encodeURIComponent(result.check_id)}/verification`, { status, note: note || null }))
  const review = (alert, status) =>
    send(() => apiPatch(`/api/jobs/${jobId}/sop/alerts/${alert.id}/review`, { review_status: status, review_notes: alert.review_notes }))

  return (
    <section className="panel sop-result-panel" aria-label="SOP compliance result">
      <div className="panel-header">
        <div>
          <h2>
            <ClipboardCheck size={18} /> {sop.sop_section}
          </h2>
          <p className="panel-sub">
            {job?.original_filename}
          </p>
        </div>
        <StatusChip status={failed ? 'FAILED' : sop.overall_status} />
      </div>

      {running && !failed && (
        <div className="progress-panel" role="status">
          <div className="progress-top">
            <Loader2 size={16} className="spin" />
            <strong>{job?.stage || 'Queued'}</strong>
            <span className="spacer" />
            <span className="mono">{progress}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${progress}%` }} />
          </div>
        </div>
      )}
      {failed && (
        <div className="inline-error" role="alert">
          <AlertTriangle size={15} /> Analysis failed: {sop.error || job?.error || 'unknown error'}
        </div>
      )}
      {error && <div className="inline-error" role="alert">{error}</div>}

      <div className="sop-result-grid">
        <div className="sop-result-side">
          {videoUrl ? (
            <div className="video-frame">
              <video ref={videoRef} key={videoUrl} controls playsInline preload="metadata" src={videoUrl} />
            </div>
          ) : (
            <p className="muted small">The video preview is being prepared.</p>
          )}
          <ResultBar counts={sop.counts} />
          <p className="sop-summary">{sop.summary}</p>
          {sop.segments.length > 0 && (
            <details className="sop-activity">
              <summary>Activity seen by VideoChat3 ({sop.segments.length} segments)</summary>
              <ol>
                {sop.segments.map((segment) => (
                  <li key={segment.index}>
                    <button type="button" className="btn btn-ghost btn-xs mono" onClick={() => seek(segment.start_sec)}>
                      <Clock size={12} /> {Math.round(segment.start_sec)}–{Math.round(segment.end_sec)}s
                    </button>
                    <span>{segment.activity}</span>
                  </li>
                ))}
              </ol>
            </details>
          )}
        </div>

        <div>
          <div className="sop-filters" role="group" aria-label="Filter steps by status">
            {FILTERS.filter((key) => key === 'ALL' || sop.counts[key] > 0).map((key) => (
              <button
                key={key}
                type="button"
                aria-pressed={filter === key}
                className={`chip chip-sm tone-${key === 'ALL' ? 'info' : sopStatusTone(key)} ${filter === key ? 'selected' : ''}`}
                onClick={() => setFilter(key)}
              >
                {key === 'ALL' ? 'All steps' : sopStatusLabel(key)} {key === 'ALL' ? sop.results.length : sop.counts[key]}
              </button>
            ))}
          </div>
          <div className="sop-steps">
            {results.map((result) => (
              <StepRow
                key={`${jobId}-${result.check_id}`}
                result={result}
                busy={busy}
                locked={running}
                onSeek={seek}
                onVerify={verify}
              />
            ))}
          </div>
        </div>
      </div>

      {sop.alerts.length > 0 && (
        <>
          <h3 className="sop-alert-title">
            <AlertTriangle size={16} /> SOP violation alerts ({sop.alerts.length})
          </h3>
          <div className="alerts-grid">
            {sop.alerts.map((alert) => (
              <SopAlertCard key={alert.id} alert={alert} busy={busy} onSeek={seek} onReview={review} />
            ))}
          </div>
        </>
      )}
    </section>
  )
}
