import { Eye, ShieldAlert, ShieldCheck, Users } from 'lucide-react'
import { complianceTone, formatConfidence, ppeLabel, ppeStatusTone, ppeStatusLabel } from '../format.js'

export default function TracksPanel({ tracks, tracksJobId, activeJob }) {
  return (
    <section className="panel tracks-panel">
      <div className="panel-header">
        <div>
          <h2>
            <Users size={18} /> Video Analysis Results
          </h2>
          <p className="panel-sub">
            {tracksJobId ? `Tracked employees and PPE assessment for job ${tracksJobId}` : 'No completed video analysis yet'}
          </p>
        </div>
        <span className="count-pill">{tracks?.length || 0} employee{(tracks?.length || 0) === 1 ? '' : 's'}</span>
      </div>

      {(!tracks || tracks.length === 0) ? (
        <div className="empty-state">
          <Users size={34} />
          <strong>No employee tracks in this scope</strong>
          <p>
            {activeJob
              ? `${activeJob.status} · ${Math.round((activeJob.progress || 0) * 100)}% — tracks appear after processing completes.`
              : 'Upload and process a video to see tracked employees, PPE status and SOP compliance.'}
          </p>
        </div>
      ) : (
        <div className="tracks-grid">
          {tracks.map((track) => (
            <article key={track.employee_tracking_id} className={`track-card tone-${complianceTone(track.compliance_status)}`}>
              <div className="track-head">
                <div>
                  <strong>{track.employee_tracking_id}</strong>
                  <span className="muted small">
                    {track.first_seen_sec?.toFixed?.(1) ?? track.first_seen_sec}s – {track.last_seen_sec?.toFixed?.(1) ?? track.last_seen_sec}s · {track.frames_seen} frames
                  </span>
                </div>
                <span className={`chip chip-sm tone-${complianceTone(track.compliance_status)}`}>
                  {track.compliance_status}
                </span>
              </div>

              <div className="ppe-chip-row">
                {(track.required_ppe || []).map((item) => {
                  const status = (track.ppe_status || {})[item] || 'unable_to_determine'
                  return (
                    <span key={item} className={`ppe-chip tone-${ppeStatusTone(status)}`}>
                      {ppeLabel(item)}: {ppeStatusLabel(status)}
                    </span>
                  )
                })}
                {(!track.required_ppe || track.required_ppe.length === 0) && (
                  <span className="muted small">No SOP-required PPE for this employee</span>
                )}
              </div>

              <div className="track-meta">
                <div>
                  <span>Zones</span>
                  <strong>{(track.zones_seen || []).join(', ') || '—'}</strong>
                </div>
                <div>
                  <span>Mean confidence</span>
                  <strong>{formatConfidence(track.mean_confidence)}</strong>
                </div>
                <div>
                  <span>Violations</span>
                  <strong>{track.violation_count || 0}</strong>
                </div>
              </div>

              {track.rationale && <p className="track-rationale">{track.rationale}</p>}

              {(track.ppe_results || []).length > 0 && (
                <details className="raw-details">
                  <summary>
                    <Eye size={14} /> PPE details
                  </summary>
                  <ul className="ppe-detail-list">
                    {track.ppe_results.map((row) => (
                      <li key={row.ppe_item}>
                        <strong>{ppeLabel(row.ppe_item)}</strong>
                        <span className={`chip chip-sm tone-${ppeStatusTone(row.status)}`}>{ppeStatusLabel(row.status)}</span>
                        <span className="muted small">
                          {row.observed_frames} frames · {formatConfidence(row.confidence)} · {row.reason || 'no reason'}
                        </span>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </article>
          ))}
        </div>
      )}
    </section>
  )
}