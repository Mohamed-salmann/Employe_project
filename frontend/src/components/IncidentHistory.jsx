import { Clock, History, ShieldAlert } from 'lucide-react'
import { formatConfidence, ppeLabel, reviewTone, videoChatMeta } from '../format.js'

export default function IncidentHistory({ alerts, jobs = [], onSelectAlert }) {
  const videoNames = Object.fromEntries(jobs.map((job) => [job.id, job.original_filename]))

  return (
    <section className="panel history-panel">
      <div className="panel-header">
        <div>
          <h2>
            <History size={18} /> Incident History
          </h2>
          <p className="panel-sub">
            Confirmed PPE violations from all videos, newest first.
          </p>
        </div>
        <span className="count-pill">{alerts.length} record{alerts.length === 1 ? '' : 's'}</span>
      </div>

      {alerts.length === 0 ? (
        <div className="empty-state compact">
          <Clock size={30} />
          <strong>No incident history yet</strong>
          <p>Confirmed PPE violations are stored with screenshots, clips and review state.</p>
        </div>
      ) : (
        <div className="table-scroll">
          <table className="history-table">
            <thead>
              <tr>
                <th>Alert</th>
                <th>Video time</th>
                <th>Employee</th>
                <th>PPE item</th>
                <th>Status</th>
                <th>Confidence</th>
                <th>Review</th>
                <th>VideoChat3</th>
                <th aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {alerts.map((alert) => {
                const vc = videoChatMeta(alert.videochat)
                return (
                  <tr
                    key={`${alert.job_id}-${alert.alert_id}`}
                    className={alert.severity === 'high' ? 'row-high' : ''}
                    onClick={() => onSelectAlert(alert)}
                  >
                    <td>
                      <div className="history-alert-cell">
                        <div className="history-thumb">
                          {alert.screenshot_url ? (
                            <img src={alert.screenshot_url} alt="" loading="lazy" />
                          ) : (
                            <ShieldAlert size={16} />
                          )}
                        </div>
                        <div>
                          <div className="mono strong">{alert.alert_id}</div>
                          <div className="muted small">{alert.sop_rule_code || '—'}</div>
                          <div className="muted small">{videoNames[alert.job_id] || alert.job_id}</div>
                        </div>
                      </div>
                    </td>
                    <td className="mono nowrap">{alert.timestamp_label}</td>
                    <td className="mono nowrap">{alert.employee_tracking_id}</td>
                    <td>{ppeLabel(alert.missing_ppe_item)}</td>
                    <td>{alert.ppe_status}</td>
                    <td className="nowrap">{formatConfidence(alert.detection_confidence)}</td>
                    <td>
                      <span className={`chip chip-sm tone-${reviewTone(alert.review_status)}`}>
                        {alert.review_status}
                      </span>
                    </td>
                    <td>
                      <span className={`chip chip-sm tone-${vc.tone}`} title={vc.detail}>
                        {vc.label}
                      </span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={(event) => {
                          event.stopPropagation()
                          onSelectAlert(alert)
                        }}
                      >
                        Details
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}