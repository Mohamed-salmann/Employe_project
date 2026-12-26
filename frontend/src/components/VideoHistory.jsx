import { useState } from 'react'
import { FileVideo, Film, Loader2, Trash2 } from 'lucide-react'
import { apiDelete } from '../api.js'
import { formatDuration, jobStatusTone } from '../format.js'

export default function VideoHistory({ jobs = [], scope, onSelect, onDeleted }) {
  const [deletingId, setDeletingId] = useState(null)
  const [error, setError] = useState('')

  const remove = async (job) => {
    const question = `Delete "${job.original_filename}"?\n\nThe video, its results and its alerts are permanently removed. This cannot be undone.`
    if (!window.confirm(question)) return
    setDeletingId(job.id)
    setError('')
    try {
      await apiDelete(`/api/jobs/${encodeURIComponent(job.id)}`)
      await onDeleted(job.id)
    } catch (err) {
      setError(`Could not delete ${job.original_filename}: ${err.message || 'unknown error'}`)
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <section className="panel video-history" aria-label="Past videos">
      <div className="panel-header">
        <div>
          <h2>
            <Film size={18} /> Past Videos
          </h2>
          <p className="panel-sub">Every uploaded video is kept here. Select one to see its results.</p>
        </div>
        <span className="count-pill">{jobs.length} video{jobs.length === 1 ? '' : 's'}</span>
      </div>
      {error && (
        <div className="inline-error" role="alert">
          {error}
        </div>
      )}
      {jobs.length === 0 ? (
        <div className="empty-state compact">
          <Film size={30} />
          <strong>No videos yet</strong>
        </div>
      ) : (
        <div className="table-scroll">
          <table className="history-table">
            <thead>
              <tr>
                <th>Video</th>
                <th>Uploaded</th>
                <th>Length</th>
                <th>Status</th>
                <th>PPE alerts</th>
                <th aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {jobs.map((job) => (
                <tr key={job.id} className={job.id === scope ? 'row-selected' : ''} onClick={() => onSelect(job.id)}>
                  <td>
                    <div className="strong">{job.original_filename}</div>
                    <div className="muted small mono">{job.id}</div>
                  </td>
                  <td className="nowrap">{new Date(job.created_at).toLocaleString()}</td>
                  <td className="nowrap">{formatDuration(job.duration_sec)}</td>
                  <td>
                    <span className={`chip chip-sm tone-${jobStatusTone(job.status)}`} title={job.error || job.stage}>
                      {job.status}
                    </span>
                  </td>
                  <td>{job.alerts_count}</td>
                  <td className="nowrap">
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      onClick={(event) => {
                        event.stopPropagation()
                        onSelect(job.id)
                      }}
                    >
                      View results
                    </button>{' '}
                    {job.original_video_url && (
                      <a
                        className="btn btn-ghost btn-xs"
                        href={job.original_video_url}
                        target="_blank"
                        rel="noreferrer"
                        onClick={(event) => event.stopPropagation()}
                      >
                        <FileVideo size={13} /> Open video
                      </a>
                    )}{' '}
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs video-delete"
                      disabled={deletingId !== null || ['queued', 'processing'].includes(job.status)}
                      title={
                        ['queued', 'processing'].includes(job.status)
                          ? 'This video can be deleted when its analysis has finished'
                          : 'Delete this video and its results'
                      }
                      aria-label={`Delete ${job.original_filename}`}
                      onClick={(event) => {
                        event.stopPropagation()
                        remove(job)
                      }}
                    >
                      {deletingId === job.id ? <Loader2 size={13} className="spin" /> : <Trash2 size={13} />} Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
