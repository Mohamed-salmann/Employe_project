import { Download, FileVideo, Video } from 'lucide-react'
import { formatDuration } from '../format.js'

export default function ProcessedVideoPanel({ processedVideo, selectedJob, activeJob }) {
  const pending = activeJob && activeJob.status !== 'completed'
  const videoUrl = processedVideo?.url || (pending ? activeJob?.preview_url : null)
  const originalUrl = processedVideo?.original_url || activeJob?.source_url || activeJob?.preview_url

  return (
    <section className="panel video-panel">
      <div className="panel-header">
        <div>
          <h2>
            <Video size={18} /> Processed Video
          </h2>
          <p className="panel-sub">
            Annotated H.264 output: employee boxes, tracking IDs, PPE status and SOP compliance overlays.
          </p>
        </div>
        {selectedJob && (
          <span className="count-pill" title={`Job ${selectedJob.id}`}>
            {selectedJob.original_filename}
          </span>
        )}
      </div>

      {videoUrl ? (
        <>
          <div className="video-frame">
            <video key={videoUrl} controls playsInline preload="metadata" src={videoUrl}>
              Your browser cannot play this H.264 MP4.
            </video>
          </div>
          <div className="video-meta">
            <div>
              <span>Source</span>
              <strong title={processedVideo?.filename || activeJob?.original_filename}>
                {processedVideo?.filename || activeJob?.original_filename || '—'}
              </strong>
            </div>
            <div>
              <span>Job</span>
              <strong className="mono">{processedVideo?.job_id || activeJob?.id || '—'}</strong>
            </div>
            <div>
              <span>Resolution</span>
              <strong>
                {processedVideo?.width || activeJob?.width}×{processedVideo?.height || activeJob?.height}
                {processedVideo?.fps ? ` · ${Number(processedVideo.fps).toFixed(1)} fps` : ''}
              </strong>
            </div>
            <div>
              <span>Duration</span>
              <strong>{formatDuration(processedVideo?.duration_sec || activeJob?.duration_sec)}</strong>
            </div>
          </div>
          <div className="video-actions">
            <a className="btn btn-ghost btn-sm" href={videoUrl} target="_blank" rel="noreferrer">
              <Download size={14} /> Open / download
            </a>
            {originalUrl && originalUrl !== videoUrl && (
              <a className="btn btn-ghost btn-sm" href={originalUrl} target="_blank" rel="noreferrer">
                <FileVideo size={14} /> Original preview
              </a>
            )}
          </div>
        </>
      ) : (
        <div className="empty-state">
          <FileVideo size={34} />
          <strong>No processed video yet</strong>
          <p>
            Upload an MP4, AVI or MOV clip above. The annotated compliance video appears here when processing finishes
            {pending ? ` (${activeJob.status} · ${Math.round((activeJob.progress || 0) * 100)}%)` : ''}.
          </p>
        </div>
      )}
    </section>
  )
}