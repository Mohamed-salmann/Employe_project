import { Download, FileVideo, Video } from 'lucide-react'
import { formatDuration } from '../format.js'

export default function ProcessedVideoPanel({ processedVideo: latestVideo, selectedJob, activeJob: runningJob, sopJobId }) {
  // With one video selected, never show another video's output in its place.
  const processedVideo = selectedJob && latestVideo?.job_id !== selectedJob.id ? null : latestVideo
  const activeJob = selectedJob || runningJob
  const pending = activeJob && ['queued', 'processing'].includes(activeJob.status)
  const unprocessed = !processedVideo && selectedJob && !pending
  const videoUrl = processedVideo?.url || (pending ? activeJob?.preview_url : unprocessed ? selectedJob.original_video_url : null)
  const originalUrl = processedVideo?.original_url || activeJob?.source_url || activeJob?.preview_url

  return (
    <section className="panel video-panel">
      <div className="panel-header">
        <div>
          <h2>
            <Video size={18} /> Processed Video
          </h2>
          <p className="panel-sub">
            {processedVideo && processedVideo.job_id === sopJobId
              ? 'This video was compared with the SOP. PPE detection was not run on it.'
              : unprocessed
              ? `Original upload. Analysis ${selectedJob.status === 'failed' ? 'failed, so there is no annotated version' : 'has no annotated version'}.`
              : 'Each person is outlined with their tracking ID and PPE status.'}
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