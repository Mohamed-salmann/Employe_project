import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, FileVideo, ShieldAlert, Upload, X } from 'lucide-react'
import { uploadVideo } from '../api.js'
import { formatBytes } from '../format.js'

const ALLOWED = ['.mp4', '.avi', '.mov']

export default function UploadPanel({ meta, onUploaded }) {
  const [file, setFile] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const inputRef = useRef(null)
  const maxMb = meta?.max_upload_mb ?? 500

  const chooseFile = (selected) => {
    setError('')
    setNotice('')
    if (!selected) return
    const dot = selected.name.lastIndexOf('.')
    const ext = dot >= 0 ? selected.name.slice(dot).toLowerCase() : ''
    if (!ALLOWED.includes(ext)) {
      setError(`Unsupported file type "${ext || 'unknown'}". Upload an MP4, AVI or MOV video.`)
      return
    }
    if (selected.size === 0) {
      setError('That file is empty.')
      return
    }
    if (selected.size > maxMb * 1024 * 1024) {
      setError(`File is ${formatBytes(selected.size)} — the upload limit is ${maxMb} MB.`)
      return
    }
    setFile(selected)
  }

  const clearFile = () => {
    setFile(null)
    setError('')
    if (inputRef.current) inputRef.current.value = ''
  }

  const submit = async (event) => {
    event.preventDefault()
    if (!file || uploading) return
    setUploading(true)
    setProgress(0)
    setError('')
    setNotice('')
    try {
      const job = await uploadVideo(file, setProgress)
      setNotice(`Queued ${job.original_filename} (job ${job.id}) — PPE analysis started.`)
      setFile(null)
      setProgress(0)
      if (inputRef.current) inputRef.current.value = ''
      onUploaded(job)
    } catch (err) {
      setError(err.message || 'Upload failed')
    } finally {
      setUploading(false)
    }
  }

  const onDrop = (event) => {
    event.preventDefault()
    setDragOver(false)
    if (uploading) return
    chooseFile(event.dataTransfer?.files?.[0])
  }

  const metaParts = meta ? [meta.supported_video_extensions?.join(' / ') || '.mp4 / .avi / .mov', `up to ${maxMb} MB`] : []

  return (
    <section className="panel upload-panel">
      <div className="panel-header">
        <div>
          <h2>
            <Upload size={18} /> Upload Employee Video
          </h2>
          <p className="panel-sub">
            {metaParts.join(' · ')}. Employee pose detection, ByteTrack tracking, PPE detection and SOP evaluation run automatically.
          </p>
        </div>
      </div>

      <form className="upload-form" onSubmit={submit}>
        <input
          ref={inputRef}
          type="file"
          accept=".mp4,.avi,.mov,video/mp4,video/x-msvideo,video/quicktime"
          className="visually-hidden"
          onChange={(event) => chooseFile(event.target.files?.[0])}
          tabIndex={-1}
        />

        {file ? (
          <div className="selected-file">
            <div className="selected-file-icon">
              <FileVideo size={22} />
            </div>
            <div className="selected-file-info">
              <strong title={file.name}>{file.name}</strong>
              <span>{formatBytes(file.size)}</span>
            </div>
            <button type="button" className="icon-btn" onClick={clearFile} disabled={uploading} aria-label="Remove selected file">
              <X size={16} />
            </button>
          </div>
        ) : (
          <div
            className={`dropzone ${dragOver ? 'drag-over' : ''}`}
            role="button"
            tabIndex={0}
            onClick={() => inputRef.current?.click()}
            onKeyDown={(event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault()
                inputRef.current?.click()
              }
            }}
            onDragOver={(event) => {
              event.preventDefault()
              setDragOver(true)
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
          >
            <div className="dropzone-icon">
              <Upload size={24} />
            </div>
            <strong>Drop an employee video here, or click to browse</strong>
            <span>MP4, AVI or MOV · the annotated compliance video appears below</span>
          </div>
        )}

        <button type="submit" className="btn btn-primary upload-btn" disabled={!file || uploading}>
          {uploading ? `Uploading ${progress}%…` : 'Upload & analyse'}
        </button>

        {uploading && (
          <div className="upload-progress">
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progress}%` }} />
            </div>
            <span className="mono">{progress}%</span>
          </div>
        )}

        {error && (
          <div className="inline-error" role="alert">
            {error}
          </div>
        )}
        {notice && (
          <div className="inline-success" role="status">
            <CheckCircle2 size={15} /> {notice}
          </div>
        )}

        <p className="footnote">
          <ShieldAlert size={14} />
          PPE detection and SOP rules are authoritative. VideoChat3-4B is supplementary and never overrides a detection or rule decision.
        </p>
      </form>
    </section>
  )
}