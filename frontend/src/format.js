// Shared display helpers and constants for the PPE compliance dashboard.

export const PPE_ITEMS = ['mask', 'gloves', 'helmet', 'goggles']

export const PPE_LABELS = {
  mask: 'Face Mask',
  gloves: 'Safety Gloves',
  helmet: 'Safety Helmet',
  goggles: 'Safety Goggles',
}

export const PPE_COLORS = {
  mask: '#38bdf8',
  gloves: '#34d399',
  helmet: '#fbbf24',
  goggles: '#a78bfa',
}

export const PPE_STATUSES = ['detected', 'missing', 'incorrectly_worn', 'unable_to_determine']

export function ppeLabel(item) {
  return PPE_LABELS[item] || item
}

export function ppeColor(item) {
  return PPE_COLORS[item] || '#94a3b8'
}

export function ppeStatusTone(status) {
  switch (status) {
    case 'detected':
      return 'ok'
    case 'missing':
      return 'danger'
    case 'incorrectly_worn':
      return 'warn'
    case 'unable_to_determine':
      return 'muted'
    default:
      return 'muted'
  }
}

export function ppeStatusLabel(status) {
  switch (status) {
    case 'detected':
      return 'Detected'
    case 'missing':
      return 'Missing'
    case 'incorrectly_worn':
      return 'Incorrectly worn'
    case 'unable_to_determine':
      return 'Unable to determine'
    default:
      return status || 'Unknown'
  }
}

export function complianceTone(status) {
  switch (status) {
    case 'compliant':
      return 'ok'
    case 'violation':
      return 'danger'
    case 'inconclusive':
      return 'muted'
    default:
      return 'muted'
  }
}

export function sopStatusTone(status) {
  switch (status) {
    case 'COMPLIANT':
      return 'ok'
    case 'NON_COMPLIANT':
    case 'FAILED':
      return 'danger'
    case 'NOT_VERIFIABLE':
      return 'warn'
    default:
      return 'muted'
  }
}

export function sopStatusLabel(status) {
  switch (status) {
    case 'COMPLIANT':
      return 'Compliant'
    case 'NON_COMPLIANT':
      return 'Non-compliant'
    case 'NOT_VERIFIABLE':
      return 'Not verifiable'
    case 'FAILED':
      return 'Failed'
    default:
      return 'Pending'
  }
}

export function jobStatusTone(status) {
  switch (status) {
    case 'completed':
      return 'ok'
    case 'processing':
      return 'info'
    case 'queued':
      return 'muted'
    case 'failed':
      return 'danger'
    default:
      return 'muted'
  }
}

export function reviewTone(status) {
  switch (status) {
    case 'confirmed':
      return 'ok'
    case 'dismissed':
      return 'muted'
    default:
      return 'warn'
  }
}

export function statusTone(status) {
  return jobStatusTone(status)
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return ''
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function formatConfidence(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return `${Math.round(Number(value) * 100)}%`
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined) return '—'
  const total = Math.max(0, Number(seconds))
  const mins = Math.floor(total / 60)
  const secs = total - mins * 60
  if (mins > 0) return `${mins}m ${secs.toFixed(1)}s`
  return `${secs.toFixed(1)}s`
}

export function formatDateTime(iso) {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return '—'
  return date.toLocaleString([], {
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

export function formatClock(iso) {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return '—'
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

export function isRecent(iso, windowMs = 20000) {
  if (!iso) return false
  const t = new Date(iso).getTime()
  return Number.isFinite(t) && Date.now() - t < windowMs && Date.now() - t >= -2000
}

export function videoChatMeta(videochat) {
  const vc = videochat || {}
  const status = vc.status || 'pending'
  if (status === 'available') {
    switch (vc.verdict) {
      case 'supports':
        return { tone: 'ok', label: 'Supports incident', detail: 'VideoChat3 agrees with the tracking evidence' }
      case 'contradicts':
        return { tone: 'danger', label: 'Contradicts incident', detail: 'VideoChat3 disagrees (detection stays authoritative)' }
      default:
        return { tone: 'warn', label: 'Unclear', detail: 'VideoChat3 could not give a clear verdict' }
    }
  }
  if (status === 'unavailable') {
    return { tone: 'muted', label: 'Unavailable', detail: vc.error || 'VideoChat3 backend is disabled' }
  }
  if (status === 'error') {
    return { tone: 'danger', label: 'Analysis error', detail: vc.error || 'VideoChat3 request failed' }
  }
  if (status === 'mock') {
    return { tone: 'warn', label: 'Mock', detail: 'VideoChat3 mock result (not real inference)' }
  }
  return { tone: 'info', label: 'Analysis pending', detail: 'Waiting for clip + VideoChat3 result' }
}

export function backendLabel(meta) {
  const vc = meta?.videochat
  if (!vc) return { tone: 'muted', label: 'VideoChat3: …' }
  if (vc.backend === 'local') return { tone: 'ok', label: `${shortModel(vc.model_id)} on this computer` }
  if (vc.backend === 'http') {
    return vc.http_configured
      ? { tone: 'ok', label: `VideoChat3: HTTP · ${shortModel(vc.model_id)}` }
      : { tone: 'warn', label: 'VideoChat3: HTTP endpoint missing' }
  }
  return { tone: 'warn', label: vc.sop_analysis_ready ? 'VideoChat3: disabled for PPE alerts' : 'VideoChat3: model not installed' }
}

export function shortModel(modelId) {
  if (!modelId) return 'VideoChat3-4B'
  const tail = String(modelId).split('/').pop()
  return tail || 'VideoChat3-4B'
}

export function severityTone(severity) {
  return severity === 'high' ? 'high' : 'medium'
}