import { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Loader2, RefreshCw } from 'lucide-react'
import { apiGet } from './api.js'
import Header from './components/Header.jsx'
import KpiGrid from './components/KpiGrid.jsx'
import UploadPanel from './components/UploadPanel.jsx'
import SopManager from './components/SopManager.jsx'
import AlertsFeed from './components/AlertsFeed.jsx'
import TracksPanel from './components/TracksPanel.jsx'
import ProcessedVideoPanel from './components/ProcessedVideoPanel.jsx'
import IncidentHistory from './components/IncidentHistory.jsx'
import AlertModal from './components/AlertModal.jsx'

const POLL_MS = 2000

function dashboardUrl(scope) {
  if (!scope || scope === 'all') return '/api/dashboard'
  return `/api/dashboard?job_id=${encodeURIComponent(scope)}`
}

export default function App() {
  const [meta, setMeta] = useState(null)
  const [scope, setScope] = useState('all')
  const [dashboard, setDashboard] = useState(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')
  const [reloadKey, setReloadKey] = useState(0)
  const [selectedAlertId, setSelectedAlertId] = useState(null)

  useEffect(() => {
    apiGet('/api/meta')
      .then(setMeta)
      .catch((err) => setError(err.message || 'Could not load app metadata'))
  }, [])

  useEffect(() => {
    let cancelled = false
    const tick = async () => {
      try {
        const data = await apiGet(dashboardUrl(scope))
        if (cancelled) return
        setDashboard(data)
        setError('')
        setLoading(false)
      } catch (err) {
        if (cancelled) return
        if (err.status === 404 && scope !== 'all') {
          setDashboard(null)
          setLoading(true)
          setScope('all')
          return
        }
        setError(err.message || 'Could not load the dashboard')
        setLoading(false)
      }
    }
    tick()
    const timer = setInterval(tick, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [scope, reloadKey])

  const changeScope = useCallback((nextScope) => {
    if (nextScope === scope) return
    setScope(nextScope)
    setDashboard(null)
    setLoading(true)
    setError('')
  }, [scope])

  const handleUploaded = useCallback((job) => {
    setDashboard(null)
    setLoading(true)
    setError('')
    setScope(job.id)
  }, [])

  const refreshNow = useCallback(async () => {
    setRefreshing(true)
    try {
      const data = await apiGet(dashboardUrl(scope))
      setDashboard(data)
      setError('')
      setLoading(false)
    } catch (err) {
      if (err.status === 404 && scope !== 'all') {
        setScope('all')
      } else {
        setError(err.message || 'Refresh failed')
      }
    } finally {
      setRefreshing(false)
    }
  }, [scope])

  const handleAlertUpdated = useCallback((updated) => {
    setDashboard((previous) => {
      if (!previous) return previous
      return {
        ...previous,
        alerts: (previous.alerts || []).map((alert) => (alert.id === updated.id ? updated : alert)),
      }
    })
    setSelectedAlertId(updated.id)
  }, [])

  const sortedAlerts = useMemo(() => {
    const alerts = dashboard?.alerts || []
    return [...alerts].sort((a, b) => {
      const timeA = new Date(a.created_at || 0).getTime()
      const timeB = new Date(b.created_at || 0).getTime()
      if (timeB !== timeA) return timeB - timeA
      return (b.id || 0) - (a.id || 0)
    })
  }, [dashboard])

  const selectedAlert = useMemo(
    () => (dashboard?.alerts || []).find((alert) => alert.id === selectedAlertId) || null,
    [dashboard, selectedAlertId],
  )

  if (!dashboard) {
    return (
      <div className="app boot-screen">
        {error ? (
          <div className="boot-error" role="alert">
            <AlertTriangle size={34} />
            <h1>AI-Based Employee PPE Compliance Monitoring</h1>
            <p>{error}</p>
            <p className="muted">
              Make sure the FastAPI backend is running: <code>uvicorn main:app --port 8000</code>
            </p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                setError('')
                setLoading(true)
                setReloadKey((key) => key + 1)
              }}
            >
              <RefreshCw size={15} /> Retry
            </button>
          </div>
        ) : (
          <div className="boot-loading">
            <Loader2 size={32} className="spin" />
            <h1>AI-Based Employee PPE Compliance Monitoring</h1>
            <p>Loading dashboard{loading ? '…' : ''}</p>
          </div>
        )}
      </div>
    )
  }

  const jobsInScope = dashboard.totals?.jobs_in_scope || 0
  const scopeLabel = dashboard.selected_job
    ? `${dashboard.selected_job.original_filename} · ${dashboard.selected_job.status}`
    : `All videos · ${jobsInScope} job${jobsInScope === 1 ? '' : 's'} in scope`

  return (
    <div className="app">
      <div className="bg-glow bg-glow-one" aria-hidden="true" />
      <div className="bg-glow bg-glow-two" aria-hidden="true" />

      <Header
        meta={meta}
        dashboard={dashboard}
        scope={scope}
        onScopeChange={changeScope}
        onRefresh={refreshNow}
        refreshing={refreshing}
      />

      <main className="app-main">
        {error && (
          <div className="error-banner" role="alert">
            <AlertTriangle size={16} />
            <span>{error}</span>
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setError('')}>
              Dismiss
            </button>
          </div>
        )}

        <KpiGrid totals={dashboard.totals} />

        <section className="setup-grid" aria-label="Video upload and SOP configuration">
          <UploadPanel meta={meta} onUploaded={handleUploaded} />
          <SopManager onChanged={refreshNow} />
        </section>

        <section className="monitor-grid" aria-label="Alerts and tracked employees">
          <AlertsFeed
            alerts={sortedAlerts}
            activeJob={dashboard.active_job}
            onSelectAlert={(alert) => setSelectedAlertId(alert.id)}
            scopeLabel={scopeLabel}
          />
          <TracksPanel tracks={dashboard.tracks} tracksJobId={dashboard.tracks_job_id} activeJob={dashboard.active_job} />
        </section>

        <section className="output-grid" aria-label="Processed video and incident history">
          <ProcessedVideoPanel
            processedVideo={dashboard.processed_video}
            selectedJob={dashboard.selected_job}
            activeJob={dashboard.active_job}
          />
          <IncidentHistory alerts={sortedAlerts} onSelectAlert={(alert) => setSelectedAlertId(alert.id)} />
        </section>

        <footer className="app-footer">
          <p>
            <strong>How PPE compliance works:</strong> YOLO pose detection finds employees and keypoints; ByteTrack assigns stable tracking IDs;
            a dedicated PPE detector finds mask, gloves, helmet and goggles; conservative quality gates mark uncertain items as unable to determine;
            configurable SOP rules evaluate each track; confirmed violations create deduplicated incident alerts with screenshots, clips and reports.
            VideoChat3-4B is supplementary and never overrides a detection or SOP decision.
          </p>
        </footer>
      </main>

      {selectedAlert && (
        <AlertModal alert={selectedAlert} onClose={() => setSelectedAlertId(null)} onUpdated={handleAlertUpdated} />
      )}
    </div>
  )
}