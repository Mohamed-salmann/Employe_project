import { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertTriangle, ClipboardCheck, Loader2, RefreshCw } from 'lucide-react'
import { apiGet } from './api.js'
import Header from './components/Header.jsx'
import Sidebar from './components/Sidebar.jsx'
import LatestSopResult from './components/LatestSopResult.jsx'
import KpiGrid from './components/KpiGrid.jsx'
import UploadPanel from './components/UploadPanel.jsx'
import SopCompliancePanel from './components/SopCompliancePanel.jsx'
import SopManager from './components/SopManager.jsx'
import AlertsFeed from './components/AlertsFeed.jsx'
import TracksPanel from './components/TracksPanel.jsx'
import ProcessedVideoPanel from './components/ProcessedVideoPanel.jsx'
import IncidentHistory from './components/IncidentHistory.jsx'
import VideoHistory from './components/VideoHistory.jsx'
import AlertModal from './components/AlertModal.jsx'

const POLL_MS = 2000

const VIEWS = {
  overview: { title: 'Overview', description: 'Upload a video and see every past analysis' },
  sop: { title: 'SOP Compliance', description: 'Step-by-step comparison with your SOP' },
  ppe: { title: 'PPE Monitoring', description: 'Mask, glove, helmet and goggle detection' },
  library: { title: 'SOP Library', description: 'Your SOP document and the PPE detector rules' },
}

const viewFromHash = () => {
  const key = window.location.hash.replace('#', '')
  return VIEWS[key] ? key : 'overview'
}

function dashboardUrl(scope) {
  if (!scope || scope === 'all') return '/api/dashboard'
  return `/api/dashboard?job_id=${encodeURIComponent(scope)}`
}

// Incident history always covers every video, whatever the dashboard scope is.
async function loadDashboard(scope) {
  const [data, all] = await Promise.all([
    apiGet(dashboardUrl(scope)),
    !scope || scope === 'all' ? null : apiGet('/api/alerts'),
  ])
  return { ...data, history: all ? all.alerts || [] : data.alerts || [] }
}

function newestFirst(alerts) {
  return [...(alerts || [])].sort((a, b) => {
    const timeA = new Date(a.created_at || 0).getTime()
    const timeB = new Date(b.created_at || 0).getTime()
    if (timeB !== timeA) return timeB - timeA
    return (b.id || 0) - (a.id || 0)
  })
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
  const [view, setView] = useState(viewFromHash)
  const [openJobId, setOpenJobId] = useState(null) // go to this job's results once loaded
  const [jobs, setJobs] = useState([])

  const navigate = useCallback((key) => {
    window.location.hash = key
    window.scrollTo(0, 0)
  }, [])

  useEffect(() => {
    const onHashChange = () => setView(viewFromHash())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => {
    if (!dashboard) return
    setJobs(dashboard.jobs || [])
    if (openJobId && dashboard.selected_job?.id === openJobId) {
      setOpenJobId(null)
      navigate(dashboard.sop ? 'sop' : 'ppe')
    }
  }, [dashboard, openJobId, navigate])

  useEffect(() => {
    apiGet('/api/meta')
      .then(setMeta)
      .catch((err) => setError(err.message || 'Could not load app metadata'))
  }, [])

  useEffect(() => {
    let cancelled = false
    const tick = async () => {
      try {
        const data = await loadDashboard(scope)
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
    setOpenJobId(job.id)
  }, [])

  const openResults = useCallback((jobId) => {
    setOpenJobId(jobId)
    changeScope(jobId)
  }, [changeScope])

  const refreshNow = useCallback(async () => {
    setRefreshing(true)
    try {
      const data = await loadDashboard(scope)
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

  const handleDeleted = useCallback(async (jobId) => {
    setSelectedAlertId(null)
    if (scope === jobId) changeScope('all')
    else await refreshNow()
  }, [scope, changeScope, refreshNow])

  const handleAlertUpdated = useCallback((updated) => {
    setDashboard((previous) => {
      if (!previous) return previous
      return {
        ...previous,
        alerts: (previous.alerts || []).map((alert) => (alert.id === updated.id ? updated : alert)),
        history: (previous.history || []).map((alert) => (alert.id === updated.id ? updated : alert)),
      }
    })
    setSelectedAlertId(updated.id)
  }, [])

  const sortedAlerts = useMemo(() => newestFirst(dashboard?.alerts), [dashboard])
  const history = useMemo(() => newestFirst(dashboard?.history), [dashboard])

  const selectedAlert = useMemo(
    () => (dashboard?.history || []).find((alert) => alert.id === selectedAlertId) || null,
    [dashboard, selectedAlertId],
  )

  if (!dashboard && error) {
    return (
      <div className="app boot-screen">
        <div className="boot-error" role="alert">
          <AlertTriangle size={30} />
          <h1>The dashboard could not be loaded</h1>
          <p>{error}</p>
          <p className="muted">
            Check that the backend is running: <code>python -m uvicorn main:app --port 8000</code>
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
            <RefreshCw size={15} /> Try again
          </button>
        </div>
      </div>
    )
  }

  const jobsInScope = dashboard?.totals?.jobs_in_scope || 0
  const scopeLabel = dashboard?.selected_job
    ? `${dashboard.selected_job.original_filename} · ${dashboard.selected_job.status}`
    : `All videos · ${jobsInScope} job${jobsInScope === 1 ? '' : 's'} in scope`

  const sopJob = jobs.find((job) => job.id === dashboard?.sop?.video_id)
  const pendingReview = {
    sop: (dashboard?.sop?.alerts || []).filter((alert) => alert.review_status === 'pending').length,
    ppe: dashboard?.totals?.pending_review_count || 0,
  }
  const loadingBlock = (
    <div className="loading-block" role="status">
      <Loader2 size={18} className="spin" /> {loading ? 'Loading' : 'Updating'}
    </div>
  )

  return (
    <div className="app">
      <Sidebar views={VIEWS} view={view} onNavigate={navigate} counts={pendingReview} meta={meta} updatedAt={dashboard?.generated_at} />

      <div className="content">
        <Header
          title={VIEWS[view].title}
          description={VIEWS[view].description}
          jobs={jobs}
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
              <button type="button" className="btn btn-ghost btn-xs" onClick={() => setError('')}>
                Dismiss
              </button>
            </div>
          )}

          {/* Overview and library stay mounted so uploads and half-filled forms survive navigation. */}
          <div className="view" hidden={view !== 'overview'}>
            <div className="split">
              <UploadPanel meta={meta} onUploaded={handleUploaded} />
              {dashboard ? <LatestSopResult sop={dashboard.sop} job={sopJob} onOpen={() => navigate('sop')} /> : loadingBlock}
            </div>
            <VideoHistory jobs={jobs} scope={scope} onSelect={openResults} onDeleted={handleDeleted} />
          </div>

          {view === 'sop' && (
            <div className="view">
              {!dashboard && loadingBlock}
              {dashboard?.sop && <SopCompliancePanel sop={dashboard.sop} job={sopJob} onChanged={refreshNow} />}
              {dashboard && !dashboard.sop && (
                <div className="empty-state">
                  <ClipboardCheck size={28} />
                  <strong>{dashboard.selected_job ? 'This video was not compared with an SOP' : 'No SOP analysis yet'}</strong>
                  <p>Upload a video and choose an SOP section to compare it step by step.</p>
                  <button type="button" className="btn btn-primary" onClick={() => navigate('overview')}>Upload a video</button>
                </div>
              )}
              <p className="view-note">
                VideoChat3-4B watches the video segment by segment and answers each check of the chosen SOP section. Review every alert before
                acting on it: the model can be wrong, and its confidence is not a measured accuracy. Anything it cannot see clearly is marked not verifiable.
              </p>
            </div>
          )}

          {view === 'ppe' && (
            <div className="view">
              {!dashboard && loadingBlock}
              {dashboard && (
                <>
                  <KpiGrid totals={dashboard.totals} />
                  <div className="split">
                    <ProcessedVideoPanel
                      processedVideo={dashboard.processed_video}
                      selectedJob={dashboard.selected_job}
                      activeJob={dashboard.active_job}
                      sopJobId={dashboard.sop?.video_id}
                    />
                    <TracksPanel tracks={dashboard.tracks} tracksJobId={dashboard.tracks_job_id} activeJob={dashboard.active_job} />
                  </div>
                  <AlertsFeed
                    alerts={sortedAlerts}
                    activeJob={dashboard.active_job}
                    onSelectAlert={(alert) => setSelectedAlertId(alert.id)}
                    scopeLabel={scopeLabel}
                  />
                  <IncidentHistory alerts={history} jobs={jobs} onSelectAlert={(alert) => setSelectedAlertId(alert.id)} />
                </>
              )}
              <p className="view-note">
                YOLO finds people and their PPE, ByteTrack follows each person, and the PPE detector rules decide what counts as a violation.
                Unclear items are marked as unable to determine. VideoChat3-4B only adds a comment to each alert and never changes a detection.
              </p>
            </div>
          )}

          <div className="view" hidden={view !== 'library'}>
            <SopManager onChanged={refreshNow} />
          </div>
        </main>
      </div>

      {selectedAlert && (
        <AlertModal alert={selectedAlert} onClose={() => setSelectedAlertId(null)} onUpdated={handleAlertUpdated} />
      )}
    </div>
  )
}
