import { ArrowRight, ClipboardCheck } from 'lucide-react'
import { sopStatusLabel, sopStatusTone } from '../format.js'
import ResultBar from './ResultBar.jsx'

export default function LatestSopResult({ sop, job, onOpen }) {
  const failed = sop?.analysis_status === 'failed' || job?.status === 'failed'
  const running = !failed && ['queued', 'processing'].includes(sop?.analysis_status)
  const image = sop?.alerts.find((alert) => alert.evidence_url)?.evidence_url || sop?.results.find((item) => item.evidence_url)?.evidence_url
  const status = failed ? 'FAILED' : sop?.overall_status

  return (
    <section className="panel" aria-label="Latest SOP result">
      <div className="panel-header">
        <div>
          <h2>Latest SOP result</h2>
          <p className="panel-sub">{sop ? `${job?.original_filename || ''}, ${sop.sop_section}` : 'From your most recent SOP video'}</p>
        </div>
        {sop && <span className={`chip tone-${sopStatusTone(status)}`}>{sopStatusLabel(status)}</span>}
      </div>
      {sop ? (
        <div className="latest-sop">
          {image && <img src={image} alt="Frame from the analysed video" />}
          <div className="latest-counts">
            <div><strong>{sop.counts.COMPLIANT}</strong><span>Compliant</span></div>
            <div><strong className={sop.counts.NON_COMPLIANT ? 'bad' : ''}>{sop.counts.NON_COMPLIANT}</strong><span>Violations</span></div>
            <div><strong>{sop.counts.NOT_VERIFIABLE + sop.counts.PENDING}</strong><span>{running ? 'Pending' : 'Not verifiable'}</span></div>
          </div>
          <ResultBar counts={sop.counts} />
          <button type="button" className="btn btn-ghost" onClick={onOpen}>
            {running ? `${job?.stage || 'Analysing'}, view progress` : 'View all steps'} <ArrowRight size={15} />
          </button>
        </div>
      ) : (
        <div className="empty-state">
          <ClipboardCheck size={28} />
          <strong>No SOP analysis yet</strong>
          <p>Upload a video and choose the SOP section it shows. The result appears here.</p>
        </div>
      )}
    </section>
  )
}
