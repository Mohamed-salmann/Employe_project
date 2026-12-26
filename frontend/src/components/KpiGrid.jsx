import { Bell, Clock, HelpCircle, ShieldAlert, ShieldCheck, Users } from 'lucide-react'
import { PPE_ITEMS, ppeLabel } from '../format.js'

export default function KpiGrid({ totals }) {
  if (!totals) return null
  const scopeJobs = totals.jobs_in_scope || 0
  const completed = totals.completed_jobs_in_scope || 0
  const items = totals.violations_by_item || {}

  return (
    <section className="kpi-grid" aria-label="Key metrics">
      <div className="kpi-card kpi-total">
        <div className="kpi-icon"><Users size={22} /></div>
        <div className="kpi-content">
          <div className="kpi-label">Employees tracked</div>
          <div className="kpi-value">{Number(totals.total_employees || 0).toLocaleString()}</div>
          <div className="kpi-sub">
            {completed}/{scopeJobs} video{scopeJobs === 1 ? '' : 's'} processed
          </div>
        </div>
      </div>

      <div className="kpi-card kpi-compliant">
        <div className="kpi-icon"><ShieldCheck size={22} /></div>
        <div className="kpi-content">
          <div className="kpi-label">Compliant</div>
          <div className="kpi-value">{Number(totals.compliant_employees || 0).toLocaleString()}</div>
          <div className="kpi-sub">All required PPE verified</div>
        </div>
      </div>

      <div className="kpi-card kpi-violation">
        <div className="kpi-icon"><ShieldAlert size={22} /></div>
        <div className="kpi-content">
          <div className="kpi-label">With violations</div>
          <div className="kpi-value">{Number(totals.employees_with_violations || 0).toLocaleString()}</div>
          <div className="kpi-sub">{totals.alert_count || 0} incident alert{totals.alert_count === 1 ? '' : 's'}</div>
        </div>
      </div>

      <div className="kpi-card kpi-inconclusive">
        <div className="kpi-icon"><HelpCircle size={22} /></div>
        <div className="kpi-content">
          <div className="kpi-label">Inconclusive</div>
          <div className="kpi-value">{Number(totals.inconclusive_employees || 0).toLocaleString()}</div>
          <div className="kpi-sub">Insufficient clear evidence</div>
        </div>
      </div>

      <div className="kpi-card kpi-alerts">
        <div className="kpi-icon"><Bell size={22} /></div>
        <div className="kpi-content">
          <div className="kpi-label">Pending review</div>
          <div className="kpi-value">{Number(totals.pending_review_count || 0).toLocaleString()}</div>
          <div className="kpi-sub">{totals.alert_count || 0} total alerts</div>
        </div>
      </div>

      <div className="kpi-card kpi-items">
        <div className="kpi-icon"><Clock size={22} /></div>
        <div className="kpi-content">
          <div className="kpi-label">Violations by item</div>
          <dl className="kpi-items-list">
            {PPE_ITEMS.map((item) => (
              <div key={item}>
                <dt>{ppeLabel(item).replace('Safety ', '')}</dt>
                <dd>{Number(items[item] || 0)}</dd>
              </div>
            ))}
          </dl>
          <div className="kpi-sub">
            {Number(totals.frames_processed || 0).toLocaleString()} / {Number(totals.frames_total || 0).toLocaleString()} frames
          </div>
        </div>
      </div>
    </section>
  )
}