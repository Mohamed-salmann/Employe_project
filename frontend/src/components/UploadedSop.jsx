import { useEffect, useState } from 'react'
import { FileText } from 'lucide-react'
import { apiGet } from '../api.js'

export default function UploadedSop() {
  const [sections, setSections] = useState([])
  const [active, setActive] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    apiGet('/api/sop/sections')
      .then((data) => {
        setSections(data.sections || [])
        setActive(data.sections?.[0]?.id || '')
      })
      .catch((err) =>
        setError(
          err.status === 404
            ? 'The running backend is an older version without the uploaded SOP. Restart the backend, then reload this page.'
            : err.message || 'Could not load the uploaded SOP',
        ),
      )
  }, [])

  const section = sections.find((item) => item.id === active)

  return (
    <div className="uploaded-sop">
      <h3>
        <FileText size={16} /> Uploaded SOP
      </h3>
      {error && <p className="uploaded-sop-error" role="alert">{error}</p>}
      {section && (
        <>
          <p className="panel-sub">{section.document}</p>
          <div className="uploaded-sop-tabs">
            {sections.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`btn btn-xs ${item.id === active ? 'btn-primary' : 'btn-ghost'}`}
                aria-pressed={item.id === active}
                onClick={() => setActive(item.id)}
              >
                {item.label} ({item.checks.length})
              </button>
            ))}
          </div>
          <ol className="uploaded-sop-steps">
            {section.checks.map((check) => (
              <li key={check.check_id}>
                <span className="mono">{check.step_number}</span>
                <span>{check.requirement}</span>
                <span className={`chip chip-sm tone-${check.verification === 'external' ? 'muted' : 'info'}`}>
                  {check.verification === 'external' ? 'Confirm manually' : 'Video'}
                </span>
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  )
}
