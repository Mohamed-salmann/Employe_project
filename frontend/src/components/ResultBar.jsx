import { sopStatusLabel, sopStatusTone } from '../format.js'

const ORDER = ['COMPLIANT', 'NON_COMPLIANT', 'NOT_VERIFIABLE', 'PENDING']

export default function ResultBar({ counts }) {
  const shown = ORDER.filter((key) => counts[key] > 0)
  return (
    <div className="result-bar" role="img" aria-label={shown.map((key) => `${sopStatusLabel(key)}: ${counts[key]}`).join(', ')}>
      {shown.map((key) => (
        <i key={key} className={`tone-${sopStatusTone(key)}`} style={{ flexGrow: counts[key] }} />
      ))}
    </div>
  )
}
