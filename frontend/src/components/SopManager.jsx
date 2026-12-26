import { useEffect, useState } from 'react'
import { CheckCircle2, Pencil, Settings2, Trash2, X } from 'lucide-react'
import { apiDelete, apiGet, apiPost, apiPut } from '../api.js'
import { PPE_ITEMS, ppeLabel } from '../format.js'
import UploadedSop from './UploadedSop.jsx'

const EMPTY_RULE = {
  code: '',
  name: '',
  description: '',
  ppe_item: 'mask',
  zone_id: '',
  enabled: true,
  severity: 'high',
}

const EMPTY_ZONE = {
  name: '',
  description: '',
  x1: 0.1,
  y1: 0.1,
  x2: 0.9,
  y2: 0.9,
}

export default function SopManager({ onChanged }) {
  const [rules, setRules] = useState([])
  const [zones, setZones] = useState([])
  const [ruleForm, setRuleForm] = useState(EMPTY_RULE)
  const [zoneForm, setZoneForm] = useState(EMPTY_ZONE)
  const [editingRuleId, setEditingRuleId] = useState(null)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)

  const load = async () => {
    try {
      const [ruleData, zoneData] = await Promise.all([apiGet('/api/sop/rules'), apiGet('/api/sop/zones')])
      setRules(ruleData.rules || [])
      setZones(zoneData.zones || [])
    } catch (err) {
      setError(err.message || 'Could not load SOP configuration')
    }
  }

  useEffect(() => {
    load()
  }, [])

  const refresh = async () => {
    await load()
    onChanged?.()
  }

  const submitRule = async (event) => {
    event.preventDefault()
    setSaving(true)
    setError('')
    const payload = {
      code: ruleForm.code.trim(),
      name: ruleForm.name.trim(),
      description: ruleForm.description.trim() || null,
      ppe_item: ruleForm.ppe_item,
      zone_id: ruleForm.zone_id === '' ? null : Number(ruleForm.zone_id),
      enabled: ruleForm.enabled,
      severity: ruleForm.severity,
    }
    try {
      if (editingRuleId) {
        await apiPut(`/api/sop/rules/${editingRuleId}`, payload)
      } else {
        await apiPost('/api/sop/rules', payload)
      }
      setRuleForm(EMPTY_RULE)
      setEditingRuleId(null)
      await refresh()
    } catch (err) {
      setError(err.message || 'Could not save SOP rule')
    } finally {
      setSaving(false)
    }
  }

  const editRule = (rule) => {
    setEditingRuleId(rule.id)
    setRuleForm({
      code: rule.code,
      name: rule.name,
      description: rule.description || '',
      ppe_item: rule.ppe_item,
      zone_id: rule.zone_id === null ? '' : String(rule.zone_id),
      enabled: rule.enabled,
      severity: rule.severity,
    })
    setError('')
  }

  const deleteRule = async (rule) => {
    if (!window.confirm(`Delete SOP rule ${rule.code}?`)) return
    setSaving(true)
    setError('')
    try {
      await apiDelete(`/api/sop/rules/${rule.id}`)
      await refresh()
    } catch (err) {
      setError(err.message || 'Could not delete SOP rule')
    } finally {
      setSaving(false)
    }
  }

  const submitZone = async (event) => {
    event.preventDefault()
    setSaving(true)
    setError('')
    const payload = {
      name: zoneForm.name.trim(),
      description: zoneForm.description.trim() || null,
      x1: Number(zoneForm.x1),
      y1: Number(zoneForm.y1),
      x2: Number(zoneForm.x2),
      y2: Number(zoneForm.y2),
    }
    try {
      await apiPost('/api/sop/zones', payload)
      setZoneForm(EMPTY_ZONE)
      await refresh()
    } catch (err) {
      setError(err.message || 'Could not create zone')
    } finally {
      setSaving(false)
    }
  }

  const deleteZone = async (zone) => {
    if (!window.confirm(`Delete zone ${zone.name}?`)) return
    setSaving(true)
    setError('')
    try {
      await apiDelete(`/api/sop/zones/${zone.id}`)
      await refresh()
    } catch (err) {
      setError(err.message || 'Could not delete zone')
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="panel sop-panel">
      <div className="panel-header">
        <div>
          <h2>
            <Settings2 size={18} /> SOP and detection rules
          </h2>
          <p className="panel-sub">The uploaded SOP used for video comparison, and the rules of the separate PPE detector.</p>
        </div>
      </div>

      {error && (
        <div className="inline-error" role="alert">
          {error}
        </div>
      )}

      <UploadedSop />

      <div className="sop-layout">
        <div className="sop-column">
          <h3>PPE detector rules</h3>
          <form className="sop-form" onSubmit={submitRule}>
            <div className="form-grid">
              <label className="field">
                <span>Code</span>
                <input value={ruleForm.code} onChange={(e) => setRuleForm({ ...ruleForm, code: e.target.value })} disabled={saving} required />
              </label>
              <label className="field">
                <span>Name</span>
                <input value={ruleForm.name} onChange={(e) => setRuleForm({ ...ruleForm, name: e.target.value })} disabled={saving} required />
              </label>
              <label className="field">
                <span>PPE item</span>
                <select value={ruleForm.ppe_item} onChange={(e) => setRuleForm({ ...ruleForm, ppe_item: e.target.value })} disabled={saving}>
                  {PPE_ITEMS.map((item) => (
                    <option key={item} value={item}>{ppeLabel(item)}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Zone</span>
                <select value={ruleForm.zone_id} onChange={(e) => setRuleForm({ ...ruleForm, zone_id: e.target.value })} disabled={saving}>
                  <option value="">Global</option>
                  {zones.map((zone) => (
                    <option key={zone.id} value={zone.id}>{zone.name}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Severity</span>
                <select value={ruleForm.severity} onChange={(e) => setRuleForm({ ...ruleForm, severity: e.target.value })} disabled={saving}>
                  <option value="high">High</option>
                  <option value="medium">Medium</option>
                  <option value="low">Low</option>
                </select>
              </label>
              <label className="field checkbox-field">
                <input
                  type="checkbox"
                  checked={ruleForm.enabled}
                  onChange={(e) => setRuleForm({ ...ruleForm, enabled: e.target.checked })}
                  disabled={saving}
                />
                <span>Enabled</span>
              </label>
            </div>
            <label className="field">
              <span>Description</span>
              <input value={ruleForm.description} onChange={(e) => setRuleForm({ ...ruleForm, description: e.target.value })} disabled={saving} />
            </label>
            <div className="form-actions">
              <button type="submit" className="btn btn-primary btn-sm" disabled={saving}>
                {saving ? 'Saving…' : editingRuleId ? 'Update rule' : 'Add rule'}
              </button>
              {editingRuleId && (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => {
                    setEditingRuleId(null)
                    setRuleForm(EMPTY_RULE)
                  }}
                  disabled={saving}
                >
                  <X size={14} /> Cancel
                </button>
              )}
            </div>
          </form>

          <ul className="sop-list">
            {rules.map((rule) => (
              <li key={rule.id} className="sop-item">
                <div>
                  <strong>{rule.code}</strong>
                  <span className="muted small">{rule.name} · {ppeLabel(rule.ppe_item)} · {rule.zone_name || 'Global'}</span>
                </div>
                <div className="sop-actions">
                  <span className={`chip chip-sm ${rule.enabled ? 'tone-ok' : 'tone-muted'}`}>
                    {rule.enabled ? 'enabled' : 'disabled'}
                  </span>
                  <button type="button" className="icon-btn" onClick={() => editRule(rule)} disabled={saving} title="Edit rule">
                    <Pencil size={14} />
                  </button>
                  <button type="button" className="icon-btn danger" onClick={() => deleteRule(rule)} disabled={saving} title="Delete rule">
                    <Trash2 size={14} />
                  </button>
                </div>
              </li>
            ))}
            {rules.length === 0 && <li className="muted small">No PPE rules yet. Without a rule, PPE detection raises no alerts.</li>}
          </ul>
        </div>

        <div className="sop-column">
          <h3>Zones</h3>
          <form className="sop-form" onSubmit={submitZone}>
            <div className="form-grid">
              <label className="field">
                <span>Name</span>
                <input value={zoneForm.name} onChange={(e) => setZoneForm({ ...zoneForm, name: e.target.value })} disabled={saving} required />
              </label>
              <label className="field">
                <span>Description</span>
                <input value={zoneForm.description} onChange={(e) => setZoneForm({ ...zoneForm, description: e.target.value })} disabled={saving} />
              </label>
              {['x1', 'y1', 'x2', 'y2'].map((key) => (
                <label key={key} className="field">
                  <span>{key.toUpperCase()} (0–1)</span>
                  <input
                    type="number"
                    min="0"
                    max="1"
                    step="0.01"
                    value={zoneForm[key]}
                    onChange={(e) => setZoneForm({ ...zoneForm, [key]: e.target.value })}
                    disabled={saving}
                  />
                </label>
              ))}
            </div>
            <button type="submit" className="btn btn-primary btn-sm" disabled={saving}>
              {saving ? 'Saving…' : 'Add zone'}
            </button>
          </form>

          <ul className="sop-list">
            {zones.map((zone) => (
              <li key={zone.id} className="sop-item">
                <div>
                  <strong>{zone.name}</strong>
                  <span className="muted small">
                    ({zone.x1.toFixed(2)}, {zone.y1.toFixed(2)}) → ({zone.x2.toFixed(2)}, {zone.y2.toFixed(2)})
                  </span>
                </div>
                <button type="button" className="icon-btn danger" onClick={() => deleteZone(zone)} disabled={saving} title="Delete zone">
                  <Trash2 size={14} />
                </button>
              </li>
            ))}
            {zones.length === 0 && <li className="muted small">No zones configured.</li>}
          </ul>
        </div>
      </div>
    </section>
  )
}