import { useState } from 'react'

export default function SettingsModal({ onClose, toast }) {
  const [oldPin, setOldPin] = useState('')
  const [newPin, setNewPin] = useState('')

  async function changePin() {
    if (newPin.length !== 4 || !/^\d+$/.test(newPin)) {
      toast('New PIN must be 4 digits', 'error'); return
    }
    try {
      const r = await fetch('/api/change-pin', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({old_pin:oldPin, new_pin:newPin})
      })
      const d = await r.json()
      if (r.ok) { toast('PIN changed', 'success'); onClose() }
      else toast(d.error || 'Failed', 'error')
    } catch { toast('Network error', 'error') }
  }

  async function disablePin() {
    if (!confirm('Disable PIN lock? Anyone can access the gallery.')) return
    try {
      const r = await fetch('/api/disable-pin', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({pin:oldPin})
      })
      const d = await r.json()
      if (r.ok) { toast('PIN disabled', 'success'); onClose() }
      else toast(d.error || 'Wrong PIN', 'error')
    } catch { toast('Network error', 'error') }
  }

  return (
    <div className="modal-overlay open" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <h3>&#9881; Settings</h3>
        <label>Current PIN</label>
        <input type="password" maxLength={4} inputMode="numeric" pattern="[0-9]*"
          value={oldPin} onChange={e => setOldPin(e.target.value)} />
        <label>New PIN (4 digits)</label>
        <input type="password" maxLength={4} inputMode="numeric" pattern="[0-9]*"
          value={newPin} onChange={e => setNewPin(e.target.value)} />
        <div className="modal-actions">
          <button className="btn btn-ghost" onClick={disablePin}>Disable PIN</button>
          <button className="btn btn-primary" onClick={changePin}>Change</button>
          <button className="btn btn-ghost" onClick={onClose}>Cancel</button>
        </div>
      </div>
    </div>
  )
}
