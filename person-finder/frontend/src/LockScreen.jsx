import { useState, useEffect, useRef } from 'react'

const API = {
  status: () => fetch('/api/status').then(r => r.json()),
  setPin: (pin) => fetch('/api/set-pin', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({pin}) }).then(r => { if(!r.ok) throw Error(); return r.json(); }),
  unlock: (pin) => fetch('/api/unlock', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({pin}) }).then(r => { if(!r.ok) throw Error('Wrong PIN'); return r.json(); }),
}

export default function LockScreen({ onUnlock }) {
  const [mode, setMode] = useState('loading')
  const [pin, setPin] = useState('')
  const [confirmPin, setConfirmPin] = useState('')
  const [error, setError] = useState('')
  const [cooldown, setCooldown] = useState(0)
  const ref = useRef(null)

  useEffect(() => {
    API.status().then(d => {
      setMode(d.pin_set ? 'unlock' : 'set')
    }).catch(() => setError('Cannot connect to server'))
  }, [])

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const handler = (e) => {
      if (e.key >= '0' && e.key <= '9' && pin.length < 4) {
        setPin(p => p + e.key)
      } else if (e.key === 'Backspace') {
        setPin(p => p.slice(0, -1))
      } else if (e.key === 'Enter' && pin.length === 4) {
        submit()
      }
    }
    el.addEventListener('keydown', handler)
    return () => el.removeEventListener('keydown', handler)
  })

  useEffect(() => { setError('') }, [pin])

  function submit() {
    if (pin.length !== 4) return
    if (mode === 'set') {
      setConfirmPin(pin)
      setPin('')
      setMode('confirm')
    } else if (mode === 'confirm') {
      if (pin !== confirmPin) {
        setError('PINs do not match')
        setPin('')
        setMode('set')
      } else {
        API.setPin(pin).then(() => onUnlock()).catch(() => { setError('Failed'); setMode('set') })
      }
    } else if (mode === 'unlock') {
      if (cooldown > 0) return
      API.unlock(pin).then(() => onUnlock()).catch(() => {
        setError('Wrong PIN')
        setPin('')
        setCooldown(3)
        const iv = setInterval(() => {
          setCooldown(c => { if (c <= 1) { clearInterval(iv); return 0 } return c - 1 })
        }, 1000)
      })
    }
  }

  function keyPress(v) {
    if (pin.length >= 4) return
    setPin(p => p + v)
  }

  function backspace() {
    setPin(p => p.slice(0, -1))
  }

  const title = mode === 'set' ? 'Set a PIN' : mode === 'confirm' ? 'Confirm PIN' : 'Enter PIN'
  const subtitle = mode === 'set' ? 'Enter 4 digits' : mode === 'confirm' ? 'Enter the same 4 digits again' : cooldown > 0 ? `${cooldown} attempt${cooldown > 1 ? 's' : ''} remaining` : 'Enter 4 digits'
  const okLabel = mode === 'set' ? 'Continue' : mode === 'confirm' ? 'Confirm' : 'Unlock'

  return (
    <div id="lockScreen" ref={ref} tabIndex={0}>
      <div className="lock-card">
        <div className="lock-icon">&#128274;</div>
        <h2>{title}</h2>
        <p className="lock-sub">{subtitle}</p>
        <div className="pin-dots">
          {[0,1,2,3,4,5].map(i => (
            <div key={i} className={`pin-dot${i < pin.length ? ' filled' : ''}${error ? ' wrong' : ''}`} />
          ))}
        </div>
        <div className="pin-keypad">
          {[1,2,3,4,5,6,7,8,9].map(v => (
            <button key={v} className="pin-key" onClick={() => keyPress(String(v))}>{v}</button>
          ))}
          <button className="pin-key empty" disabled></button>
          <button className="pin-key" onClick={() => keyPress('0')}>0</button>
          <button className="pin-key back" onClick={backspace}>&#9003;</button>
        </div>
        <button
          className="pin-key ok-key"
          disabled={pin.length !== 4}
          onClick={submit}
          style={{width:'100%',maxWidth:240,margin:'0 auto 4px',height:48,borderRadius:12,display:'flex',alignItems:'center',justifyContent:'center',fontSize:'1rem',fontWeight:600}}
        >{okLabel}</button>
        <div className="pin-error">{error}</div>
      </div>
    </div>
  )
}
