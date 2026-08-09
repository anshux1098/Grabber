import { useEffect, useState, useRef, useCallback } from 'react'

const ESC = 27
const LEFT = 37
const RIGHT = 39

export default function Lightbox({ frames, index, onClose, onPrev, onNext, onJump }) {
  const [zoomed, setZoomed] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const filmRef = useRef(null)

  const f = frames[index]

  const go = useCallback((dir) => {
    setLoaded(false)
    setZoomed(false)
    if (dir < 0) onPrev(); else onNext()
  }, [onPrev, onNext])

  useEffect(() => {
    const handler = (e) => {
      if (e.key === 'Escape') onClose()
      if (e.key === 'ArrowLeft') go(-1)
      if (e.key === 'ArrowRight') go(1)
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [go, onClose])

  // Keep active filmstrip thumb in view
  useEffect(() => {
    if (filmRef.current && f) {
      const el = filmRef.current.querySelector('.lb-thumb.active')
      if (el) el.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' })
    }
  }, [index, f])

  // Preload neighbors for instant navigation
  useEffect(() => {
    if (!frames.length) return
    const preload = [index - 1, index + 1]
    for (const i of preload) {
      if (i >= 0 && i < frames.length) {
        const img = new Image()
        img.src = frames[i].src
      }
    }
  }, [index, frames])

  if (!f || frames.length === 0) return null

  return (
    <div id="lightbox" className="open">
      <div className="lb-topbar">
        <span className="lb-counter">{index + 1} / {frames.length}</span>
        {f.video && (
          <span className="lb-folder">
            <span>&#128193;</span><span>{f.video.video_id}</span>
            <span className="lb-folder-tab">{f.video.tab === 'recycle' ? 'recycle' : ''}</span>
          </span>
        )}
      </div>

      <button className="lb-close" onClick={onClose} title="Close (Esc)">&times;</button>

      {index > 0 && (
        <button className="lb-nav lb-prev" onClick={() => go(-1)} title="Previous (&#8592;)">&#8249;</button>
      )}
      {index < frames.length - 1 && (
        <button className="lb-nav lb-next" onClick={() => go(1)} title="Next (&#8594;)">&#8250;</button>
      )}

      <div className="lb-main" onClick={() => setZoomed(z => !z)}>
        <div className="lb-img-wrap">
          <img
            key={f.src}
            src={f.src}
            alt=""
            className={zoomed ? 'zoomed' : ''}
            onLoad={() => setLoaded(true)}
            style={loaded ? {} : { opacity: 0 }}
            draggable={false}
          />
        </div>
      </div>

      <div className="lb-bottom">
        <div className="lb-filename">{f.label || f.src}</div>
        <div className="lb-filmstrip" ref={filmRef}>
          {frames.map((it, i) => (
            <div key={it.src + i} className={`lb-thumb${i === index ? ' active' : ''}`} onClick={() => onJump(i)}>
              <img src={it.thumbSrc || it.src} alt="" loading="lazy" decoding="async" />
            </div>
          ))}
        </div>
        <div className="lb-hint">
          <span>&#8592; &#8594; navigate</span>
          <span>&#8634; zoom</span>
          <span>Esc close</span>
        </div>
      </div>
    </div>
  )
}
