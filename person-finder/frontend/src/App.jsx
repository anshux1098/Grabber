import { useState, useEffect, useCallback, useRef } from 'react'
import PhotoGrid from './PhotoGrid.jsx'
import Lightbox from './Lightbox.jsx'
import ToastContainer, { useToast } from './Toast.jsx'

export default function App() {
  const [videos, setVideos] = useState([])
  const [tab, setTab] = useState('photos')
  const [lb, setLb] = useState({ frames: [], index: -1 })
  const [connState, setConnState] = useState('connecting')
  const [selectMode, setSelectMode] = useState(false)
  const [selected, setSelected] = useState(() => new Set())
  const [query, setQuery] = useState('')
  const { toasts, toast } = useToast()
  const reloadRef = useRef(null)

  const loadVideos = useCallback(async () => {
    try {
      const r = await fetch('/api/videos')
      const d = await r.json()
      setVideos(d.videos || [])
    } catch {}
  }, [])

  // SSE
  useEffect(() => {
    let es = new EventSource('/api/events')
    es.addEventListener('message', (e) => {
      if (e.data === 'refresh') loadVideos()
      setConnState('live')
    })
    es.addEventListener('open', () => setConnState('live'))
    es.addEventListener('error', () => {
      setConnState('disconnected')
      setTimeout(() => {
        if (es) { es.close(); es = null }
        es = new EventSource('/api/events')
      }, 3000)
    })
    return () => { es.close() }
  }, [loadVideos])

  // Auto-reload when scan finishes (tab becomes visible)
  useEffect(() => {
    loadVideos()
    const handler = () => { if (!document.hidden) loadVideos() }
    document.addEventListener('visibilitychange', handler)
    return () => document.removeEventListener('visibilitychange', handler)
  }, [loadVideos])

  // Expose functions for inline onclick use
  useEffect(() => {
    reloadRef.current = loadVideos
    window.restoreAll = async (vid) => {
      try {
        const r = await fetch(`/api/restore-all/${encodeURIComponent(vid)}`, { method:'POST' })
        const d = await r.json()
        if (r.ok) { toast(`Restored ${d.restored} frames`, 'success'); loadVideos() }
        else toast(d.error || 'Failed', 'error')
      } catch { toast('Network error', 'error') }
    }
    window.clearReview = async (vid) => {
      if (!confirm(`Permanently delete all frames in the recycle bin for ${vid}?`)) return
      try {
        const r = await fetch(`/api/clear-review/${encodeURIComponent(vid)}`, { method:'POST' })
        const d = await r.json()
        if (r.ok) { toast(`Deleted ${d.deleted} frames permanently`, 'success'); loadVideos() }
        else toast(d.error || 'Failed', 'error')
      } catch { toast('Network error', 'error') }
    }
  }, [loadVideos, toast])

  // ── Build a flat list of ALL visible images for the lightbox (crosses folders) ──
  const filteredPhotos = videos.filter(v => v.frame_count > 0)
  const filteredRecycle = videos.filter(v => v.review_count > 0)
  const totalFrames = videos.reduce((s, v) => s + v.frame_count, 0)
  const totalReview = videos.reduce((s, v) => s + v.review_count, 0)
  const totalVideos = videos.filter(v => v.frame_count > 0 || v.review_count > 0).length

  const matchQuery = (s) => !query.trim() || (s || '').toLowerCase().includes(query.trim().toLowerCase())

  const allItems = (tab === 'recycle' ? filteredRecycle : filteredPhotos).flatMap(v => {
    const files = tab === 'recycle' ? (v.review_frames || []) : (v.frames || [])
    const sub = tab === 'recycle' ? `review/${v.video_id}` : v.video_id
    return files
      .filter(f => matchQuery(f))
      .map(f => ({
        src: `/frames/${v.video_id}/${tab === 'recycle' ? 'review/' : ''}${encodeURIComponent(f)}`,
        thumbSrc: `/thumbs/${sub}/${encodeURIComponent(f)}`,
        label: f,
        file: f,
        video: { video_id: v.video_id, tab },
      }))
  })

  // Bulk actions
  const groupAndCall = useCallback(async (url, confirmMsg) => {
    if (selected.size === 0) return
    if (confirmMsg && !confirm(confirmMsg)) return
    const byVideo = {}
    for (const k of selected) {
      const [vid, ...rest] = k.split('::')
      ;(byVideo[vid] = byVideo[vid] || []).push(rest.join('::'))
    }
    let total = 0
    for (const [vid, files] of Object.entries(byVideo)) {
      try {
        const r = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ video_id: vid, files }),
        })
        const d = await r.json()
        if (r.ok) total += (d.moved || d.restored || d.deleted || 0)
        else toast(d.error || 'Failed', 'error')
      } catch { toast('Network error', 'error') }
    }
    if (total > 0) toast(`${total} frame(s) updated`, 'success')
    setSelected(new Set())
    setSelectMode(false)
    loadVideos()
  }, [selected, loadVideos, toast])

  function handleSingleDelete(video, file) {
    const fromRecycle = tab === 'recycle'
    const url = fromRecycle ? '/api/delete-files' : '/api/recycle'
    ;(async () => {
      try {
        const r = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ video_id: video.video_id, files: [file] }),
        })
        const d = await r.json()
        if (r.ok) {
          toast(fromRecycle ? `Deleted ${file}` : `Moved ${file} to recycle bin`, 'success')
          loadVideos()
        } else toast(d.error || 'Failed', 'error')
      } catch { toast('Network error', 'error') }
    })()
  }

  function openLightbox(sourceTab, vid, file) {
    // Find position in the flattened list — next/prev then flow across ALL folders
    const idx = allItems.findIndex(i => i.video.video_id === vid && i.file === file)
    if (idx < 0) return
    setLb({ frames: allItems, index: idx })
  }

  function reloadAfterDelete() {
    loadVideos()
  }

  const activeVideos = tab === 'photos' ? filteredPhotos : filteredRecycle

  function selectAll() {
    const next = new Set()
    for (const v of activeVideos) {
      const fs = tab === 'photos' ? (v.frames || []) : (v.review_frames || [])
      for (const f of fs) if (matchQuery(f)) next.add(`${v.video_id}::${f}`)
    }
    setSelected(next)
  }

  function clearSelection() {
    setSelected(new Set())
  }

  function toggleSelect(key) {
    setSelected(prev => {
      const next = new Set(prev)
      if (next.has(key)) next.delete(key); else next.add(key)
      return next
    })
  }

  function exitSelect() {
    setSelectMode(false)
    setSelected(new Set())
  }

  return (
    <>
      <div id="app">
        <div className="title-bar">
          <h1>
            <span className="logo">&#128247;</span>
            <span>
              Gallery
              <div className="brand-sub">Person Finder</div>
            </span>
          </h1>
          <div className="title-actions">
            <span className="connection-status">
              <span className={`dot ${connState === 'live' ? 'online' : 'offline'}`} />
              <span>{connState === 'live' ? 'live' : connState === 'disconnected' ? 'disconnected' : 'connecting...'}</span>
            </span>
            <button
              className={`title-btn${selectMode ? ' active' : ''}`}
              onClick={() => { if (selectMode) exitSelect(); else { setSelectMode(true); setSelected(new Set()) } }}
              title="Select multiple frames"
            >
              {selectMode ? '&#10003;' : '&#9783;'}
            </button>
          </div>
        </div>

        <div className="tab-bar">
          <button className={`tab-btn${tab === 'photos' ? ' active' : ''}`} onClick={() => { setTab('photos'); exitSelect() }}>
            Photos <span className="tab-count">{totalFrames}</span>
          </button>
          <button className={`tab-btn${tab === 'recycle' ? ' active' : ''}`} onClick={() => { setTab('recycle'); exitSelect() }}>
            Recycle Bin <span className="tab-count">{totalReview}</span>
          </button>
        </div>

        <div className="stats-bar">
          <div className="stat-item">&#128249; <strong>{totalVideos}</strong> videos</div>
          <div className="stat-item">&#128247; <strong>{totalFrames}</strong> frames</div>
          <div className="stat-item">&#128267; <strong>{totalReview}</strong> in review</div>
          <span className="stat-divider" />
          {allItems.length > 0 && (
            <div className="stat-item">Showing <strong>{allItems.length}</strong> {tab === 'recycle' ? 'recycled' : 'images'}</div>
          )}
          <div className="search-box">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
            <input
              placeholder="Search filenames..."
              value={query}
              onChange={e => setQuery(e.target.value)}
            />
            {query && <button className="search-clear" onClick={() => setQuery('')} title="Clear">&times;</button>}
          </div>
        </div>

        <div className="content">
          {tab === 'photos' ? (
            <PhotoGrid videos={filteredPhotos} tab="photos" onOpenLightbox={openLightbox} onDelete={handleSingleDelete} toast={toast}
              selectMode={selectMode} selected={selected} onToggleSelect={toggleSelect} query={query} />
          ) : (
            <PhotoGrid videos={filteredRecycle} tab="recycle" onOpenLightbox={openLightbox} onDelete={handleSingleDelete} toast={toast}
              selectMode={selectMode} selected={selected} onToggleSelect={toggleSelect} query={query} />
          )}
        </div>
      </div>

      {selectMode && (
        <div className="select-bar">
          <div className="select-info">
            <strong>{selected.size}</strong> selected
            <button className="btn-sm" onClick={selectAll}>Select All</button>
            <button className="btn-sm" onClick={clearSelection}>Clear</button>
          </div>
          <div className="select-actions">
            {tab === 'photos' ? (
              <button className="btn-sm btn-warn" disabled={selected.size === 0}
                onClick={() => groupAndCall('/api/recycle', `Move ${selected.size} frame(s) to the recycle bin?`)}>
                Move to Recycle Bin
              </button>
            ) : (
              <>
                <button className="btn-sm btn-success" disabled={selected.size === 0}
                  onClick={() => groupAndCall('/api/restore-files', `Restore ${selected.size} frame(s)?`)}>
                  Restore
                </button>
                <button className="btn-sm btn-danger" disabled={selected.size === 0}
                  onClick={() => groupAndCall('/api/delete-files', `Permanently delete ${selected.size} frame(s)? This cannot be undone.`)}>
                  Delete Permanently
                </button>
              </>
            )}
            <button className="btn-sm btn-ghost" onClick={exitSelect}>Cancel</button>
          </div>
        </div>
      )}

      {lb.index >= 0 && (
        <Lightbox
          frames={lb.frames}
          index={lb.index}
          onClose={() => setLb({ frames: [], index: -1 })}
          onPrev={() => setLb(l => ({ ...l, index: Math.max(0, l.index - 1) }))}
          onNext={() => setLb(l => ({ ...l, index: Math.min(l.frames.length - 1, l.index + 1) }))}
          onJump={(i) => setLb(l => ({ ...l, index: i }))}
        />
      )}

      <ToastContainer toasts={toasts} />
    </>
  )
}
