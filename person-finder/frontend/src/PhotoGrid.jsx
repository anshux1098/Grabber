import { useState } from 'react'

export default function PhotoGrid({ videos, tab, onOpenLightbox, onDelete, toast, selectMode, selected, onToggleSelect, query }) {
  const q = (query || '').trim().toLowerCase()
  const matches = (s) => !q || s.toLowerCase().includes(q)

  return (
    <>
      {videos.length === 0 && (
        <div className="empty-state">
          <span className="icon">&#128247;</span>
          <p>{tab === 'recycle' ? 'Recycle bin is empty.' : 'No frames found yet.'}</p>
          <div className="empty-hint">{tab === 'recycle' ? 'Deleted frames land here — restore them or delete permanently.' : 'Start a scan to collect frames here.'}</div>
        </div>
      )}
      {videos.map(v => {
        const frameList = tab === 'recycle' ? (v.review_frames || []) : (v.frames || [])
        if (q) {
          const filtered = frameList.filter(f => matches(f))
          if (filtered.length === 0) return null
          return <VideoGroup key={v.video_id} video={v} tab={tab} visible={filtered} onOpenLightbox={onOpenLightbox} onDelete={onDelete}
            selectMode={selectMode} selected={selected} onToggleSelect={onToggleSelect} />
        }
        if (frameList.length === 0) return null
        return <VideoGroup key={v.video_id} video={v} tab={tab} visible={frameList} onOpenLightbox={onOpenLightbox} onDelete={onDelete}
          selectMode={selectMode} selected={selected} onToggleSelect={onToggleSelect} />
      })}
    </>
  )
}

function VideoGroup({ video, tab, visible, onOpenLightbox, onDelete, selectMode, selected, onToggleSelect }) {
  const [open, setOpen] = useState(true)
  const selectedCount = visible.filter(f => selected.has(video.video_id + '::' + f)).length
  const isRecycle = tab === 'recycle'

  return (
    <div className="video-group">
      <div className="video-group-header" onClick={() => setOpen(o => !o)}>
        <h3>
          {isRecycle ? '&#128465;' : '&#127916;'} {video.video_id}
          <span className="vid-count">{visible.length} {isRecycle ? 'in review' : 'frames'}</span>
          {selectMode && selectedCount > 0 && <span className="vid-sel-count">{selectedCount} selected</span>}
        </h3>
        <span className={`chevron${open ? ' open' : ''}`}>&#9660;</span>
      </div>
      <div className={`video-group-body${open ? '' : ' collapsed'}`}>
        <div className="thumb-grid">
          {visible.map(f => (
            <ThumbCard key={f} video={video} file={f} tab={tab} onOpenLightbox={onOpenLightbox} onDelete={onDelete}
              selectMode={selectMode} selected={selected} onToggleSelect={onToggleSelect} />
          ))}
        </div>
        {isRecycle && !selectMode && (
          <div className="review-actions">
            <button className="btn-sm btn-success" onClick={() => window.restoreAll(video.video_id)}>Restore All</button>
            <button className="btn-sm btn-danger" onClick={() => window.clearReview(video.video_id)}>Confirm Deletion</button>
          </div>
        )}
      </div>
    </div>
  )
}

function ThumbCard({ video, file, tab, onOpenLightbox, onDelete, selectMode, selected, onToggleSelect }) {
  const key = video.video_id + '::' + file
  const isSelected = selectMode && selected.has(key)
  const distMatch = file.match(/_d([\d.]+)\./)
  const imgSrc = tab === 'recycle'
    ? `/thumbs/${video.video_id}/review/${file}`
    : `/thumbs/${video.video_id}/${file}`

  function handleClick(e) {
    if (selectMode) {
      e.stopPropagation()
      onToggleSelect(key)
      return
    }
    onOpenLightbox(tab === 'recycle' ? 'recycle' : 'photos', video.video_id, file)
  }

  return (
    <div className={`thumb-card${tab === 'recycle' ? ' review' : ''}${isSelected ? ' selected' : ''}`} onClick={handleClick}>
      <img src={imgSrc} alt={file} loading="lazy" decoding="async" />
      {selectMode && <span className={`thumb-check${isSelected ? ' checked' : ''}`}>{isSelected ? '&#10003;' : ''}</span>}
      <div className="thumb-info">
        <div className="fn">{file}</div>
        {distMatch && <div className="dist">dist: {distMatch[1]}</div>}
      </div>
      {!selectMode && <button className="thumb-del" onClick={(e) => { e.stopPropagation(); onDelete(video, file) }}>&times;</button>}
    </div>
  )
}

export { VideoGroup }
