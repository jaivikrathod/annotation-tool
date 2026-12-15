/**
 * Left sidebar: thumbnails, filenames and annotation status.
 *
 * Thumbnails are served lazily by the backend and the list is paginated, so a
 * large dataset never ships to the browser all at once.
 */

import type { ImageMeta } from '../types'
import { api } from '../services/api'

export interface ImageSidebarProps {
  images: ImageMeta[]
  total: number
  currentImageId: number | null
  filter: 'all' | 'annotated' | 'unannotated'
  search: string
  loading: boolean
  hasMore: boolean
  onSelect: (imageId: number) => void
  onFilterChange: (filter: 'all' | 'annotated' | 'unannotated') => void
  onSearchChange: (search: string) => void
  onLoadMore: () => void
  /** Shows the image's class instead of a box count (classification projects). */
  classify?: boolean
}

export function ImageSidebar({
  images,
  total,
  currentImageId,
  filter,
  search,
  loading,
  hasMore,
  onSelect,
  onFilterChange,
  onSearchChange,
  onLoadMore,
  classify = false,
}: ImageSidebarProps) {
  return (
    <aside className="sidebar sidebar-left">
      <div className="sidebar-header">
        <h3>Images</h3>
        <span className="badge">{total}</span>
      </div>

      <input
        type="search"
        className="input"
        placeholder="Filter by filename…"
        value={search}
        onChange={(event) => onSearchChange(event.target.value)}
      />

      <div className="segmented">
        {(['all', 'unannotated', 'annotated'] as const).map((option) => (
          <button
            key={option}
            type="button"
            className={filter === option ? 'active' : ''}
            onClick={() => onFilterChange(option)}
          >
            {option === 'all' ? 'All' : option === 'annotated' ? 'Done' : 'To do'}
          </button>
        ))}
      </div>

      <div className="image-list">
        {images.length === 0 && !loading && (
          <p className="muted small">No images match this filter.</p>
        )}
        {images.map((image) => (
          <button
            key={image.id}
            type="button"
            className={`image-item ${image.id === currentImageId ? 'active' : ''}`}
            onClick={() => onSelect(image.id)}
          >
            <img
              src={api.thumbnailUrl(image.id)}
              alt=""
              loading="lazy"
              width={48}
              height={48}
            />
            <span className="image-item-body">
              <span className="image-item-name" title={image.filename}>
                {image.filename}
              </span>
              <span className="muted small">
                {image.width}×{image.height}
                {classify
                  ? image.annotation_count > 0 && ' · labelled'
                  : image.annotation_count > 0 &&
                    ` · ${image.annotation_count} box${image.annotation_count > 1 ? 'es' : ''}`}
              </span>
            </span>
            <span
              className={`status-dot ${image.is_annotated ? 'done' : 'todo'}`}
              title={image.is_annotated ? 'Reviewed' : 'Not annotated'}
            />
          </button>
        ))}
        {hasMore && (
          <button type="button" className="btn btn-ghost full" onClick={onLoadMore} disabled={loading}>
            {loading ? 'Loading…' : 'Load more'}
          </button>
        )}
      </div>
    </aside>
  )
}
