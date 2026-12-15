/**
 * Right sidebar for classification projects: one click (or a digit key)
 * gives the whole image its class.
 */

import { useState, type ReactNode } from 'react'

import type { ClassLabel } from '../types'

export interface ClassifyPanelProps {
  classes: ClassLabel[]
  currentClassId: number | null
  autoAdvance: boolean
  onAutoAdvanceChange: (value: boolean) => void
  onChoose: (classId: number) => void
  onClear: () => void
  onAddClass: (name: string) => Promise<void>
  /** Extra sections rendered under the class list (image fields). */
  children?: ReactNode
}

export function ClassifyPanel({
  classes,
  currentClassId,
  autoAdvance,
  onAutoAdvanceChange,
  onChoose,
  onClear,
  onAddClass,
  children,
}: ClassifyPanelProps) {
  const [newClass, setNewClass] = useState('')
  const [busy, setBusy] = useState(false)

  const submitNewClass = async (event: React.FormEvent) => {
    event.preventDefault()
    const name = newClass.trim()
    if (!name || busy) return
    setBusy(true)
    try {
      await onAddClass(name)
      setNewClass('')
    } finally {
      setBusy(false)
    }
  }

  return (
    <aside className="sidebar sidebar-right">
      <div className="sidebar-header">
        <h3>Image class</h3>
        <span className="badge">{classes.length}</span>
      </div>

      {classes.length === 0 && (
        <p className="muted small">Add the classes you want to sort images into.</p>
      )}

      <div className="class-picker" role="radiogroup" aria-label="Image class">
        {classes.map((label, index) => (
          <button
            key={label.id}
            type="button"
            role="radio"
            aria-checked={label.id === currentClassId}
            className={label.id === currentClassId ? 'active' : ''}
            onClick={() => onChoose(label.id)}
          >
            <span className="swatch" style={{ background: label.color }} aria-hidden="true" />
            {label.name}
            {index < 9 && <kbd>{index + 1}</kbd>}
          </button>
        ))}
      </div>

      <div className="button-row">
        <button
          type="button"
          className="btn btn-ghost small"
          onClick={onClear}
          disabled={currentClassId === null}
        >
          Clear class
        </button>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={autoAdvance}
            onChange={(event) => onAutoAdvanceChange(event.target.checked)}
          />
          Next image after choosing
        </label>
      </div>

      <form onSubmit={submitNewClass} className="inline-form">
        <input
          className="input"
          placeholder="New class name…"
          value={newClass}
          onChange={(event) => setNewClass(event.target.value)}
        />
        <button type="submit" className="btn btn-secondary" disabled={!newClass.trim() || busy}>
          Add
        </button>
      </form>

      {children}
    </aside>
  )
}
