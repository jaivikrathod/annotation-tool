/**
 * Right sidebar: class palette, the selected box's details, and its coordinates.
 *
 * Classes are project-defined; nothing here is hard-coded.
 */

import { useState, type ReactNode } from 'react'

import type { ClassLabel, EditableBox } from '../types'
import { boxHeight, boxWidth } from '../utils/geometry'

export interface ClassSelectorProps {
  classes: ClassLabel[]
  activeClassId: number | null
  selectedBox: EditableBox | null
  imageWidth: number
  imageHeight: number
  onActivate: (classId: number) => void
  onAddClass: (name: string) => Promise<void>
  onChangeBoxClass: (classId: number) => void
  onDeleteBox: () => void
  /** Extra sections rendered at the bottom of the sidebar (image fields). */
  children?: ReactNode
}

export function ClassSelector({
  classes,
  activeClassId,
  selectedBox,
  imageWidth,
  imageHeight,
  onActivate,
  onAddClass,
  onChangeBoxClass,
  onDeleteBox,
  children,
}: ClassSelectorProps) {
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
        <h3>Classes</h3>
        <span className="badge">{classes.length}</span>
      </div>

      {classes.length === 0 && (
        <p className="muted small">
          Add a class before drawing. The class name becomes the YOLO label.
        </p>
      )}

      <div className="class-list">
        {classes.map((classLabel, index) => (
          <button
            key={classLabel.id}
            type="button"
            className={`class-item ${classLabel.id === activeClassId ? 'active' : ''}`}
            onClick={() => onActivate(classLabel.id)}
            title={`Press ${index + 1} to select`}
          >
            <span className="class-swatch" style={{ background: classLabel.color }} />
            <span className="class-name">{classLabel.name}</span>
            <span className="muted small">{index < 9 ? index + 1 : ''}</span>
          </button>
        ))}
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

      <div className="sidebar-header">
        <h3>Selection</h3>
      </div>
      {selectedBox ? (
        <div className="selection-panel">
          <label className="field">
            <span>Class</span>
            <select
              className="input"
              value={selectedBox.classLabelId}
              onChange={(event) => onChangeBoxClass(Number(event.target.value))}
            >
              {classes.map((classLabel) => (
                <option key={classLabel.id} value={classLabel.id}>
                  {classLabel.name}
                </option>
              ))}
            </select>
          </label>

          <table className="coords">
            <tbody>
              <tr><th>x1</th><td>{selectedBox.x1.toFixed(1)}</td>
                  <th>y1</th><td>{selectedBox.y1.toFixed(1)}</td></tr>
              <tr><th>x2</th><td>{selectedBox.x2.toFixed(1)}</td>
                  <th>y2</th><td>{selectedBox.y2.toFixed(1)}</td></tr>
              <tr><th>w</th><td>{boxWidth(selectedBox).toFixed(1)}</td>
                  <th>h</th><td>{boxHeight(selectedBox).toFixed(1)}</td></tr>
            </tbody>
          </table>

          <p className="muted small">
            YOLO: {((selectedBox.x1 + selectedBox.x2) / 2 / imageWidth).toFixed(4)}{' '}
            {((selectedBox.y1 + selectedBox.y2) / 2 / imageHeight).toFixed(4)}{' '}
            {(boxWidth(selectedBox) / imageWidth).toFixed(4)}{' '}
            {(boxHeight(selectedBox) / imageHeight).toFixed(4)}
          </p>

          <button type="button" className="btn btn-danger full" onClick={onDeleteBox}>
            Delete box (Del)
          </button>
        </div>
      ) : (
        <p className="muted small">
          Select a box to see its coordinates, or pick a class and drag on the image.
        </p>
      )}
      {children}
    </aside>
  )
}
