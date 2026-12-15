/**
 * The Smart Select control strip shown above the canvas while the tool is on.
 *
 * Purely presentational: every piece of state lives in `useSmartSelect` and
 * the annotation page. Class choice reuses the project's existing classes.
 */

import type { ClassLabel, SmartSelectStatus } from '../types'

export type SmartTool = 'point' | 'box' | 'brush' | 'eraser'
export type PointPolarity = 'positive' | 'negative'

const TOOLS: { id: SmartTool; label: string; key: string; title: string }[] = [
  { id: 'point', label: 'Point', key: 'V', title: 'Click the object to select it' },
  { id: 'box', label: 'Box', key: 'R', title: 'Drag a box around the object' },
  { id: 'brush', label: 'Add area', key: 'B', title: 'Paint to add pixels the model missed' },
  { id: 'eraser', label: 'Remove area', key: 'E', title: 'Paint to remove wrongly selected pixels' },
]

const HINTS: Record<SmartTool, string> = {
  point: 'Click the object. Click again to grow it; Shift- or right-click marks background.',
  box: 'Drag a box around the object — best when similar objects are close together.',
  brush: 'Paint over parts of the object the selection missed.',
  eraser: 'Paint over parts that should not be selected.',
}

export interface SmartSelectPanelProps {
  tool: SmartTool
  onToolChange: (tool: SmartTool) => void
  polarity: PointPolarity
  onPolarityChange: (polarity: PointPolarity) => void
  brushSize: number
  onBrushSizeChange: (size: number) => void
  classes: ClassLabel[]
  activeClassId: number | null
  onClassChange: (classId: number) => void
  candidates: { score: number | null; area: number }[]
  candidateIndex: number
  onSelectCandidate: (index: number) => void
  loading: boolean
  accepting: boolean
  error: string | null
  onDismissError: () => void
  canUndo: boolean
  canRedo: boolean
  onUndo: () => void
  onRedo: () => void
  canClear: boolean
  onClear: () => void
  canAccept: boolean
  onAccept: () => void
  onReject: () => void
  status: SmartSelectStatus | null
  timing: { elapsedSeconds: number; embeddingCached: boolean } | null
}

export function formatDevice(device: string): string {
  return device.toUpperCase()
}

export function SmartSelectPanel(props: SmartSelectPanelProps) {
  const {
    tool, onToolChange, polarity, onPolarityChange, brushSize, onBrushSizeChange,
    classes, activeClassId, onClassChange, candidates, candidateIndex, onSelectCandidate,
    loading, accepting, error, onDismissError, canUndo, canRedo, onUndo, onRedo,
    canClear, onClear, canAccept, onAccept, onReject, status, timing,
  } = props

  return (
    <section className="smart-panel" aria-label="Smart Select" data-testid="smart-select-panel">
      <div className="smart-panel-row">
        <strong className="smart-panel-title">✦ Smart Select</strong>

        <div className="segmented" role="group" aria-label="Smart Select tool">
          {TOOLS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={tool === item.id ? 'active' : ''}
              aria-pressed={tool === item.id}
              title={item.title}
              onClick={() => onToolChange(item.id)}
            >
              {item.label} <kbd>{item.key}</kbd>
            </button>
          ))}
        </div>

        {tool === 'point' && (
          <div className="segmented" role="group" aria-label="What a click means">
            <button
              type="button"
              className={polarity === 'positive' ? 'active' : ''}
              aria-pressed={polarity === 'positive'}
              title="Clicks mark the object"
              onClick={() => onPolarityChange('positive')}
            >
              <span className="smart-dot smart-dot-positive" aria-hidden /> Include
            </button>
            <button
              type="button"
              className={polarity === 'negative' ? 'active' : ''}
              aria-pressed={polarity === 'negative'}
              title="Clicks mark background that must not be selected"
              onClick={() => onPolarityChange('negative')}
            >
              <span className="smart-dot smart-dot-negative" aria-hidden /> Exclude
            </button>
          </div>
        )}

        {(tool === 'brush' || tool === 'eraser') && (
          <label className="smart-inline-field">
            <span className="muted small">Size</span>
            <input
              type="range"
              min={2}
              max={120}
              value={brushSize}
              aria-label="Brush size"
              onChange={(event) => onBrushSizeChange(Number(event.target.value))}
            />
            <span className="muted small">
              {brushSize}px <kbd>[</kbd> <kbd>]</kbd>
            </span>
          </label>
        )}

        <label className="smart-inline-field toolbar-right">
          <span className="muted small">Class</span>
          <select
            className="input smart-class-select"
            aria-label="Class for the selection"
            value={activeClassId ?? ''}
            onChange={(event) => onClassChange(Number(event.target.value))}
          >
            {activeClassId === null && <option value="">Pick a class…</option>}
            {classes.map((classLabel) => (
              <option key={classLabel.id} value={classLabel.id}>
                {classLabel.name}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="smart-panel-row">
        {candidates.length > 1 && (
          <div className="button-row" role="group" aria-label="Candidate masks">
            <span className="muted small">Candidates</span>
            {candidates.map((candidate, index) => (
              <button
                key={index}
                type="button"
                className={`btn small ${index === candidateIndex ? 'btn-primary' : 'btn-secondary'}`}
                aria-pressed={index === candidateIndex}
                title={`${candidate.area.toLocaleString()} px`}
                onClick={() => onSelectCandidate(index)}
              >
                {index + 1}
                {candidate.score !== null && ` · ${candidate.score.toFixed(2)}`}
              </button>
            ))}
          </div>
        )}

        <span className="smart-hint small" role="status">
          {loading ? <strong>Segmenting…</strong> : HINTS[tool]}
        </span>

        <div className="button-row toolbar-right">
          <button type="button" className="btn btn-ghost small" onClick={onUndo} disabled={!canUndo}>
            Undo
          </button>
          <button type="button" className="btn btn-ghost small" onClick={onRedo} disabled={!canRedo}>
            Redo
          </button>
          <button type="button" className="btn btn-ghost small" onClick={onClear} disabled={!canClear}>
            Clear
          </button>
          <button type="button" className="btn btn-secondary small" onClick={onReject}>
            Reject <kbd>Esc</kbd>
          </button>
          <button
            type="button"
            className="btn btn-primary small"
            onClick={onAccept}
            disabled={!canAccept || accepting}
          >
            {accepting ? 'Saving…' : 'Accept'} <kbd>Enter</kbd>
          </button>
        </div>
      </div>

      {error && (
        <div className="smart-panel-row smart-error" role="alert">
          <span className="error-text">{error}</span>
          <button type="button" className="btn btn-ghost small" onClick={onDismissError}>
            Dismiss
          </button>
        </div>
      )}

      <div className="smart-panel-meta muted small">
        {status ? (
          <>
            AI: {status.model_family} on {formatDevice(status.device)} ({status.model})
            {!status.weights_present && ' · downloads on first use'}
          </>
        ) : (
          'AI: checking model…'
        )}
        {timing &&
          ` · last result ${timing.elapsedSeconds.toFixed(2)}s${
            timing.embeddingCached ? ' (image cached)' : ' (image encoded)'
          }`}
        {' · runs locally, nothing is uploaded'}
      </div>
    </section>
  )
}
