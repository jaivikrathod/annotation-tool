/** Small presentational building blocks shared across pages. */

import type { ReactNode } from 'react'

export function Spinner({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="spinner" role="status" aria-live="polite">
      <span className="spinner-dot" />
      <span className="muted small">{label}</span>
    </div>
  )
}

export function ErrorBanner({ error, onDismiss }: { error: string | null; onDismiss?: () => void }) {
  if (!error) return null
  return (
    <div className="banner banner-error" role="alert">
      <span>{error}</span>
      {onDismiss && (
        <button type="button" className="btn btn-ghost small" onClick={onDismiss}>
          Dismiss
        </button>
      )}
    </div>
  )
}

export function InfoBanner({ children }: { children: ReactNode }) {
  return <div className="banner banner-info">{children}</div>
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty-state">
      <h3>{title}</h3>
      {children}
    </div>
  )
}

export function StatCard({
  label,
  value,
  hint,
}: {
  label: string
  value: ReactNode
  hint?: string
}) {
  return (
    <div className="stat-card">
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
      {hint && <span className="muted small">{hint}</span>}
    </div>
  )
}

export function ProgressBar({ percent, label }: { percent: number; label?: string }) {
  const clamped = Math.min(Math.max(percent, 0), 100)
  return (
    <div className="progress-wrapper">
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${clamped}%` }} />
      </div>
      {label && <span className="muted small">{label}</span>}
    </div>
  )
}

export function StatusPill({ status }: { status: string }) {
  return <span className={`pill pill-${status}`}>{status}</span>
}

/** Renders the validation report from the backend. */
export function ValidationSummary({
  report,
}: {
  report: {
    ok: boolean
    summary: string[]
    issues: { level: string; message: string }[]
    error_count: number
    warning_count: number
  } | null
}) {
  if (!report) return null
  const visible = report.issues.slice(0, 50)
  return (
    <div className={`validation ${report.ok ? 'ok' : 'failed'}`}>
      <ul className="validation-summary">
        {report.summary.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      {visible.length > 0 && (
        <details>
          <summary>
            {report.issues.length} issue{report.issues.length === 1 ? '' : 's'} — expand to fix
            before training
          </summary>
          <ul className="issue-list">
            {visible.map((issue, index) => (
              <li key={index} className={`issue issue-${issue.level}`}>
                <span className="issue-level">{issue.level}</span> {issue.message}
              </li>
            ))}
          </ul>
          {report.issues.length > visible.length && (
            <p className="muted small">…and {report.issues.length - visible.length} more.</p>
          )}
        </details>
      )}
    </div>
  )
}

/** A metric readout that shows a dash rather than a fake number when unknown. */
export function Metric({ label, value }: { label: string; value: number | null | undefined }) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <span className="metric-value">
        {value === null || value === undefined ? '—' : value.toFixed(4)}
      </span>
    </div>
  )
}
