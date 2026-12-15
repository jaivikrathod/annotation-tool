/**
 * A dependency-free SVG line chart for training metrics.
 *
 * Written by hand rather than pulling in a charting library: the app must work
 * fully offline, and this needs exactly one chart type.
 */

import type { TrainingMetrics } from '../types'

interface Series {
  key: keyof TrainingMetrics
  label: string
  color: string
}

export function TrainingChart({
  history,
  series,
  title,
  height = 180,
}: {
  history: TrainingMetrics[]
  series: Series[]
  title: string
  height?: number
}) {
  const points = history.filter((row) => row.epoch > 0)
  if (points.length < 2) {
    return (
      <div className="chart">
        <h4>{title}</h4>
        <p className="muted small">Metrics appear once the second epoch completes.</p>
      </div>
    )
  }

  const width = 520
  const padding = { top: 12, right: 12, bottom: 24, left: 40 }
  const plotWidth = width - padding.left - padding.right
  const plotHeight = height - padding.top - padding.bottom

  const values = series.flatMap((s) =>
    points.map((row) => row[s.key]).filter((v): v is number => typeof v === 'number'),
  )
  if (values.length === 0) {
    return (
      <div className="chart">
        <h4>{title}</h4>
        <p className="muted small">No data for these metrics yet.</p>
      </div>
    )
  }

  const maxEpoch = Math.max(...points.map((row) => row.epoch))
  const minValue = Math.min(...values, 0)
  const maxValue = Math.max(...values)
  const span = maxValue - minValue || 1

  const x = (epoch: number) => padding.left + (epoch / Math.max(maxEpoch, 1)) * plotWidth
  const y = (value: number) =>
    padding.top + plotHeight - ((value - minValue) / span) * plotHeight

  return (
    <div className="chart">
      <h4>{title}</h4>
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label={title}>
        <line
          x1={padding.left} y1={padding.top + plotHeight}
          x2={width - padding.right} y2={padding.top + plotHeight}
          className="chart-axis"
        />
        <line
          x1={padding.left} y1={padding.top}
          x2={padding.left} y2={padding.top + plotHeight}
          className="chart-axis"
        />
        <text x={4} y={padding.top + 8} className="chart-tick">{maxValue.toFixed(2)}</text>
        <text x={4} y={padding.top + plotHeight} className="chart-tick">{minValue.toFixed(2)}</text>
        <text x={width - padding.right - 20} y={height - 6} className="chart-tick">
          {maxEpoch}
        </text>
        <text x={padding.left} y={height - 6} className="chart-tick">epoch</text>

        {series.map((s) => {
          const path = points
            .map((row) => {
              const value = row[s.key]
              if (typeof value !== 'number') return null
              return `${x(row.epoch)},${y(value)}`
            })
            .filter(Boolean)
            .join(' ')
          return path ? (
            <polyline key={String(s.key)} points={path} className="chart-line" stroke={s.color} />
          ) : null
        })}
      </svg>
      <div className="chart-legend">
        {series.map((s) => (
          <span key={String(s.key)} className="legend-item">
            <span className="legend-swatch" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
    </div>
  )
}
