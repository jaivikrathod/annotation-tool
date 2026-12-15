/**
 * Image-level fields defined by the project (e.g. a test result), filled in
 * for the current image. Each change is saved straight away; text and number
 * fields save when they lose focus so typing never sends a request per key.
 */

import { useEffect, useState } from 'react'

import type { AttributeDefinition, AttributeValue, AttributeValues } from '../types'

export interface ImageAttributesPanelProps {
  schema: AttributeDefinition[]
  values: AttributeValues
  /** Persist the full set of values; resolves once saved. */
  onSave: (values: AttributeValues) => Promise<void>
}

export function ImageAttributesPanel({ schema, values, onSave }: ImageAttributesPanelProps) {
  // Local drafts for free-text inputs, reset whenever the image changes.
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    setDrafts({})
  }, [values])

  if (schema.length === 0) return null

  const commit = async (key: string, value: AttributeValue | null) => {
    const next: AttributeValues = { ...values }
    if (value === null || value === '') delete next[key]
    else next[key] = value
    setSaving(true)
    try {
      await onSave(next)
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="attributes-panel" aria-label="Image fields">
      <div className="sidebar-header">
        <h3>Image fields</h3>
        {saving && <span className="muted small">Saving…</span>}
      </div>
      {schema.map((field) => {
        const value = values[field.key]
        const missing = field.required && (value === undefined || value === '')
        const id = `attr-${field.key}`
        return (
          <div key={field.key} className="field">
            <span>
              <label htmlFor={id}>{field.label}</label>
              {missing && <span className="attribute-missing"> · required</span>}
            </span>
            {field.type === 'select' && (
              <select
                id={id}
                className="input"
                value={typeof value === 'string' ? value : ''}
                onChange={(event) => void commit(field.key, event.target.value || null)}
              >
                <option value="">—</option>
                {field.options.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            )}
            {field.type === 'boolean' && (
              <label className="checkbox-field">
                <input
                  id={id}
                  type="checkbox"
                  checked={value === true}
                  onChange={(event) => void commit(field.key, event.target.checked)}
                />
                {value === true ? 'Yes' : value === false ? 'No' : 'Not set'}
              </label>
            )}
            {(field.type === 'text' || field.type === 'number') && (
              <input
                id={id}
                className="input"
                type={field.type === 'number' ? 'number' : 'text'}
                value={drafts[field.key] ?? (value === undefined ? '' : String(value))}
                onChange={(event) =>
                  setDrafts((current) => ({ ...current, [field.key]: event.target.value }))
                }
                onBlur={() => {
                  const draft = drafts[field.key]
                  if (draft === undefined || draft === String(value ?? '')) return
                  void commit(field.key, field.type === 'number' && draft !== '' ? Number(draft) : draft)
                }}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') (event.target as HTMLInputElement).blur()
                }}
              />
            )}
          </div>
        )
      })}
    </section>
  )
}
