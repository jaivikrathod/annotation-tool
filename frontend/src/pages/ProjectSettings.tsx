/**
 * Per-project settings: task type, training defaults, image fields, and
 * moving the project's labels in and out (COCO, project package).
 */

import { useCallback, useEffect, useState } from 'react'
import { useParams } from 'react-router-dom'

import { ErrorBanner, InfoBanner, Spinner } from '../components/Common'
import { api, ApiError } from '../services/api'
import type {
  AttributeDefinition,
  AttributeType,
  InterchangeResult,
  Project,
  ProjectSettings,
  TaskType,
} from '../types'
import { TASK_HINTS, TASK_LABELS } from '../types'

const TASKS: TaskType[] = ['detect', 'segment', 'classify']
const ATTRIBUTE_TYPES: { value: AttributeType; label: string }[] = [
  { value: 'select', label: 'Choice' },
  { value: 'boolean', label: 'Yes / no' },
  { value: 'text', label: 'Text' },
  { value: 'number', label: 'Number' },
]

/** An attribute row while editing; options are typed as one comma list. */
interface AttributeDraft extends Omit<AttributeDefinition, 'options'> {
  options: string
}

function toDraft(definition: AttributeDefinition): AttributeDraft {
  return { ...definition, options: definition.options.join(', ') }
}

function fromDraft(draft: AttributeDraft): AttributeDefinition {
  return {
    ...draft,
    key: draft.key.trim(),
    label: draft.label.trim(),
    options:
      draft.type === 'select'
        ? draft.options.split(',').map((value) => value.trim()).filter(Boolean)
        : [],
  }
}

export function ProjectSettingsPage() {
  const { projectId } = useParams<{ projectId: string }>()
  const id = Number(projectId)

  const [project, setProject] = useState<Project | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [task, setTask] = useState<TaskType>('detect')
  const [settings, setSettings] = useState<ProjectSettings | null>(null)
  const [attributes, setAttributes] = useState<AttributeDraft[]>([])

  const [cocoPath, setCocoPath] = useState('')
  const [cocoImages, setCocoImages] = useState('')
  const [importingCoco, setImportingCoco] = useState(false)
  const [cocoResult, setCocoResult] = useState<InterchangeResult | null>(null)

  const apply = useCallback((loaded: Project) => {
    setProject(loaded)
    setName(loaded.name)
    setDescription(loaded.description)
    setTask(loaded.task)
    setSettings(loaded.settings)
    setAttributes(loaded.attribute_schema.map(toDraft))
  }, [])

  useEffect(() => {
    api
      .getProject(id)
      .then(apply)
      .catch((cause) => setError(cause instanceof ApiError ? cause.message : String(cause)))
  }, [id, apply])

  const save = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!settings) return
    setSaving(true)
    setNotice(null)
    try {
      const updated = await api.updateProject(id, {
        name: name.trim(),
        description,
        task,
        settings,
        attribute_schema: attributes.map(fromDraft),
      })
      apply(updated)
      setNotice('Settings saved.')
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setSaving(false)
    }
  }

  const importCoco = async (event: React.FormEvent) => {
    event.preventDefault()
    setImportingCoco(true)
    setCocoResult(null)
    try {
      setCocoResult(
        await api.importCoco(id, { json_path: cocoPath.trim(), images_dir: cocoImages.trim() || null }),
      )
      apply(await api.getProject(id))
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setImportingCoco(false)
    }
  }

  const updateSetting = <K extends keyof ProjectSettings>(key: K, value: ProjectSettings[K]) =>
    setSettings((current) => (current ? { ...current, [key]: value } : current))

  const updateAttribute = (index: number, patch: Partial<AttributeDraft>) =>
    setAttributes((current) => current.map((item, i) => (i === index ? { ...item, ...patch } : item)))

  if (!project || !settings) {
    return error ? <ErrorBanner error={error} /> : <Spinner label="Loading project…" />
  }

  const splitTotal = settings.split.train + settings.split.val + settings.split.test
  const splitValid = Math.abs(splitTotal - 1) < 1e-6 && settings.split.train > 0
  const hasLabels = project.stats.total_annotations > 0

  return (
    <div className="page">
      <ErrorBanner error={error} onDismiss={() => setError(null)} />
      {notice && <InfoBanner>{notice}</InfoBanner>}

      <form onSubmit={save} className="page">
        <section className="card">
          <h2>General</h2>
          <div className="form-row">
            <label className="field grow">
              <span>Project name</span>
              <input className="input" value={name} onChange={(e) => setName(e.target.value)} />
            </label>
            <label className="field grow">
              <span>Description</span>
              <input
                className="input"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </label>
          </div>
        </section>

        <section className="card">
          <h2>Task type</h2>
          <p className="muted">
            {hasLabels
              ? 'This project has labels, so it can switch between detection and segmentation ' +
                '(boxes and outlines convert both ways) but not to or from classification.'
              : 'Nothing is labelled yet, so any task can be chosen.'}
          </p>
          <div className="task-options" role="radiogroup" aria-label="Task type">
            {TASKS.map((option) => (
              <label key={option} className={task === option ? 'task-option active' : 'task-option'}>
                <input
                  type="radio"
                  name="task"
                  value={option}
                  checked={task === option}
                  onChange={() => setTask(option)}
                />
                <span className="task-option-title">{TASK_LABELS[option]}</span>
                <span className="muted small">{TASK_HINTS[option]}</span>
              </label>
            ))}
          </div>
        </section>

        <section className="card">
          <h2>Training defaults</h2>
          <p className="muted">Pre-filled on the Dataset and Train pages; you can still change them per run.</p>
          <div className="form-row">
            <label className="field">
              <span>Model size</span>
              <select
                className="input"
                value={settings.model_size}
                onChange={(e) => updateSetting('model_size', e.target.value as ProjectSettings['model_size'])}
              >
                <option value="nano">Nano (fastest)</option>
                <option value="small">Small</option>
                <option value="medium">Medium</option>
                <option value="large">Large (most accurate)</option>
              </select>
            </label>
            <label className="field">
              <span>Image size (px)</span>
              <input
                className="input"
                type="number"
                min={64}
                max={4096}
                step={32}
                value={settings.imgsz ?? ''}
                onChange={(e) => updateSetting('imgsz', e.target.value ? Number(e.target.value) : null)}
              />
            </label>
            <label className="field">
              <span>Epochs</span>
              <input
                className="input"
                type="number"
                min={1}
                value={settings.epochs}
                onChange={(e) => updateSetting('epochs', Number(e.target.value))}
              />
            </label>
            {(['train', 'val', 'test'] as const).map((split) => (
              <label key={split} className="field">
                <span>{split} split</span>
                <input
                  className="input"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={settings.split[split]}
                  onChange={(e) =>
                    updateSetting('split', { ...settings.split, [split]: Number(e.target.value) })
                  }
                />
              </label>
            ))}
          </div>
          {!splitValid && (
            <p className="attribute-missing">
              Splits must add up to 1.0 with a non-zero train split (now {splitTotal.toFixed(2)}).
            </p>
          )}
        </section>

        <section className="card">
          <h2>Image fields</h2>
          <p className="muted">
            Questions answered once per image, next to the labels — for example a test result or
            a quality flag. They are exported with every dataset as <code>attributes.csv</code>.
          </p>
          <div className="attribute-editor">
            {attributes.map((attribute, index) => (
              <div key={index} className="attribute-row">
                <label className="field">
                  <span>Key</span>
                  <input
                    className="input"
                    value={attribute.key}
                    placeholder="result"
                    onChange={(e) => updateAttribute(index, { key: e.target.value })}
                  />
                </label>
                <label className="field">
                  <span>Label</span>
                  <input
                    className="input"
                    value={attribute.label}
                    placeholder="Test result"
                    onChange={(e) => updateAttribute(index, { label: e.target.value })}
                  />
                </label>
                <label className="field">
                  <span>Type</span>
                  <select
                    className="input"
                    value={attribute.type}
                    onChange={(e) => updateAttribute(index, { type: e.target.value as AttributeType })}
                  >
                    {ATTRIBUTE_TYPES.map((type) => (
                      <option key={type.value} value={type.value}>
                        {type.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  <span>Choices (comma separated)</span>
                  <input
                    className="input"
                    value={attribute.options}
                    disabled={attribute.type !== 'select'}
                    placeholder={attribute.type === 'select' ? 'positive, negative' : '—'}
                    onChange={(e) => updateAttribute(index, { options: e.target.value })}
                  />
                </label>
                <label className="checkbox-field">
                  <input
                    type="checkbox"
                    checked={attribute.required}
                    onChange={(e) => updateAttribute(index, { required: e.target.checked })}
                  />
                  Required
                </label>
                <button
                  type="button"
                  className="btn btn-ghost small"
                  onClick={() => setAttributes((current) => current.filter((_, i) => i !== index))}
                >
                  Remove
                </button>
              </div>
            ))}
            <div className="button-row">
              <button
                type="button"
                className="btn btn-secondary small"
                onClick={() =>
                  setAttributes((current) => [
                    ...current,
                    { key: '', label: '', type: 'select', options: '', required: false },
                  ])
                }
              >
                + Add field
              </button>
            </div>
            <p className="muted small">
              Removing a field hides it everywhere; values already entered are kept and come back
              if a field with the same key is added again.
            </p>
          </div>
        </section>

        <div className="button-row">
          <button type="submit" className="btn btn-primary" disabled={saving || !splitValid || !name.trim()}>
            {saving ? 'Saving…' : 'Save settings'}
          </button>
        </div>
      </form>

      <section className="card">
        <h2>Export</h2>
        <p className="muted">Files are written inside this app's data folder and downloaded from it. Nothing is uploaded.</p>
        <div className="button-row">
          <a className="btn btn-secondary" href={api.exportPackageUrl(id, true)}>
            Project package (.zip, with images)
          </a>
          <a className="btn btn-secondary" href={api.exportPackageUrl(id, false)}>
            Project package (labels only)
          </a>
          {project.task !== 'classify' ? (
            <a className="btn btn-secondary" href={api.exportCocoUrl(id)}>
              COCO JSON
            </a>
          ) : (
            <span className="muted small">
              COCO is for boxes and outlines; export classification datasets from the Dataset page.
            </span>
          )}
        </div>
      </section>

      {project.task !== 'classify' && (
        <section className="card">
          <h2>Import COCO annotations</h2>
          <form onSubmit={importCoco} className="form-row">
            <label className="field grow">
              <span>Absolute path to the COCO JSON file</span>
              <input
                className="input"
                placeholder="/home/you/labels/instances.json"
                value={cocoPath}
                onChange={(e) => setCocoPath(e.target.value)}
              />
            </label>
            <label className="field grow">
              <span>Image folder (optional, defaults to the JSON's folder)</span>
              <input
                className="input"
                value={cocoImages}
                onChange={(e) => setCocoImages(e.target.value)}
              />
            </label>
            <button type="submit" className="btn btn-secondary" disabled={!cocoPath.trim() || importingCoco}>
              {importingCoco ? 'Importing…' : 'Import'}
            </button>
          </form>
          {cocoResult && (
            <div className="banner banner-info">
              Imported {cocoResult.imported_images} images and {cocoResult.imported_annotations}{' '}
              annotations · skipped {cocoResult.skipped}
              {cocoResult.created_classes.length > 0 &&
                ` · new classes: ${cocoResult.created_classes.join(', ')}`}
              {cocoResult.errors.length > 0 && (
                <ul className="issue-list">
                  {cocoResult.errors.slice(0, 5).map((message) => (
                    <li key={message}>{message}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </section>
      )}
    </div>
  )
}
