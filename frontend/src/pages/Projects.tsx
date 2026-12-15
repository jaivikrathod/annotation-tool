/**
 * Project list: create projects (from a template or a chosen task type),
 * import local image folders and whole project packages.
 */

import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import { EmptyState, ErrorBanner, ProgressBar, Spinner, StatCard } from '../components/Common'
import { api, ApiError } from '../services/api'
import type { ImportResult, Project, ProjectTemplate, SystemInfo, TaskType } from '../types'
import { TASK_HINTS, TASK_LABELS } from '../types'

const TASKS: TaskType[] = ['detect', 'segment', 'classify']

/** What a project's annotations are called, so counters read naturally. */
export function annotationNoun(task: TaskType): string {
  if (task === 'classify') return 'Labels'
  if (task === 'segment') return 'Shapes'
  return 'Boxes'
}

export function ProjectsPage() {
  const navigate = useNavigate()
  const [projects, setProjects] = useState<Project[]>([])
  const [info, setInfo] = useState<SystemInfo | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [templates, setTemplates] = useState<ProjectTemplate[]>([])
  const [templateKey, setTemplateKey] = useState<string | null>(null)
  const [task, setTask] = useState<TaskType>('detect')
  const [name, setName] = useState('')
  const [classNames, setClassNames] = useState('')
  const [creating, setCreating] = useState(false)

  const [packagePath, setPackagePath] = useState('')
  const [packageName, setPackageName] = useState('')
  const [showPackageImport, setShowPackageImport] = useState(false)
  const [importingPackage, setImportingPackage] = useState(false)

  const [importTarget, setImportTarget] = useState<Project | null>(null)
  const [importPath, setImportPath] = useState('')
  const [importing, setImporting] = useState(false)
  const [importResult, setImportResult] = useState<ImportResult | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [projectList, systemInfo, templateList] = await Promise.all([
        api.listProjects(),
        api.info(),
        api.projectTemplates(),
      ])
      setProjects(projectList)
      setInfo(systemInfo)
      setTemplates(templateList)
      setError(null)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const createProject = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!name.trim()) return
    setCreating(true)
    try {
      const created = await api.createProject({
        name: name.trim(),
        task,
        template: templateKey,
        classes: classNames
          .split(',')
          .map((value) => value.trim())
          .filter(Boolean),
      })
      setName('')
      setClassNames('')
      setTemplateKey(null)
      await load()
      navigate(`/projects/${created.id}/annotate`)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setCreating(false)
    }
  }

  const runImport = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!importTarget || !importPath.trim()) return
    setImporting(true)
    setImportResult(null)
    try {
      const result = await api.importFolder(importTarget.id, { directory: importPath.trim() })
      setImportResult(result)
      await load()
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setImporting(false)
    }
  }

  const chooseTemplate = (template: ProjectTemplate | null) => {
    setTemplateKey(template?.key ?? null)
    if (template) {
      setTask(template.task)
      setClassNames(template.classes.join(', '))
    } else {
      setClassNames('')
    }
  }

  const importPackage = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!packagePath.trim()) return
    setImportingPackage(true)
    try {
      const response = await api.importPackage({
        path: packagePath.trim(),
        name: packageName.trim() || null,
      })
      setPackagePath('')
      setPackageName('')
      setShowPackageImport(false)
      await load()
      navigate(`/projects/${response.project_id}/annotate`)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setImportingPackage(false)
    }
  }

  const selectedTemplate = templates.find((item) => item.key === templateKey) ?? null

  const removeProject = async (project: Project) => {
    const confirmed = window.confirm(
      `Delete the project "${project.name}"?\n\n` +
        'Generated datasets, models and predictions for this project will be removed.\n' +
        'Your original image files on disk are NEVER deleted.',
    )
    if (!confirmed) return
    try {
      await api.deleteProject(project.id, true)
      await load()
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    }
  }

  if (loading) return <Spinner label="Loading projects…" />

  return (
    <div className="page">
      <ErrorBanner error={error} onDismiss={() => setError(null)} />

      <section className="card">
        <h2>New project</h2>
        <p className="muted">
          A project owns its own images, classes, datasets, models and predictions. Its task type
          decides how you label and what kind of model it trains.
        </p>

        <div className="template-row" role="group" aria-label="Start from">
          <button
            type="button"
            className={templateKey === null ? 'chip active' : 'chip'}
            onClick={() => chooseTemplate(null)}
          >
            Blank
          </button>
          {templates.map((template) => (
            <button
              key={template.key}
              type="button"
              className={templateKey === template.key ? 'chip active' : 'chip'}
              title={template.description}
              onClick={() => chooseTemplate(template)}
            >
              {template.name}
            </button>
          ))}
        </div>
        {selectedTemplate && (
          <p className="muted small">
            {selectedTemplate.description}
            {selectedTemplate.attribute_schema.length > 0 &&
              ` Image fields: ${selectedTemplate.attribute_schema.map((a) => a.label).join(', ')}.`}
          </p>
        )}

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

        <form onSubmit={createProject} className="form-row">
          <label className="field grow">
            <span>Project name</span>
            <input
              className="input"
              placeholder="Fruit Detection"
              value={name}
              onChange={(event) => setName(event.target.value)}
            />
          </label>
          <label className="field grow">
            <span>Classes (comma separated, optional)</span>
            <input
              className="input"
              placeholder="apple, banana"
              value={classNames}
              onChange={(event) => setClassNames(event.target.value)}
            />
          </label>
          <button type="submit" className="btn btn-primary" disabled={!name.trim() || creating}>
            {creating ? 'Creating…' : 'Create project'}
          </button>
        </form>

        <div className="button-row package-import-toggle">
          <button
            type="button"
            className="btn btn-ghost small"
            onClick={() => setShowPackageImport((value) => !value)}
          >
            {showPackageImport ? 'Cancel package import' : 'Import a project package (.zip)…'}
          </button>
        </div>
        {showPackageImport && (
          <form onSubmit={importPackage} className="form-row">
            <label className="field grow">
              <span>Absolute path to a package exported by this app</span>
              <input
                className="input"
                placeholder="/home/you/Downloads/fruit-detection_project.zip"
                value={packagePath}
                onChange={(event) => setPackagePath(event.target.value)}
              />
            </label>
            <label className="field">
              <span>New name (optional)</span>
              <input
                className="input"
                value={packageName}
                onChange={(event) => setPackageName(event.target.value)}
              />
            </label>
            <button
              type="submit"
              className="btn btn-secondary"
              disabled={!packagePath.trim() || importingPackage}
            >
              {importingPackage ? 'Importing…' : 'Import package'}
            </button>
          </form>
        )}
      </section>

      {projects.length === 0 ? (
        <EmptyState title="No projects yet">
          <p className="muted">Create your first project above to start annotating.</p>
        </EmptyState>
      ) : (
        <section className="project-grid">
          {projects.map((project) => (
            <article key={project.id} className="card project-card">
              <header className="project-card-header">
                <div>
                  <h3>
                    {project.name}{' '}
                    <span className={`badge task-badge task-${project.task}`}>
                      {TASK_LABELS[project.task]}
                    </span>
                  </h3>
                  <p className="muted small">
                    {project.classes.map((c) => `${c.class_index}: ${c.name}`).join(' · ') ||
                      'No classes yet'}
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-ghost small"
                  onClick={() => removeProject(project)}
                >
                  Delete
                </button>
              </header>

              <div className="stat-row">
                <StatCard label="Images" value={project.stats.total_images} />
                <StatCard label="Annotated" value={project.stats.annotated_images} />
                <StatCard
                  label={annotationNoun(project.task)}
                  value={project.stats.total_annotations}
                />
                <StatCard label="Classes" value={project.stats.class_count} />
              </div>

              <ProgressBar
                percent={project.stats.completion_percent}
                label={`${project.stats.completion_percent.toFixed(1)}% annotated`}
              />

              <div className="button-row">
                <Link className="btn btn-primary" to={`/projects/${project.id}/annotate`}>
                  Annotate
                </Link>
                <Link className="btn btn-secondary" to={`/projects/${project.id}/dataset`}>
                  Dataset
                </Link>
                <Link className="btn btn-secondary" to={`/projects/${project.id}/train`}>
                  Train
                </Link>
                <Link className="btn btn-secondary" to={`/projects/${project.id}/inference`}>
                  Inference
                </Link>
                <Link className="btn btn-secondary" to={`/projects/${project.id}/settings`}>
                  Settings
                </Link>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => {
                    setImportTarget(project)
                    setImportResult(null)
                  }}
                >
                  Import folder
                </button>
              </div>

              {importTarget?.id === project.id && (
                <form onSubmit={runImport} className="import-form">
                  <label className="field">
                    <span>Absolute path to a local image folder</span>
                    <input
                      className="input"
                      placeholder="/home/you/photos/fruit"
                      value={importPath}
                      onChange={(event) => setImportPath(event.target.value)}
                      autoFocus
                    />
                  </label>
                  <p className="muted small">
                    Images are read in place and never copied or uploaded anywhere. Subfolders are
                    searched recursively.
                  </p>
                  <div className="button-row">
                    <button
                      type="submit"
                      className="btn btn-primary"
                      disabled={!importPath.trim() || importing}
                    >
                      {importing ? 'Scanning…' : 'Import'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => setImportTarget(null)}
                    >
                      Cancel
                    </button>
                  </div>
                  {importResult && (
                    <div className="banner banner-info">
                      Found {importResult.total_found} · imported {importResult.imported} ·
                      duplicates skipped {importResult.skipped_duplicates} · already present{' '}
                      {importResult.skipped_existing} · failed {importResult.failed}
                      {importResult.errors.length > 0 && (
                        <ul className="issue-list">
                          {importResult.errors.slice(0, 5).map((message) => (
                            <li key={message}>{message}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}
                </form>
              )}
            </article>
          ))}
        </section>
      )}

      {info && (
        <section className="card privacy-card">
          <h3>Privacy status</h3>
          <ul className="checklist">
            <li>✓ Images stay on this machine at their original paths</li>
            <li>✓ No external services configured ({info.privacy.external_services.length} in use)</li>
            <li>✓ Telemetry: {info.privacy.telemetry ? 'on' : 'off'}</li>
            <li>
              ✓ Compute device: {info.detected_device}
              {info.cuda_available ? ' (CUDA available)' : ' (CPU)'}
            </li>
            {info.smart_select && (
              <li>
                ✓ Smart Select AI: {info.smart_select.model_family} on{' '}
                {info.smart_select.device.toUpperCase()} ({info.smart_select.model}
                {info.smart_select.loaded ? ', loaded' : ', not loaded yet'}) — runs locally
              </li>
            )}
          </ul>
          <p className="muted small">Data root: {info.data_root}</p>
        </section>
      )}
    </div>
  )
}
