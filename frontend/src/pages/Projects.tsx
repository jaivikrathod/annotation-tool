/** Project list: create projects, define classes, import local image folders. */

import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import { EmptyState, ErrorBanner, ProgressBar, Spinner, StatCard } from '../components/Common'
import { api, ApiError } from '../services/api'
import type { ImportResult, Project, SystemInfo } from '../types'

export function ProjectsPage() {
  const navigate = useNavigate()
  const [projects, setProjects] = useState<Project[]>([])
  const [info, setInfo] = useState<SystemInfo | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [name, setName] = useState('')
  const [classNames, setClassNames] = useState('')
  const [creating, setCreating] = useState(false)

  const [importTarget, setImportTarget] = useState<Project | null>(null)
  const [importPath, setImportPath] = useState('')
  const [importing, setImporting] = useState(false)
  const [importResult, setImportResult] = useState<ImportResult | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [projectList, systemInfo] = await Promise.all([api.listProjects(), api.info()])
      setProjects(projectList)
      setInfo(systemInfo)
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
        classes: classNames
          .split(',')
          .map((value) => value.trim())
          .filter(Boolean),
      })
      setName('')
      setClassNames('')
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
          A project owns its own images, classes, datasets, models and predictions.
        </p>
        <form onSubmit={createProject} className="form-row">
          <label className="field grow">
            <span>Project name</span>
            <input
              className="input"
              placeholder="Pregnancy Test Detection"
              value={name}
              onChange={(event) => setName(event.target.value)}
            />
          </label>
          <label className="field grow">
            <span>Classes (comma separated, optional)</span>
            <input
              className="input"
              placeholder="pregnancy_test_kit, test_strip"
              value={classNames}
              onChange={(event) => setClassNames(event.target.value)}
            />
          </label>
          <button type="submit" className="btn btn-primary" disabled={!name.trim() || creating}>
            {creating ? 'Creating…' : 'Create project'}
          </button>
        </form>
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
                  <h3>{project.name}</h3>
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
                <StatCard label="Boxes" value={project.stats.total_annotations} />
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
                      placeholder="/home/you/photos/pregnancy_tests"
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
