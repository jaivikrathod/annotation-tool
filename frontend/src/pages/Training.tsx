/**
 * Training page: configure a run, watch real metrics live, evaluate the result.
 *
 * Every number shown here is read from the Ultralytics results CSV or the
 * validator — nothing is simulated. Which numbers are shown depends on the
 * project's task: mAP for detection, box and mask mAP for segmentation,
 * top-1/top-5 accuracy for classification.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'

import { ErrorBanner, Metric, ProgressBar, Spinner, StatusPill } from '../components/Common'
import { TrainingChart } from '../components/TrainingChart'
import { api, ApiError } from '../services/api'
import type {
  Dataset,
  DeviceInfo,
  DifficultExample,
  EvaluationResult,
  ModelOption,
  Project,
  TaskType,
  TrainingRun,
  TrainingStatus,
} from '../types'

const POLL_INTERVAL = 3000

/** The single number that best summarises a run of each task. */
const HEADLINE: Record<TaskType, { key: string; label: string }> = {
  detect: { key: 'map50', label: 'mAP50' },
  segment: { key: 'mask_map50', label: 'Mask mAP50' },
  classify: { key: 'top1', label: 'Top-1 acc.' },
}

function headlineValue(task: TaskType, metrics: Record<string, unknown> | undefined) {
  const value = metrics?.[HEADLINE[task].key]
  return typeof value === 'number' ? value : null
}

export function TrainingPage() {
  const { projectId } = useParams<{ projectId: string }>()
  const id = Number(projectId)

  const [project, setProject] = useState<Project | null>(null)
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [runs, setRuns] = useState<TrainingRun[]>([])
  const [devices, setDevices] = useState<DeviceInfo | null>(null)
  const [modelOptions, setModelOptions] = useState<ModelOption[]>([])
  const [status, setStatus] = useState<TrainingStatus | null>(null)
  const [watchedRunId, setWatchedRunId] = useState<string | null>(null)
  const [evaluation, setEvaluation] = useState<EvaluationResult | null>(null)
  const [difficult, setDifficult] = useState<DifficultExample[]>([])
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)

  const [form, setForm] = useState({
    datasetId: null as number | null,
    trainingMode: 'pretrained' as 'pretrained' | 'continue',
    modelSize: 'nano',
    baseRunId: null as string | null,
    epochs: 50,
    imgsz: 640,
    batchSize: -1,
    device: 'auto',
    workers: 4,
  })

  const pollTimer = useRef<number | null>(null)
  const seeded = useRef(false)

  const load = useCallback(async () => {
    try {
      const loadedProject = await api.getProject(id)
      const [loadedDatasets, loadedRuns, loadedDevices, options] = await Promise.all([
        api.listDatasets(id),
        api.listTrainingRuns(id),
        api.devices(),
        api.modelOptions(loadedProject.task),
      ])
      setProject(loadedProject)
      setDatasets(loadedDatasets)
      setRuns(loadedRuns)
      setDevices(loadedDevices)
      setModelOptions(options)
      const defaults = seeded.current ? null : loadedProject.settings
      seeded.current = true
      setForm((current) => ({
        ...current,
        datasetId: current.datasetId ?? loadedDatasets[0]?.id ?? null,
        // The project's training defaults pre-fill the form once.
        ...(defaults && {
          modelSize: defaults.model_size,
          epochs: defaults.epochs,
          imgsz: defaults.imgsz ?? current.imgsz,
          batchSize: defaults.batch_size,
        }),
      }))

      // Resume watching a run that is still going (e.g. after a page reload).
      const active = loadedRuns.find(
        (run) => run.status === 'running' || run.status === 'pending',
      )
      if (active) setWatchedRunId(active.run_id)
      else if (!watchedRunId && loadedRuns[0]) setWatchedRunId(loadedRuns[0].run_id)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    }
  }, [id, watchedRunId])

  useEffect(() => {
    void load()
    // `load` intentionally omitted: it depends on watchedRunId and would loop.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])

  // Poll the watched run while it is active.
  useEffect(() => {
    if (!watchedRunId) return undefined

    const tick = async () => {
      try {
        const next = await api.trainingStatus(watchedRunId)
        setStatus(next)
        if (next.status === 'running' || next.status === 'pending') {
          pollTimer.current = window.setTimeout(() => void tick(), POLL_INTERVAL)
        } else {
          void api.listTrainingRuns(id).then(setRuns)
        }
      } catch (cause) {
        setError(cause instanceof ApiError ? cause.message : String(cause))
      }
    }
    void tick()

    return () => {
      if (pollTimer.current) window.clearTimeout(pollTimer.current)
    }
  }, [watchedRunId, id])

  const run = async (label: string, action: () => Promise<void>) => {
    setBusy(label)
    setError(null)
    try {
      await action()
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setBusy(null)
    }
  }

  const startTraining = () =>
    run('start', async () => {
      const created = await api.startTraining(id, {
        dataset_id: form.datasetId,
        training_mode: form.trainingMode,
        model_size: form.modelSize,
        base_run_id: form.trainingMode === 'continue' ? form.baseRunId : null,
        epochs: form.epochs,
        imgsz: form.imgsz,
        batch_size: form.batchSize,
        device: form.device,
        workers: form.workers,
      })
      setWatchedRunId(created.run_id)
      setEvaluation(null)
      setDifficult([])
      await load()
    })

  const completedRuns = runs.filter((item) => item.status === 'completed' || item.status === 'stopped')
  const isRunning = status?.status === 'running' || status?.status === 'pending'

  if (!project) return <Spinner label="Loading training…" />
  const task = project.task ?? 'detect'

  return (
    <div className="page">
      <ErrorBanner error={error} onDismiss={() => setError(null)} />
      <h2>{project.name} — Training</h2>

      {devices && (
        <div className="banner banner-info">
          Device: <strong>{devices.devices.find((d) => d.id === devices.recommended)?.name ?? 'CPU'}</strong>
          {!devices.cuda_available &&
            ' — no CUDA GPU detected, training will run on the CPU (use the nano model and fewer epochs).'}
        </div>
      )}

      <section className="card">
        <h3>Start a run</h3>

        {datasets.length === 0 ? (
          <p className="muted">
            Generate a dataset first on the Dataset page — training needs a data.yaml.
          </p>
        ) : (
          <>
            <div className="form-row">
              <label className="field grow">
                <span>Dataset</span>
                <select
                  className="input"
                  value={form.datasetId ?? ''}
                  onChange={(event) => setForm({ ...form, datasetId: Number(event.target.value) })}
                >
                  {datasets.map((dataset) => (
                    <option key={dataset.id} value={dataset.id}>
                      {dataset.version} — {dataset.train_count} train / {dataset.val_count} val /{' '}
                      {dataset.test_count} test
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <fieldset className="fieldset">
              <legend>Training mode</legend>
              <label className="radio">
                <input
                  type="radio"
                  checked={form.trainingMode === 'pretrained'}
                  onChange={() => setForm({ ...form, trainingMode: 'pretrained' })}
                />
                Start from pretrained model (COCO weights)
              </label>
              <label className="radio">
                <input
                  type="radio"
                  checked={form.trainingMode === 'continue'}
                  disabled={completedRuns.length === 0}
                  onChange={() =>
                    setForm({
                      ...form,
                      trainingMode: 'continue',
                      baseRunId: form.baseRunId ?? completedRuns[0]?.run_id ?? null,
                    })
                  }
                />
                Continue from a previous project model
                {completedRuns.length === 0 && (
                  <span className="muted small"> (no finished run yet)</span>
                )}
              </label>
            </fieldset>

            {form.trainingMode === 'pretrained' ? (
              <label className="field">
                <span>Model size</span>
                <select
                  className="input"
                  value={form.modelSize}
                  onChange={(event) => setForm({ ...form, modelSize: event.target.value })}
                >
                  {modelOptions.map((option) => (
                    <option key={option.key} value={option.key}>
                      {option.label} ({option.weights}) — {option.description}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <>
                <label className="field">
                  <span>Base model</span>
                  <select
                    className="input"
                    value={form.baseRunId ?? ''}
                    onChange={(event) => setForm({ ...form, baseRunId: event.target.value })}
                  >
                    {completedRuns.map((item) => (
                      <option key={item.run_id} value={item.run_id}>
                        {item.run_id} — {item.current_epoch} epochs
                        {headlineValue(task, item.metrics) !== null
                          ? ` (${HEADLINE[task].label} ${headlineValue(task, item.metrics)?.toFixed(3)})`
                          : ''}
                      </option>
                    ))}
                  </select>
                </label>
                <div className="banner banner-warning">
                  Continuing keeps the learned weights, but the model does <strong>not</strong>{' '}
                  remember the old images. Train on a dataset containing the old{' '}
                  <em>and</em> new images — see <code>docs/MODEL_VERSIONING.md</code>.
                </div>
              </>
            )}

            <div className="form-row">
              <label className="field">
                <span>Epochs</span>
                <input
                  type="number" className="input" min={1}
                  value={form.epochs}
                  onChange={(event) => setForm({ ...form, epochs: Number(event.target.value) })}
                />
              </label>
              <label className="field">
                <span>Image size</span>
                <select
                  className="input"
                  value={form.imgsz}
                  onChange={(event) => setForm({ ...form, imgsz: Number(event.target.value) })}
                >
                  {[320, 416, 512, 640, 960, 1280].map((size) => (
                    <option key={size} value={size}>{size}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Batch size</span>
                <input
                  type="number" className="input" min={-1}
                  value={form.batchSize}
                  onChange={(event) => setForm({ ...form, batchSize: Number(event.target.value) })}
                />
                <span className="muted small">-1 = automatic</span>
              </label>
              <label className="field">
                <span>Device</span>
                <select
                  className="input"
                  value={form.device}
                  onChange={(event) => setForm({ ...form, device: event.target.value })}
                >
                  <option value="auto">Auto</option>
                  {devices?.devices.map((device) => (
                    <option key={device.id} value={device.id}>{device.name}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Workers</span>
                <input
                  type="number" className="input" min={0} max={32}
                  value={form.workers}
                  onChange={(event) => setForm({ ...form, workers: Number(event.target.value) })}
                />
              </label>
            </div>

            <div className="button-row">
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy !== null || isRunning}
                onClick={startTraining}
              >
                {busy === 'start' ? 'Starting…' : 'Start training'}
              </button>
              {isRunning && watchedRunId && (
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() =>
                    run('stop', async () => {
                      await api.stopTraining(watchedRunId)
                      await load()
                    })
                  }
                >
                  Stop training
                </button>
              )}
            </div>
          </>
        )}
      </section>

      {status && (
        <section className="card">
          <h3>
            Run {status.run_id} <StatusPill status={status.status} />
          </h3>
          <ProgressBar
            percent={status.progress_percent}
            label={`Epoch ${status.current_epoch} of ${status.total_epochs} (${status.progress_percent.toFixed(1)}%)`}
          />

          {status.error_message && (
            <div className="banner banner-error">{status.error_message}</div>
          )}

          {task === 'classify' ? (
            <>
              <div className="metric-grid">
                <Metric label="Top-1 accuracy" value={status.latest.top1} />
                <Metric label="Top-5 accuracy" value={status.latest.top5} />
                <Metric label="Train loss" value={status.latest.train_loss} />
                <Metric label="Val loss" value={status.latest.val_loss} />
              </div>
              <div className="chart-grid">
                <TrainingChart
                  title="Loss"
                  history={status.history}
                  series={[
                    { key: 'train_loss', label: 'train', color: '#0a84ff' },
                    { key: 'val_loss', label: 'val', color: '#ff9f0a' },
                  ]}
                />
                <TrainingChart
                  title="Accuracy"
                  history={status.history}
                  series={[
                    { key: 'top1', label: 'top-1', color: '#30d158' },
                    { key: 'top5', label: 'top-5', color: '#64d2ff' },
                  ]}
                />
              </div>
            </>
          ) : (
            <>
              <div className="metric-grid">
                <Metric label="Precision" value={status.latest.precision} />
                <Metric label="Recall" value={status.latest.recall} />
                <Metric label="Box mAP50" value={status.latest.map50} />
                <Metric label="Box mAP50-95" value={status.latest.map50_95} />
                {task === 'segment' && (
                  <>
                    <Metric label="Mask mAP50" value={status.latest.mask_map50} />
                    <Metric label="Mask mAP50-95" value={status.latest.mask_map50_95} />
                  </>
                )}
                <Metric label="Train box loss" value={status.latest.train_box_loss} />
                <Metric label="Val box loss" value={status.latest.val_box_loss} />
              </div>

              <div className="chart-grid">
                <TrainingChart
                  title="Loss"
                  history={status.history}
                  series={[
                    { key: 'train_box_loss', label: 'train box', color: '#0a84ff' },
                    { key: 'val_box_loss', label: 'val box', color: '#ff9f0a' },
                    { key: 'train_cls_loss', label: 'train cls', color: '#bf5af2' },
                    ...(task === 'segment'
                      ? [{ key: 'train_seg_loss' as const, label: 'train mask', color: '#30d158' }]
                      : []),
                  ]}
                />
                <TrainingChart
                  title="Accuracy"
                  history={status.history}
                  series={[
                    { key: 'map50', label: 'box mAP50', color: '#30d158' },
                    { key: 'map50_95', label: 'box mAP50-95', color: '#64d2ff' },
                    ...(task === 'segment'
                      ? [{ key: 'mask_map50' as const, label: 'mask mAP50', color: '#bf5af2' }]
                      : []),
                    { key: 'precision', label: 'precision', color: '#ff375f' },
                    { key: 'recall', label: 'recall', color: '#ffd60a' },
                  ]}
                />
              </div>
            </>
          )}

          {status.log_tail.length > 0 && (
            <details>
              <summary>Training log (last {status.log_tail.length} lines)</summary>
              <pre className="log">{status.log_tail.join('\n')}</pre>
            </details>
          )}

          {(status.status === 'completed' || status.status === 'stopped') && (
            <div className="button-row">
              {(['val', 'test'] as const).map((split) => (
                <button
                  key={split}
                  type="button"
                  className="btn btn-secondary"
                  disabled={busy !== null}
                  onClick={() =>
                    run(`evaluate-${split}`, async () =>
                      setEvaluation(await api.evaluate(status.run_id, split)),
                    )
                  }
                >
                  {busy === `evaluate-${split}` ? 'Evaluating…' : `Evaluate on ${split}`}
                </button>
              ))}
              <button
                type="button"
                className="btn btn-ghost"
                disabled={busy !== null}
                onClick={() =>
                  run('difficult', async () => {
                    const response = await api.difficultExamples(status.run_id, 'val')
                    setDifficult(response.examples)
                  })
                }
              >
                {busy === 'difficult' ? 'Scanning…' : 'Show difficult examples'}
              </button>
            </div>
          )}
        </section>
      )}

      {evaluation && (
        <section className="card">
          <h3>Evaluation — {evaluation.split} split</h3>
          <div className="metric-grid">
            {evaluation.task === 'classify' ? (
              <>
                <Metric label="Top-1 accuracy" value={evaluation.top1} />
                <Metric label="Top-5 accuracy" value={evaluation.top5} />
              </>
            ) : (
              <>
                <Metric label="Precision" value={evaluation.precision} />
                <Metric label="Recall" value={evaluation.recall} />
                <Metric label="Box mAP50" value={evaluation.map50} />
                <Metric label="Box mAP50-95" value={evaluation.map50_95} />
                {evaluation.task === 'segment' && (
                  <>
                    <Metric label="Mask mAP50" value={evaluation.mask_map50} />
                    <Metric label="Mask mAP50-95" value={evaluation.mask_map50_95} />
                  </>
                )}
              </>
            )}
          </div>
          <div className="artifact-grid">
            {Object.entries(evaluation.artifacts).map(([key, path]) => (
              <figure key={key}>
                <img
                  src={api.artifactUrl(evaluation.run_id, path.split('/').pop() ?? '')}
                  alt={key}
                  loading="lazy"
                />
                <figcaption className="muted small">{key.replace(/_/g, ' ')}</figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}

      {difficult.length > 0 && (
        <section className="card">
          <h3>Difficult examples</h3>
          <p className="muted">
            These are the images worth re-checking or adding more examples of.
          </p>
          <table className="table">
            <thead>
              <tr><th>Image</th><th>Category</th><th>Detail</th><th>Labels</th><th>Detections</th></tr>
            </thead>
            <tbody>
              {difficult.map((example) => (
                <tr key={example.image_path}>
                  <td>{example.filename}</td>
                  <td><span className={`pill pill-${example.category}`}>{example.category.replace(/_/g, ' ')}</span></td>
                  <td>{example.detail}</td>
                  <td>{example.ground_truth_count}</td>
                  <td>{example.detection_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <section className="card">
        <h3>Training history</h3>
        {runs.length === 0 ? (
          <p className="muted">No training runs yet.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Run</th><th>Status</th><th>Mode</th><th>Epochs</th>
                <th>{HEADLINE[task].label}</th><th>Weights</th><th>Started</th><th></th>
              </tr>
            </thead>
            <tbody>
              {runs.map((item) => (
                <tr key={item.run_id} className={item.run_id === watchedRunId ? 'active-row' : ''}>
                  <td><code>{item.run_id}</code></td>
                  <td><StatusPill status={item.status} /></td>
                  <td>
                    {item.training_mode === 'continue'
                      ? `continued from ${item.base_run_id}`
                      : item.base_model}
                  </td>
                  <td>{item.current_epoch}/{item.epochs}</td>
                  <td>
                    {headlineValue(task, item.metrics)?.toFixed(4) ?? '—'}
                  </td>
                  <td>{item.best_weights_path ? 'best.pt + last.pt' : '—'}</td>
                  <td>{item.started_at ? new Date(item.started_at).toLocaleString() : '—'}</td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-ghost small"
                      onClick={() => setWatchedRunId(item.run_id)}
                    >
                      View
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  )
}
