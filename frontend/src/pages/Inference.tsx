/**
 * Inference page: single image, batch folder, and the active-learning loop.
 *
 * Predictions are rendered from the returned boxes so the confidence and class
 * are always in sync with the JSON saved on disk.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'

import { ErrorBanner, Spinner, StatCard } from '../components/Common'
import { api, ApiError } from '../services/api'
import type {
  CandidateImage,
  ImageResult,
  InferenceResponse,
  Project,
  TrainedModel,
} from '../types'

type Mode = 'upload' | 'path' | 'folder'

export function InferencePage() {
  const { projectId } = useParams<{ projectId: string }>()
  const id = Number(projectId)

  const [project, setProject] = useState<Project | null>(null)
  const [models, setModels] = useState<TrainedModel[]>([])
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [mode, setMode] = useState<Mode>('upload')
  const [pathInput, setPathInput] = useState('')
  const [confidence, setConfidence] = useState(0.25)
  const [response, setResponse] = useState<InferenceResponse | null>(null)
  const [resultIndex, setResultIndex] = useState(0)
  const [candidates, setCandidates] = useState<CandidateImage[]>([])
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)

  const fileInput = useRef<HTMLInputElement>(null)

  const load = useCallback(async () => {
    try {
      const [loadedProject, loadedModels] = await Promise.all([
        api.getProject(id),
        api.listModels(id),
      ])
      setProject(loadedProject)
      setModels(loadedModels)
      setSelectedRunId(
        (current) => current ?? loadedModels.find((m) => m.weights_kind === 'best')?.run_id ?? null,
      )
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    }
  }, [id])

  useEffect(() => {
    void load()
  }, [load])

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

  const predict = () =>
    run('predict', async () => {
      let result: InferenceResponse
      if (mode === 'upload') {
        const file = fileInput.current?.files?.[0]
        if (!file) throw new ApiError('Choose an image file first.', 400, 'no_file')
        result = await api.predictUpload(id, file, selectedRunId, confidence)
      } else {
        result = await api.predict({
          project_id: id,
          run_id: selectedRunId,
          image_path: mode === 'path' ? pathInput.trim() : null,
          directory: mode === 'folder' ? pathInput.trim() : null,
          confidence_threshold: confidence,
        })
      }
      setResponse(result)
      setResultIndex(0)
    })

  if (!project) return <Spinner label="Loading inference…" />

  const current = response?.results[resultIndex]

  return (
    <div className="page">
      <ErrorBanner error={error} onDismiss={() => setError(null)} />
      <h2>{project.name} — Inference</h2>

      {models.length === 0 ? (
        <div className="banner banner-warning">
          No trained model is available for this project yet. Train one on the Training page
          first.
        </div>
      ) : (
        <section className="card">
          <h3>Run a prediction</h3>

          <div className="form-row">
            <label className="field grow">
              <span>Model</span>
              <select
                className="input"
                value={selectedRunId ?? ''}
                onChange={(event) => setSelectedRunId(event.target.value)}
              >
                {models
                  .filter((model) => model.weights_kind === 'best')
                  .map((model) => (
                    <option key={model.run_id} value={model.run_id}>
                      {model.run_id} — {model.epochs} epochs
                      {model.dataset_version ? ` · dataset ${model.dataset_version}` : ''}
                    </option>
                  ))}
              </select>
            </label>

            <label className="field">
              <span>Confidence threshold: {confidence.toFixed(2)}</span>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={confidence}
                onChange={(event) => setConfidence(Number(event.target.value))}
              />
              <span className="muted small">
                Lower finds more objects but adds false positives.
              </span>
            </label>
          </div>

          <div className="segmented">
            {(['upload', 'path', 'folder'] as const).map((option) => (
              <button
                key={option}
                type="button"
                className={mode === option ? 'active' : ''}
                onClick={() => setMode(option)}
              >
                {option === 'upload' ? 'Pick a file' : option === 'path' ? 'Image path' : 'Batch folder'}
              </button>
            ))}
          </div>

          {mode === 'upload' ? (
            <input
              ref={fileInput}
              type="file"
              className="input"
              accept=".jpg,.jpeg,.png,.webp,.bmp"
            />
          ) : (
            <input
              className="input"
              placeholder={
                mode === 'path' ? '/home/you/photos/new_test.jpg' : '/home/you/photos/new_batch'
              }
              value={pathInput}
              onChange={(event) => setPathInput(event.target.value)}
            />
          )}
          <p className="muted small">
            The image is read locally and the annotated copy is written to{' '}
            <code>data/predictions/</code>. Nothing is uploaded off this machine.
          </p>

          <button
            type="button"
            className="btn btn-primary"
            disabled={busy !== null}
            onClick={predict}
          >
            {busy === 'predict' ? 'Running…' : 'Run inference'}
          </button>
        </section>
      )}

      {response && (
        <section className="card">
          <h3>Results — run {response.run_id}</h3>
          <div className="stat-row">
            <StatCard label="Images" value={response.image_count} />
            <StatCard label="Detections" value={response.detection_count} />
          </div>
          <p className="muted small">Saved to {response.output_dir}</p>

          {response.results.length > 1 && (
            <div className="button-row">
              <button
                type="button"
                className="btn btn-ghost"
                disabled={resultIndex === 0}
                onClick={() => setResultIndex((index) => index - 1)}
              >
                Previous
              </button>
              <span className="muted small">
                {resultIndex + 1} / {response.results.length}
              </span>
              <button
                type="button"
                className="btn btn-ghost"
                disabled={resultIndex >= response.results.length - 1}
                onClick={() => setResultIndex((index) => index + 1)}
              >
                Next
              </button>
            </div>
          )}

          {current && <DetectionView runId={response.run_id} result={current} />}
        </section>
      )}

      {models.length > 0 && (
        <section className="card">
          <h3>Active learning</h3>
          <p className="muted">
            Score a folder of new images with the current model and surface the ones it is
            unsure about — those are the images worth annotating next.
          </p>
          <div className="form-row">
            <input
              className="input grow"
              placeholder="/home/you/photos/unlabelled  (leave empty to scan this project's unannotated images)"
              value={pathInput}
              onChange={(event) => setPathInput(event.target.value)}
            />
            <button
              type="button"
              className="btn btn-secondary"
              disabled={busy !== null}
              onClick={() =>
                run('active', async () => {
                  const result = await api.activeLearning({
                    project_id: id,
                    run_id: selectedRunId,
                    directory: pathInput.trim() || null,
                    import_candidates: true,
                  })
                  setCandidates(result.candidates)
                })
              }
            >
              {busy === 'active' ? 'Scanning…' : 'Find candidates'}
            </button>
          </div>

          {candidates.length > 0 && (
            <>
              <p className="muted small">
                {candidates.length} candidate{candidates.length === 1 ? '' : 's'} imported into
                the project — open the Annotate page to label them, then regenerate the dataset
                and retrain.
              </p>
              <table className="table">
                <thead>
                  <tr><th>Image</th><th>Why</th><th>Best confidence</th><th></th></tr>
                </thead>
                <tbody>
                  {candidates.map((candidate) => (
                    <tr key={candidate.image_path}>
                      <td>{candidate.filename}</td>
                      <td>{candidate.reason}</td>
                      <td>
                        {candidate.max_confidence !== null
                          ? candidate.max_confidence.toFixed(2)
                          : '—'}
                      </td>
                      <td>
                        {candidate.imported_image_id && (
                          <a
                            className="btn btn-ghost small"
                            href={`/projects/${id}/annotate?image=${candidate.imported_image_id}`}
                          >
                            Annotate
                          </a>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </section>
      )}
    </div>
  )
}

/**
 * One image with its predictions: boxes (and segmentation outlines) drawn as
 * an SVG overlay, or the ranked classes for a classification model.
 */
function DetectionView({ runId, result }: { runId: string; result: ImageResult }) {
  const ranking = result.top_classes ?? []
  const displayWidth = 720
  const scale = result.width > 0 ? displayWidth / result.width : 1

  if (result.error) {
    return <div className="banner banner-error">{result.image}: {result.error}</div>
  }

  return (
    <figure className="preview">
      <div
        className="preview-frame"
        style={{ width: displayWidth, height: result.height * scale }}
      >
        <img
          src={
            result.annotated_path
              ? api.predictionImageUrl(runId, result.annotated_path.split('/').pop() ?? '')
              : undefined
          }
          alt={result.image}
          width={displayWidth}
        />
        <svg
          className="preview-overlay"
          viewBox={`0 0 ${result.width} ${result.height}`}
          width={displayWidth}
          height={result.height * scale}
        >
          {ranking.length === 0 && result.detections.map((detection, index) => (
            <g key={index}>
              {detection.polygon && detection.polygon.length >= 3 ? (
                <polygon
                  points={detection.polygon.map(([x, y]) => `${x},${y}`).join(' ')}
                  fill="rgba(48, 209, 88, 0.15)"
                  stroke="#30d158"
                  strokeWidth={Math.max(2, result.width / 300)}
                />
              ) : (
                <rect
                  x={detection.bbox.x1}
                  y={detection.bbox.y1}
                  width={detection.bbox.x2 - detection.bbox.x1}
                  height={detection.bbox.y2 - detection.bbox.y1}
                  fill="none"
                  stroke="#30d158"
                  strokeWidth={Math.max(2, result.width / 300)}
                />
              )}
            </g>
          ))}
        </svg>
      </div>
      <figcaption>
        <strong>{result.image}</strong>
        {ranking.length > 0 ? (
          <div className="top-classes" aria-label="Most likely classes">
            {ranking.map((score) => (
              <div key={score.class_id} className="top-class">
                <span className="detection-class">{score.class_name}</span>
                <span className="top-class-bar">
                  <span style={{ width: `${(score.confidence * 100).toFixed(1)}%` }} />
                </span>
                <span className="muted small">{(score.confidence * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        ) : result.detections.length === 0 ? (
          <p className="muted">No objects detected above the confidence threshold.</p>
        ) : (
          <ul className="detection-list">
            {result.detections.map((detection, index) => (
              <li key={index}>
                <span className="detection-class">{detection.class_name}</span>
                <span className="detection-confidence">
                  confidence: {detection.confidence.toFixed(2)}
                </span>
                <span className="muted small">
                  bbox: ({detection.bbox.x1.toFixed(0)}, {detection.bbox.y1.toFixed(0)}) → (
                  {detection.bbox.x2.toFixed(0)}, {detection.bbox.y2.toFixed(0)})
                </span>
              </li>
            ))}
          </ul>
        )}
      </figcaption>
    </figure>
  )
}
