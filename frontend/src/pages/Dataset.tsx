/**
 * Dataset page: statistics, validation, generation, preview and export.
 *
 * Split ratios start from the project's settings, and the export format
 * follows the project's task: YOLO boxes, YOLO polygons, or one folder per
 * class for classification.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'

import { ErrorBanner, Spinner, StatCard, ValidationSummary } from '../components/Common'
import { annotationNoun } from './Projects'
import { api, ApiError } from '../services/api'
import type {
  Dataset,
  DatasetStats,
  PreviewSample,
  Project,
  ValidationReport,
} from '../types'

export function DatasetPage() {
  const { projectId } = useParams<{ projectId: string }>()
  const id = Number(projectId)

  const [project, setProject] = useState<Project | null>(null)
  const [stats, setStats] = useState<DatasetStats | null>(null)
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [report, setReport] = useState<ValidationReport | null>(null)
  const [samples, setSamples] = useState<PreviewSample[]>([])
  const [sampleIndex, setSampleIndex] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)

  const [split, setSplit] = useState({ train: 70, val: 20, test: 10 })
  const [seed, setSeed] = useState(42)
  const [labelFormat, setLabelFormat] = useState<'detect' | 'segment'>('detect')
  const [importPath, setImportPath] = useState('')
  const [hasModel, setHasModel] = useState(false)
  const [autoConf, setAutoConf] = useState(0.25)
  const seeded = useRef(false)

  const load = useCallback(async () => {
    try {
      const [loadedProject, loadedStats, loadedDatasets] = await Promise.all([
        api.getProject(id),
        api.datasetStats(id),
        api.listDatasets(id),
      ])
      setProject(loadedProject)
      // Seed the form from the project's defaults on first load only, so a
      // reload after generating never overwrites what the user typed.
      if (!seeded.current) {
        seeded.current = true
        const defaults = loadedProject.settings.split
        setSplit({
          train: Math.round(defaults.train * 100),
          val: Math.round(defaults.val * 100),
          test: Math.round(defaults.test * 100),
        })
        setLabelFormat(loadedProject.task === 'segment' ? 'segment' : 'detect')
      }
      setStats(loadedStats)
      setDatasets(loadedDatasets)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    }
  }, [id])

  useEffect(() => {
    void load()
  }, [load])

  // Batch auto-labelling is only offered once a model exists.
  useEffect(() => {
    api
      .listModels(id)
      .then((models) => setHasModel(models.length > 0))
      .catch(() => setHasModel(false))
  }, [id])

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

  const splitTotal = split.train + split.val + split.test
  const splitValid = Math.abs(splitTotal - 100) < 0.01

  if (!project || !stats) return <Spinner label="Loading dataset…" />
  const classify = project.task === 'classify'
  const noun = annotationNoun(project.task)

  return (
    <div className="page">
      <ErrorBanner error={error} onDismiss={() => setError(null)} />
      <h2>{project.name} — Dataset</h2>

      <section className="card">
        <h3>Current annotations</h3>
        <div className="stat-row">
          <StatCard label="Total images" value={stats.total_images} />
          <StatCard label="Annotated" value={stats.annotated_images} />
          <StatCard label="Unannotated" value={stats.unannotated_images} />
          <StatCard label={`Total ${noun.toLowerCase()}`} value={stats.total_annotations} />
          <StatCard label="Classes" value={stats.class_count} />
        </div>
        {Object.keys(stats.per_class_counts).length > 0 && (
          <table className="table">
            <thead>
              <tr><th>Class</th><th>{classify ? 'Images' : noun}</th></tr>
            </thead>
            <tbody>
              {Object.entries(stats.per_class_counts).map(([name, count]) => (
                <tr key={name}><td>{name}</td><td>{count}</td></tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="card">
        <h3>Auto-label with your model</h3>
        <p className="muted">
          Pre-label every unreviewed image with a trained model, then just confirm or
          correct each one in the Annotate tab. Suggestions appear dashed and are only
          saved once you review them.
        </p>
        {!hasModel ? (
          <div className="banner banner-warning">
            No trained model yet. Annotate some images by hand, train a first model, then
            come back — it can pre-label the rest for you.
          </div>
        ) : (
          <>
            <div className="form-row">
              <label className="field">
                <span>Confidence threshold: {autoConf.toFixed(2)}</span>
                <input
                  type="range"
                  min={0.05}
                  max={0.9}
                  step={0.05}
                  value={autoConf}
                  onChange={(event) => setAutoConf(Number(event.target.value))}
                />
                <span className="muted small">
                  Lower suggests more boxes (and more to delete).
                </span>
              </label>
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy !== null || stats.unannotated_images === 0}
                onClick={() =>
                  run('autolabel', async () => {
                    const result = await api.autoAnnotateProject(id, {
                      confidence_threshold: autoConf,
                      only_unannotated: true,
                    })
                    await load()
                    window.alert(
                      `Pre-labelled ${result.images_with_suggestions} of ` +
                        `${result.images_processed} images with ` +
                        `${result.annotations_created} suggested boxes.\n\n` +
                        'Open the Annotate tab to confirm them — nothing is saved as ' +
                        'final until you review each image.' +
                        (result.skipped_unmapped_classes.length
                          ? `\n\nIgnored classes not in this project: ${result.skipped_unmapped_classes.join(', ')}`
                          : ''),
                    )
                  })
                }
              >
                {busy === 'autolabel'
                  ? 'Labelling…'
                  : `Auto-label ${stats.unannotated_images} unreviewed image${stats.unannotated_images === 1 ? '' : 's'}`}
              </button>
            </div>
            <p className="muted small">
              Only images you have never reviewed are touched — your own annotations are
              never overwritten.
            </p>
          </>
        )}
      </section>

      <section className="card">
        <h3>1. Validate</h3>
        <p className="muted">
          Checks for missing files, malformed labels, unknown class IDs, out-of-range
          coordinates, zero-size boxes, duplicates and corrupted images.
        </p>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={busy !== null}
          onClick={() =>
            run('validate', async () => setReport(await api.validateDataset(id)))
          }
        >
          {busy === 'validate' ? 'Validating…' : 'Validate annotations'}
        </button>
        <ValidationSummary report={report} />
      </section>

      <section className="card">
        <h3>2. Generate {classify ? 'classification' : 'YOLO'} dataset</h3>
        <p className="muted">
          Creates an immutable snapshot under <code>data/datasets/</code>. Previous versions are
          kept so any past training run stays reproducible.
        </p>

        <div className="form-row">
          {(['train', 'val', 'test'] as const).map((key) => (
            <label className="field" key={key}>
              <span>{key} %</span>
              <input
                type="number"
                className="input"
                min={0}
                max={100}
                value={split[key]}
                onChange={(event) =>
                  setSplit({ ...split, [key]: Number(event.target.value) })
                }
              />
            </label>
          ))}
          <label className="field">
            <span>Seed</span>
            <input
              type="number"
              className="input"
              value={seed}
              onChange={(event) => setSeed(Number(event.target.value))}
            />
          </label>
          {!classify && (
            <label className="field">
              <span>Labels</span>
              <select
                className="input"
                value={labelFormat}
                onChange={(event) => setLabelFormat(event.target.value as 'detect' | 'segment')}
              >
                <option value="detect">Boxes (detection)</option>
                <option value="segment">Polygons (segmentation)</option>
              </select>
            </label>
          )}
        </div>
        {!splitValid && (
          <p className="error-text">Splits must add up to 100% (currently {splitTotal}%).</p>
        )}
        {classify ? (
          <p className="muted small">
            Images are copied into <code>train/&lt;class&gt;/</code>, <code>val/&lt;class&gt;/</code>{' '}
            and <code>test/&lt;class&gt;/</code>, split per class so every class reaches validation.
            Images without a class are left out.
          </p>
        ) : (
          <p className="muted small">
            <strong>Polygons</strong> export Smart Select outlines (plain boxes become rectangles).
            {project.task === 'segment'
              ? ' This is a segmentation project, so polygons are required to train its model.'
              : ' Detection training accepts either format.'}
          </p>
        )}
        <p className="muted small">
          The seed makes the split deterministic: the same seed always produces the same
          partition, and no image ever lands in two splits.
        </p>

        <button
          type="button"
          className="btn btn-primary"
          disabled={!splitValid || busy !== null}
          onClick={() =>
            run('generate', async () => {
              await api.generateDataset(id, {
                split: {
                  train: split.train / 100,
                  val: split.val / 100,
                  test: split.test / 100,
                },
                seed,
                label_format: classify ? null : labelFormat,
              })
              await load()
            })
          }
        >
          {busy === 'generate' ? 'Generating…' : 'Generate dataset'}
        </button>
      </section>

      <section className="card">
        <h3>3. Preview</h3>
        <p className="muted">
          Verify your annotations visually before training — this is the cheapest place to catch
          a mislabelled box.
        </p>
        <div className="button-row">
          <button
            type="button"
            className="btn btn-secondary"
            disabled={busy !== null}
            onClick={() =>
              run('preview', async () => {
                setSamples(await api.previewDataset(id, 12))
                setSampleIndex(0)
              })
            }
          >
            Random sample
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            disabled={samples.length === 0}
            onClick={() => setSampleIndex((index) => Math.max(index - 1, 0))}
          >
            Previous
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            disabled={samples.length === 0}
            onClick={() => setSampleIndex((index) => Math.min(index + 1, samples.length - 1))}
          >
            Next
          </button>
          {samples.length > 0 && (
            <span className="muted small">
              {sampleIndex + 1} / {samples.length}
            </span>
          )}
        </div>

        {samples[sampleIndex] && <PreviewCanvas sample={samples[sampleIndex]} />}
      </section>

      <section className="card">
        <h3>Generated versions</h3>
        {datasets.length === 0 ? (
          <p className="muted">No dataset generated yet.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Version</th><th>Train</th><th>Val</th><th>Test</th>
                <th>Boxes</th><th>Seed</th><th>Created</th><th>Export</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((dataset) => (
                <tr key={dataset.id}>
                  <td><strong>{dataset.version}</strong></td>
                  <td>{dataset.train_count}</td>
                  <td>{dataset.val_count}</td>
                  <td>{dataset.test_count}</td>
                  <td>{dataset.annotation_count}</td>
                  <td>{dataset.seed}</td>
                  <td>{new Date(dataset.created_at).toLocaleString()}</td>
                  <td>
                    <a className="btn btn-ghost small" href={api.exportDatasetUrl(dataset.id)}>
                      ZIP
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="card">
        <h3>Import an existing {classify ? 'classification' : 'YOLO'} dataset</h3>
        {classify ? (
          <p className="muted">
            Point at a folder of class folders (<code>cat/</code>, <code>dog/</code>…), optionally
            inside <code>train/</code>/<code>val/</code>. Each folder name becomes a class.
          </p>
        ) : (
          <p className="muted">
            Point at a folder containing <code>data.yaml</code>, <code>images/</code> and{' '}
            <code>labels/</code> to migrate from another annotation tool.
          </p>
        )}
        <div className="form-row">
          <input
            className="input grow"
            placeholder="/home/you/existing_yolo_dataset"
            value={importPath}
            onChange={(event) => setImportPath(event.target.value)}
          />
          <button
            type="button"
            className="btn btn-secondary"
            disabled={!importPath.trim() || busy !== null}
            onClick={() =>
              run('import', async () => {
                const result = await api.importYoloDataset(id, { directory: importPath.trim() })
                setImportPath('')
                await load()
                window.alert(
                  `Imported ${result.imported_images} images and ` +
                    `${result.imported_annotations} annotations.` +
                    (result.created_classes.length
                      ? `\nNew classes: ${result.created_classes.join(', ')}`
                      : ''),
                )
              })
            }
          >
            {busy === 'import' ? 'Importing…' : 'Import'}
          </button>
        </div>
      </section>
    </div>
  )
}

/** Renders one preview sample with its boxes scaled to the display width. */
function PreviewCanvas({ sample }: { sample: PreviewSample }) {
  const displayWidth = 640
  const scale = displayWidth / sample.width
  const displayHeight = sample.height * scale

  return (
    <figure className="preview">
      <div className="preview-frame" style={{ width: displayWidth, height: displayHeight }}>
        <img src={api.imageFileUrl(sample.image_id)} alt={sample.filename} width={displayWidth} />
        <svg
          className="preview-overlay"
          viewBox={`0 0 ${sample.width} ${sample.height}`}
          width={displayWidth}
          height={displayHeight}
        >
          {sample.boxes.map((box, index) => (
            <g key={index}>
              <rect
                x={box.x1}
                y={box.y1}
                width={box.x2 - box.x1}
                height={box.y2 - box.y1}
                fill={box.color}
                fillOpacity={0.15}
                stroke={box.color}
                strokeWidth={Math.max(2, sample.width / 300)}
              />
              <text
                x={box.x1 + 4}
                y={box.y1 - 6}
                fill={box.color}
                fontSize={Math.max(14, sample.width / 40)}
                fontWeight="700"
              >
                {box.label}
              </text>
            </g>
          ))}
        </svg>
      </div>
      <figcaption className="muted small">
        {sample.filename} — {sample.boxes.length} box{sample.boxes.length === 1 ? '' : 'es'}
      </figcaption>
    </figure>
  )
}
