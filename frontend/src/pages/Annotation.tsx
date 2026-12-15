/**
 * The annotation workspace: image list, canvas, class palette and toolbar.
 *
 * This is the page the whole product is built around, so the flow is kept to
 * as few clicks as possible: pick a class, drag a box, press N for the next
 * image. Saving happens automatically.
 *
 * The project's task decides the tools. Detection and segmentation projects
 * draw boxes and outlines on the canvas; classification projects show the
 * image and a class picker, where a digit key labels the whole image. Any
 * project can define image fields, shown in the right sidebar.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useParams, useSearchParams } from 'react-router-dom'

import { AnnotationCanvas, type SmartSelectLayer } from '../components/AnnotationCanvas'
import { ClassifyPanel } from '../components/ClassifyPanel'
import { ClassSelector } from '../components/ClassSelector'
import { ErrorBanner, Spinner } from '../components/Common'
import { ImageAttributesPanel } from '../components/ImageAttributesPanel'
import { ImageSidebar } from '../components/ImageSidebar'
import {
  SmartSelectPanel,
  type PointPolarity,
  type SmartTool,
} from '../components/SmartSelectPanel'
import { useAnnotationEditor } from '../hooks/useAnnotationEditor'
import { useKeyboardShortcuts, type ShortcutMap } from '../hooks/useKeyboardShortcuts'
import { useSmartSelect } from '../hooks/useSmartSelect'
import {
  aiSegmentationService,
  describeSegmentationError,
} from '../services/aiSegmentation'
import { api, ApiError } from '../services/api'
import type { AttributeValues, ImageMeta, Project, SmartSelectStatus } from '../types'

const PAGE_SIZE = 100
/** Idle delay before an automatic save fires, in milliseconds. */
const AUTOSAVE_DELAY = 1200
/** Smart Select brush diameter limits, in screen pixels. */
const MIN_BRUSH = 2
const MAX_BRUSH = 120

type SaveState = 'saved' | 'dirty' | 'saving' | 'error'
type Filter = 'all' | 'annotated' | 'unannotated'

export function AnnotationPage() {
  const { projectId } = useParams<{ projectId: string }>()
  const [searchParams, setSearchParams] = useSearchParams()
  const id = Number(projectId)

  const [project, setProject] = useState<Project | null>(null)
  const [images, setImages] = useState<ImageMeta[]>([])
  const [total, setTotal] = useState(0)
  const [currentImage, setCurrentImage] = useState<ImageMeta | null>(null)
  const [filter, setFilter] = useState<Filter>('all')
  const [search, setSearch] = useState('')
  const [loadingList, setLoadingList] = useState(true)
  const [loadingImage, setLoadingImage] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [saveState, setSaveState] = useState<SaveState>('saved')
  const [autoSave, setAutoSave] = useState(true)
  const [drawingEnabled, setDrawingEnabled] = useState(true)
  const [activeClassId, setActiveClassId] = useState<number | null>(null)
  const [assisting, setAssisting] = useState<string | null>(null)
  const [hasModel, setHasModel] = useState(false)
  const [assistNote, setAssistNote] = useState<string | null>(null)
  // Classification: move on to the next image as soon as a class is chosen.
  const [autoAdvance, setAutoAdvance] = useState(true)
  const advancePending = useRef(false)

  // Smart Select (AI-assisted segmentation)
  const [smartActive, setSmartActive] = useState(false)
  const [smartTool, setSmartTool] = useState<SmartTool>('point')
  const [smartPolarity, setSmartPolarity] = useState<PointPolarity>('positive')
  const [brushSize, setBrushSize] = useState(24)
  const [smartStatus, setSmartStatus] = useState<SmartSelectStatus | null>(null)
  const [accepting, setAccepting] = useState(false)
  // Enter on a focused Accept button fires both the click and the shortcut.
  const acceptingRef = useRef(false)

  const editor = useAnnotationEditor(currentImage?.width ?? 0, currentImage?.height ?? 0)
  const smart = useSmartSelect(
    currentImage?.id ?? null,
    currentImage?.width ?? 0,
    currentImage?.height ?? 0,
  )
  const fitRef = useRef<(() => void) | null>(null)
  const saveTimer = useRef<number | null>(null)
  const task = project?.task ?? 'detect'
  const classify = task === 'classify'

  // --- Loading ---------------------------------------------------------
  const loadProject = useCallback(async () => {
    try {
      const loaded = await api.getProject(id)
      setProject(loaded)
      setActiveClassId((current) => current ?? loaded.classes[0]?.id ?? null)
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    }
  }, [id])

  const loadImages = useCallback(
    async (offset = 0) => {
      setLoadingList(true)
      try {
        const page = await api.listImages(id, {
          offset,
          limit: PAGE_SIZE,
          annotated: filter === 'all' ? undefined : filter === 'annotated',
          search: search || undefined,
        })
        setImages((current) => (offset === 0 ? page.items : [...current, ...page.items]))
        setTotal(page.total)
      } catch (cause) {
        setError(cause instanceof ApiError ? cause.message : String(cause))
      } finally {
        setLoadingList(false)
      }
    },
    [id, filter, search],
  )

  useEffect(() => {
    void loadProject()
  }, [loadProject])

  // Auto-label is only offered once a model actually exists.
  useEffect(() => {
    api
      .listModels(id)
      .then((models) => setHasModel(models.length > 0))
      .catch(() => setHasModel(false))
  }, [id])

  useEffect(() => {
    void loadImages(0)
  }, [loadImages])

  /** Open an image and load its existing boxes. */
  const openImage = useCallback(
    async (imageId: number) => {
      setLoadingImage(true)
      try {
        const [meta, annotations] = await Promise.all([
          api.getImage(imageId),
          api.listAnnotations(imageId),
        ])
        // A Smart Select session belongs to one image; useSmartSelect resets
        // itself when the image changes.
        setCurrentImage(meta)
        editor.reset(annotations)
        setSaveState('saved')
        setSearchParams((params) => {
          const next = new URLSearchParams(params)
          next.set('image', String(imageId))
          return next
        }, { replace: true })
      } catch (cause) {
        setError(cause instanceof ApiError ? cause.message : String(cause))
      } finally {
        setLoadingImage(false)
      }
    },
    // `editor.reset` is stable; depending on the whole editor would re-open
    // the image on every box edit.
    [editor.reset, setSearchParams],
  )

  // Open the image named in the URL, or the first one in the list.
  useEffect(() => {
    if (currentImage || images.length === 0) return
    const requested = Number(searchParams.get('image'))
    void openImage(requested && !Number.isNaN(requested) ? requested : images[0].id)
  }, [images, currentImage, searchParams, openImage])

  // --- Saving ----------------------------------------------------------
  const save = useCallback(async (): Promise<boolean> => {
    if (!currentImage) return false
    setSaveState('saving')
    try {
      await api.saveAnnotations(currentImage.id, editor.toPayload())
      editor.markSaved()
      setSaveState('saved')
      // Refresh the row's status dot and the project counters.
      setImages((current) =>
        current.map((image) =>
          image.id === currentImage.id
            ? { ...image, is_annotated: true, annotation_count: editor.boxes.length }
            : image,
        ),
      )
      void loadProject()
      return true
    } catch (cause) {
      setSaveState('error')
      setError(cause instanceof ApiError ? cause.message : String(cause))
      return false
    }
  }, [currentImage, editor, loadProject])

  useEffect(() => {
    if (editor.isDirty) setSaveState((state) => (state === 'saving' ? state : 'dirty'))
  }, [editor.isDirty])

  // Debounced auto-save: never silently lose work, never save on every pixel.
  useEffect(() => {
    if (!autoSave || !editor.isDirty || !currentImage) return undefined
    if (saveTimer.current) window.clearTimeout(saveTimer.current)
    saveTimer.current = window.setTimeout(() => void save(), AUTOSAVE_DELAY)
    return () => {
      if (saveTimer.current) window.clearTimeout(saveTimer.current)
    }
  }, [autoSave, editor.isDirty, editor.boxes, currentImage, save])

  // Warn before closing the tab with unsaved work.
  useEffect(() => {
    const handler = (event: BeforeUnloadEvent) => {
      if (editor.isDirty) event.preventDefault()
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [editor.isDirty])

  /** Save the current image's field values (separately from its boxes). */
  const saveAttributes = useCallback(
    async (values: AttributeValues) => {
      if (!currentImage) return
      try {
        const updated = await api.updateImage(currentImage.id, { attributes: values })
        setCurrentImage((image) =>
          image && image.id === updated.id ? { ...image, attributes: updated.attributes } : image,
        )
      } catch (cause) {
        setError(cause instanceof ApiError ? cause.message : String(cause))
      }
    },
    [currentImage],
  )

  // --- Classification --------------------------------------------------
  const currentClassId = classify ? (editor.boxes[0]?.classLabelId ?? null) : null

  /** Give the whole image a class; the backend stores it as one label. */
  const chooseImageClass = useCallback(
    (classId: number) => {
      if (!currentImage) return
      const existing = editor.boxes[0]
      if (existing) editor.setBoxClass(existing.key, classId)
      else
        editor.addBox({
          classLabelId: classId,
          x1: 0, y1: 0, x2: currentImage.width, y2: currentImage.height,
        })
      setActiveClassId(classId)
      if (autoAdvance) advancePending.current = true
    },
    [currentImage, editor, autoAdvance],
  )

  const clearImageClass = useCallback(() => {
    for (const box of editor.boxes) editor.deleteBox(box.key)
  }, [editor])

  // --- Assisted labelling ----------------------------------------------
  /** Copy the previous image's boxes onto this one. Needs no model. */
  const copyPrevious = useCallback(async () => {
    if (!currentImage) return
    setAssisting('copy')
    setAssistNote(null)
    try {
      const copied = await api.copyAnnotations(currentImage.id)
      editor.loadSuggestions(copied)
      setAssistNote(
        classify
          ? 'Copied the previous image\'s class — change it if needed, then Save.'
          : `Copied ${copied.length} box${copied.length === 1 ? '' : 'es'} — adjust if needed, then Save.`,
      )
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setAssisting(null)
    }
  }, [currentImage, editor, classify])

  /** Pre-label this image with the newest trained model. */
  const autoLabel = useCallback(async () => {
    if (!currentImage) return
    setAssisting('auto')
    setAssistNote(null)
    try {
      const result = await api.autoAnnotate(currentImage.id, {
        confidence_threshold: 0.25,
      })
      if (result.annotations.length === 0) {
        setAssistNote(
          result.skipped_unmapped_classes.length > 0
            ? `The model only found classes this project does not define: ${result.skipped_unmapped_classes.join(', ')}`
            : classify
              ? 'The model is less than 25% sure about this image (or it already has a class). Choose the class yourself.'
              : 'The model found nothing above 0.25 confidence. Draw the box yourself, or train the model further.',
        )
      } else {
        editor.loadSuggestions(result.annotations)
        setAssistNote(
          `${result.annotations.length} suggestion${result.annotations.length === 1 ? '' : 's'} ` +
            '(dashed) — confirm or correct, then Save.',
        )
      }
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : String(cause))
    } finally {
      setAssisting(null)
    }
  }, [currentImage, editor, classify])

  // --- Smart Select ----------------------------------------------------
  const { reset: resetSmart } = smart

  const toggleSmartSelect = useCallback(() => {
    resetSmart()
    setSmartActive((active) => !active)
  }, [resetSmart])

  // Diagnostics: which model and device will run. Refreshed after each result
  // so "loaded" and the device reflect reality.
  useEffect(() => {
    if (!smartActive) return
    aiSegmentationService
      .status()
      .then(setSmartStatus)
      .catch(() => setSmartStatus(null))
  }, [smartActive, smart.result])

  /**
   * Accept: trace the mask into a polygon and add it as a normal annotation.
   * It goes through the editor, so it is saved, auto-saved and undone (Ctrl+Z)
   * exactly like a hand-drawn box.
   */
  const acceptSmartSelection = useCallback(async () => {
    if (!currentImage || acceptingRef.current) return
    if (activeClassId === null) {
      setError('Pick a class for the selection first.')
      return
    }
    acceptingRef.current = true
    setAccepting(true)
    try {
      const selection = await smart.accept()
      const key = editor.addBox({
        classLabelId: activeClassId,
        ...selection.bbox,
        polygon: selection.polygon,
      })
      if (key === null) {
        setError('The selection is too small to keep as an annotation.')
        return
      }
      smart.reset()
      setAssistNote(
        selection.parts > 1
          ? `Annotation added. The selection had ${selection.parts} separate regions and only ` +
              'the largest was kept — use Add area to join them if needed.'
          : null,
      )
    } catch (cause) {
      setError(describeSegmentationError(cause))
    } finally {
      acceptingRef.current = false
      setAccepting(false)
    }
  }, [currentImage, activeClassId, smart, editor])

  const activeClassColor =
    project?.classes.find((classLabel) => classLabel.id === activeClassId)?.color ?? '#0a84ff'

  const smartLayer = useMemo<SmartSelectLayer | null>(
    () =>
      smartActive
        ? {
            tool: smartTool,
            positiveByDefault: smartPolarity === 'positive',
            points: smart.snapshot.points,
            box: smart.snapshot.box,
            mask: smart.mask,
            maskVersion: smart.maskVersion,
            color: activeClassColor,
            brushRadius: brushSize / 2,
            onPoint: smart.addPoint,
            onBox: smart.setBox,
            onStrokeStart: smart.beginStroke,
            onStrokeMove: smart.extendStroke,
            onStrokeEnd: smart.endStroke,
          }
        : null,
    [smartActive, smartTool, smartPolarity, smart, activeClassColor, brushSize],
  )

  const undo = useCallback(
    () => (smartActive && smart.canUndo ? smart.undo() : editor.undo()),
    [smartActive, smart, editor],
  )
  const redo = useCallback(
    () => (smartActive && smart.canRedo ? smart.redo() : editor.redo()),
    [smartActive, smart, editor],
  )

  // --- Navigation ------------------------------------------------------
  const navigateTo = useCallback(
    async (direction: 'next' | 'previous') => {
      if (!currentImage) return
      if (editor.isDirty) await save()
      try {
        const neighbours = await api.neighbours(currentImage.id)
        const target = direction === 'next' ? neighbours.next_id : neighbours.previous_id
        if (target) await openImage(target)
      } catch (cause) {
        setError(cause instanceof ApiError ? cause.message : String(cause))
      }
    },
    [currentImage, editor.isDirty, save, openImage],
  )

  // After a class is chosen with auto-advance on, wait for the editor to
  // hold the new label, then save and move on (navigateTo saves first).
  useEffect(() => {
    if (!advancePending.current) return
    advancePending.current = false
    void navigateTo('next')
  }, [editor.boxes, navigateTo])

  // --- Shortcuts -------------------------------------------------------
  const shortcuts = useMemo<ShortcutMap>(
    () => (classify ? {
      Delete: clearImageClass,
      Backspace: clearImageClass,
      'ctrl+z': undo,
      'ctrl+y': redo,
      'ctrl+shift+z': redo,
      n: () => void navigateTo('next'),
      p: () => void navigateTo('previous'),
      s: () => void save(),
      'ctrl+s': () => void save(),
      c: () => void copyPrevious(),
      l: () => hasModel && void autoLabel(),
      // Digits 1-9 label the whole image.
      ...Object.fromEntries(
        (project?.classes ?? []).slice(0, 9).map((classLabel, index) => [
          String(index + 1),
          () => chooseImageClass(classLabel.id),
        ]),
      ),
    } : {
      Delete: () => editor.selectedKey && editor.deleteBox(editor.selectedKey),
      Backspace: () => editor.selectedKey && editor.deleteBox(editor.selectedKey),
      'ctrl+z': undo,
      'ctrl+y': redo,
      'ctrl+shift+z': redo,
      a: () => setDrawingEnabled((value) => !value),
      n: () => void navigateTo('next'),
      p: () => void navigateTo('previous'),
      s: () => void save(),
      'ctrl+s': () => void save(),
      f: () => fitRef.current?.(),
      c: () => void copyPrevious(),
      x: toggleSmartSelect,
      l: () => hasModel && void autoLabel(),
      Escape: () => editor.select(null),
      // Digits 1-9 pick a class directly.
      ...Object.fromEntries(
        (project?.classes ?? []).slice(0, 9).map((classLabel, index) => [
          String(index + 1),
          () => setActiveClassId(classLabel.id),
        ]),
      ),
      // While Smart Select is on, these take precedence.
      ...(smartActive
        ? {
            Enter: () => void acceptSmartSelection(),
            // First Esc rejects the selection; a second one leaves the tool.
            Escape: () => (smart.isEmpty ? setSmartActive(false) : smart.reset()),
            v: () => setSmartTool('point'),
            r: () => setSmartTool('box'),
            b: () => setSmartTool('brush'),
            e: () => setSmartTool('eraser'),
            '[': () => setBrushSize((size) => Math.max(MIN_BRUSH, Math.round(size / 1.25))),
            ']': () =>
              setBrushSize((size) => Math.min(MAX_BRUSH, Math.max(size + 1, Math.round(size * 1.25)))),
          }
        : {}),
    }),
    [editor, navigateTo, save, project, copyPrevious, autoLabel, hasModel,
     smartActive, smart, toggleSmartSelect, acceptSmartSelection, undo, redo,
     classify, chooseImageClass, clearImageClass],
  )
  useKeyboardShortcuts(shortcuts)

  const selectedBox = editor.boxes.find((box) => box.key === editor.selectedKey) ?? null
  const registerFit = useCallback((fit: () => void) => {
    fitRef.current = fit
  }, [])

  if (!project) return <Spinner label="Loading project…" />

  return (
    <div className="workspace">
      <ImageSidebar
        images={images}
        total={total}
        currentImageId={currentImage?.id ?? null}
        filter={filter}
        search={search}
        loading={loadingList}
        hasMore={images.length < total}
        onSelect={(imageId) => void openImage(imageId)}
        onFilterChange={(next) => {
          setFilter(next)
          setImages([])
        }}
        onSearchChange={setSearch}
        onLoadMore={() => void loadImages(images.length)}
        classify={classify}
      />

      <main className="workspace-main">
        <ErrorBanner error={error} onDismiss={() => setError(null)} />

        <div className="toolbar">
          <div className="toolbar-group">
            <button type="button" className="btn btn-secondary" onClick={() => void navigateTo('previous')}>
              ← Previous <kbd>P</kbd>
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => void navigateTo('next')}>
              Next <kbd>N</kbd> →
            </button>
          </div>

          <div className="toolbar-group">
            {!classify && (
              <>
                <button
                  type="button"
                  className={`btn ${drawingEnabled ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setDrawingEnabled((value) => !value)}
                  title="Toggle between drawing boxes and panning the image"
                >
                  {drawingEnabled ? 'Draw mode' : 'Pan mode'} <kbd>A</kbd>
                </button>
                <button type="button" className="btn btn-ghost" onClick={() => fitRef.current?.()}>
                  Fit <kbd>F</kbd>
                </button>
              </>
            )}
            <button
              type="button"
              className="btn btn-ghost"
              onClick={undo}
              disabled={!(editor.canUndo || (smartActive && smart.canUndo))}
            >
              Undo <kbd>Ctrl+Z</kbd>
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={redo}
              disabled={!(editor.canRedo || (smartActive && smart.canRedo))}
            >
              Redo <kbd>Ctrl+Y</kbd>
            </button>
          </div>

          <div className="toolbar-group">
            {!classify && (
              <button
                type="button"
                className={`btn ${smartActive ? 'btn-primary' : 'btn-secondary'}`}
                onClick={toggleSmartSelect}
                disabled={!currentImage}
                aria-pressed={smartActive}
                title="AI-assisted segmentation: click an object to select its exact shape. Runs locally."
              >
                ✦ Smart Select <kbd>X</kbd>
              </button>
            )}
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void copyPrevious()}
              disabled={assisting !== null || !currentImage}
              title={
                classify
                  ? "Give this image the previous image's class."
                  : "Copy the previous image's boxes onto this one. No model needed."
              }
            >
              {assisting === 'copy' ? 'Copying…' : 'Copy previous'} <kbd>C</kbd>
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void autoLabel()}
              disabled={assisting !== null || !currentImage || !hasModel}
              title={
                hasModel
                  ? 'Pre-label this image with your trained model'
                  : 'Train a model first to enable auto-labelling'
              }
            >
              {assisting === 'auto' ? 'Labelling…' : 'Auto-label'} <kbd>L</kbd>
            </button>
          </div>

          <div className="toolbar-group toolbar-right">
            <label className="checkbox">
              <input
                type="checkbox"
                checked={autoSave}
                onChange={(event) => setAutoSave(event.target.checked)}
              />
              Auto-save
            </label>
            <span className={`save-state save-state-${saveState}`} data-testid="save-state">
              {saveState === 'saved' && 'Saved ✓'}
              {saveState === 'dirty' && 'Unsaved changes'}
              {saveState === 'saving' && 'Saving…'}
              {saveState === 'error' && 'Save failed'}
            </span>
            <button type="button" className="btn btn-primary" onClick={() => void save()}>
              Save <kbd>S</kbd>
            </button>
          </div>
        </div>

        {smartActive && !classify && currentImage && (
          <SmartSelectPanel
            tool={smartTool}
            onToolChange={setSmartTool}
            polarity={smartPolarity}
            onPolarityChange={setSmartPolarity}
            brushSize={brushSize}
            onBrushSizeChange={setBrushSize}
            classes={project.classes}
            activeClassId={activeClassId}
            onClassChange={setActiveClassId}
            candidates={smart.candidates}
            candidateIndex={smart.candidateIndex}
            onSelectCandidate={smart.selectCandidate}
            loading={smart.loading}
            accepting={accepting}
            error={smart.error}
            onDismissError={smart.dismissError}
            canUndo={smart.canUndo}
            canRedo={smart.canRedo}
            onUndo={smart.undo}
            onRedo={smart.redo}
            canClear={!smart.isEmpty}
            onClear={smart.clear}
            canAccept={smart.hasSelection && !smart.loading && activeClassId !== null}
            onAccept={() => void acceptSmartSelection()}
            onReject={smart.reset}
            status={smartStatus}
            timing={
              smart.result
                ? {
                    elapsedSeconds: smart.result.elapsedSeconds,
                    embeddingCached: smart.result.embeddingCached,
                  }
                : null
            }
          />
        )}

        {assistNote && (
          <div className="banner banner-info">
            <span>{assistNote}</span>
            <button
              type="button"
              className="btn btn-ghost small"
              onClick={() => setAssistNote(null)}
            >
              Dismiss
            </button>
          </div>
        )}

        {currentImage ? (
          <>
            <div className="canvas-caption">
              <strong>{currentImage.filename}</strong>
              <span className="muted small">
                {currentImage.width}×{currentImage.height} px ·{' '}
                {classify
                  ? (project.classes.find((c) => c.id === currentClassId)?.name ?? 'no class yet')
                  : `${editor.boxes.length} ${task === 'segment' ? 'shape' : 'box'}${
                      editor.boxes.length === 1 ? '' : task === 'segment' ? 's' : 'es'
                    }`}
                {editor.suggestionCount > 0 &&
                  (classify ? ' · model suggestion, unconfirmed' :
                    ` · ${editor.suggestionCount} unconfirmed (dashed)`)}
              </span>
            </div>
            {loadingImage ? (
              <Spinner label="Loading image…" />
            ) : classify ? (
              <ClassifyStage
                imageUrl={api.imageFileUrl(currentImage.id)}
                filename={currentImage.filename}
                label={project.classes.find((c) => c.id === currentClassId) ?? null}
                suggestion={editor.suggestionCount > 0}
              />
            ) : (
              <AnnotationCanvas
                imageUrl={api.imageFileUrl(currentImage.id)}
                imageWidth={currentImage.width}
                imageHeight={currentImage.height}
                boxes={editor.boxes}
                classes={project.classes}
                selectedKey={editor.selectedKey}
                activeClassId={activeClassId}
                drawingEnabled={drawingEnabled}
                smartSelect={smartLayer}
                onSelect={editor.select}
                onCreate={(box) =>
                  editor.addBox({
                    classLabelId: box.classLabelId,
                    x1: box.x1, y1: box.y1, x2: box.x2, y2: box.y2,
                  })
                }
                onUpdate={editor.updateBox}
                registerFit={registerFit}
              />
            )}
          </>
        ) : (
          <div className="empty-state">
            <h3>No image selected</h3>
            <p className="muted">
              Import a folder of images from the Projects page, then pick one on the left.
            </p>
          </div>
        )}
      </main>

      {classify ? (
        <ClassifyPanel
          classes={project.classes}
          currentClassId={currentClassId}
          autoAdvance={autoAdvance}
          onAutoAdvanceChange={setAutoAdvance}
          onChoose={chooseImageClass}
          onClear={clearImageClass}
          onAddClass={async (name) => {
            await api.addClass(id, { name })
            await loadProject()
          }}
        >
          {currentImage && (
            <ImageAttributesPanel
              schema={project.attribute_schema ?? []}
              values={currentImage.attributes ?? {}}
              onSave={saveAttributes}
            />
          )}
        </ClassifyPanel>
      ) : (
        <ClassSelector
          classes={project.classes}
          activeClassId={activeClassId}
          selectedBox={selectedBox}
          imageWidth={currentImage?.width ?? 1}
          imageHeight={currentImage?.height ?? 1}
          onActivate={setActiveClassId}
          onAddClass={async (name) => {
            const created = await api.addClass(id, { name })
            setActiveClassId(created.id)
            await loadProject()
          }}
          onChangeBoxClass={(classId) =>
            editor.selectedKey && editor.setBoxClass(editor.selectedKey, classId)
          }
          onDeleteBox={() => editor.selectedKey && editor.deleteBox(editor.selectedKey)}
        >
          {currentImage && (
            <ImageAttributesPanel
              schema={project.attribute_schema ?? []}
              values={currentImage.attributes ?? {}}
              onSave={saveAttributes}
            />
          )}
        </ClassSelector>
      )}
    </div>
  )
}

/** The whole image with its class shown on top, for classification projects. */
function ClassifyStage({
  imageUrl,
  filename,
  label,
  suggestion,
}: {
  imageUrl: string
  filename: string
  label: { name: string; color: string } | null
  suggestion: boolean
}) {
  return (
    <div className="classify-stage">
      <img src={imageUrl} alt={filename} />
      {label ? (
        <span
          className="classify-label"
          style={{ background: label.color, opacity: suggestion ? 0.7 : 1 }}
        >
          {label.name}
          {suggestion && ' (suggested)'}
        </span>
      ) : (
        <span className="classify-label unset">Press 1–9 or pick a class →</span>
      )}
    </div>
  )
}
