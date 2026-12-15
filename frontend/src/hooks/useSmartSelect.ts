/**
 * Smart Select session state: prompts, model candidates and brush refinements.
 *
 * A session is one object being selected. Its whole state is an immutable
 * snapshot — clicks, an optional box, brush strokes and the chosen candidate —
 * so undo/redo is a stack of snapshots, exactly like the annotation editor.
 * Once accepted, the result becomes an ordinary box in `useAnnotationEditor`,
 * whose own history then owns it (Ctrl+Z removes the accepted annotation).
 *
 * The visible mask is always derived: the model's candidate with every stroke
 * replayed on top. So a further click regenerates the mask without discarding
 * the user's hand corrections, and undoing a click reuses a cached result
 * instead of asking the model again.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import {
  aiSegmentationService,
  describeSegmentationError,
  hasPrompt,
  promptKey,
  type DecodedCandidate,
  type SegmentationResult,
} from '../services/aiSegmentation'
import { AbortedError } from '../services/api'
import type { PixelRect, SmartBoxPoint } from '../types'
import type { Point } from '../utils/geometry'
import {
  cloneMask,
  composeMask,
  createMask,
  maskBounds,
  stampCircle,
  stampSegment,
  type BinaryMask,
  type BrushMode,
  type BrushStroke,
} from '../utils/mask'

const MAX_HISTORY = 100

export interface SmartSelectSnapshot {
  points: SmartBoxPoint[]
  box: PixelRect | null
  strokes: BrushStroke[]
  candidateIndex: number
}

export const EMPTY_SNAPSHOT: SmartSelectSnapshot = {
  points: [],
  box: null,
  strokes: [],
  candidateIndex: 0,
}

/** The subset of the AI service the hook needs; injectable for tests. */
export type SmartSelectService = Pick<typeof aiSegmentationService, 'segment' | 'polygonize'>

/** What an accepted selection becomes: the geometry of a normal annotation. */
export interface AcceptedSelection {
  polygon: number[][]
  bbox: PixelRect
  area: number
  parts: number
}

export interface SmartSelect {
  snapshot: SmartSelectSnapshot
  candidates: DecodedCandidate[]
  candidateIndex: number
  /** The latest model answer; may lag the prompt while `loading`. */
  result: SegmentationResult | null
  /** The mask to draw, or null when nothing is selected. */
  mask: BinaryMask | null
  /** Bumps whenever `mask` is mutated in place during a brush drag. */
  maskVersion: number
  loading: boolean
  error: string | null
  isEmpty: boolean
  hasSelection: boolean
  canUndo: boolean
  canRedo: boolean
  addPoint: (point: SmartBoxPoint) => void
  setBox: (box: PixelRect) => void
  selectCandidate: (index: number) => void
  beginStroke: (point: Point, mode: BrushMode, radius: number) => void
  extendStroke: (point: Point) => void
  endStroke: () => void
  undo: () => void
  redo: () => void
  /** Clear the selection, undoably. */
  clear: () => void
  /** Discard the session and its history (reject, accept, or a new image). */
  reset: () => void
  /** Trace the current mask into annotation geometry. Does not reset. */
  accept: () => Promise<AcceptedSelection>
  dismissError: () => void
}

export function useSmartSelect(
  imageId: number | null,
  imageWidth: number,
  imageHeight: number,
  service: SmartSelectService = aiSegmentationService,
): SmartSelect {
  const [snapshot, setSnapshot] = useState<SmartSelectSnapshot>(EMPTY_SNAPSHOT)
  // Mirrors `snapshot` synchronously, so rapid actions never read a stale one.
  const snapshotRef = useRef(snapshot)
  const undoStack = useRef<SmartSelectSnapshot[]>([])
  const redoStack = useRef<SmartSelectSnapshot[]>([])
  const [historyVersion, setHistoryVersion] = useState(0)

  const cache = useRef(new Map<string, SegmentationResult>())
  const abortRef = useRef<AbortController | null>(null)
  const [result, setResult] = useState<SegmentationResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const liveStroke = useRef<{ stroke: BrushStroke; mask: BinaryMask } | null>(null)
  const [liveVersion, setLiveVersion] = useState(0)

  const show = useCallback((next: SmartSelectSnapshot) => {
    snapshotRef.current = next
    setSnapshot(next)
  }, [])

  const commit = useCallback(
    (next: SmartSelectSnapshot) => {
      undoStack.current = [...undoStack.current.slice(-MAX_HISTORY + 1), snapshotRef.current]
      redoStack.current = []
      setHistoryVersion((version) => version + 1)
      show(next)
    },
    [show],
  )

  const reset = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    liveStroke.current = null
    undoStack.current = []
    redoStack.current = []
    setHistoryVersion((version) => version + 1)
    show(EMPTY_SNAPSHOT)
    setResult(null)
    setLoading(false)
    setError(null)
  }, [show])

  // A session and its cached results belong to one image.
  useEffect(() => {
    cache.current.clear()
    reset()
  }, [imageId, imageWidth, imageHeight, reset])

  useEffect(() => () => abortRef.current?.abort(), [])

  // --- Ask the model whenever the prompt changes -------------------------
  const prompt = useMemo(
    () => ({ points: snapshot.points, box: snapshot.box }),
    [snapshot.points, snapshot.box],
  )
  const key = useMemo(() => promptKey(prompt), [prompt])

  useEffect(() => {
    if (imageId === null || !hasPrompt(prompt)) {
      abortRef.current?.abort()
      abortRef.current = null
      setLoading(false)
      setResult(null)
      return
    }
    const cached = cache.current.get(key)
    if (cached) {
      abortRef.current?.abort()
      abortRef.current = null
      setLoading(false)
      setError(null)
      setResult(cached)
      return
    }

    // A newer prompt supersedes the one in flight rather than queueing.
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    setLoading(true)
    setError(null)
    service
      .segment(imageId, prompt, { signal: controller.signal })
      .then((next) => {
        cache.current.set(key, next)
        if (abortRef.current === controller) setResult(next)
      })
      .catch((cause: unknown) => {
        if (cause instanceof AbortedError) return
        if (abortRef.current === controller) setError(describeSegmentationError(cause))
      })
      .finally(() => {
        if (abortRef.current === controller) {
          abortRef.current = null
          setLoading(false)
        }
      })
  }, [imageId, key, prompt, service])

  // --- The mask the user sees -------------------------------------------
  const candidates = useMemo(() => result?.candidates ?? [], [result])
  const candidateIndex = Math.min(snapshot.candidateIndex, Math.max(candidates.length - 1, 0))
  const baseMask = candidates[candidateIndex]?.mask ?? null

  const committedMask = useMemo(() => {
    if (imageWidth <= 0 || imageHeight <= 0) return null
    if (!baseMask && snapshot.strokes.length === 0) return null
    return composeMask(baseMask, snapshot.strokes, imageWidth, imageHeight)
  }, [baseMask, snapshot.strokes, imageWidth, imageHeight])

  // --- Actions ------------------------------------------------------------
  const addPoint = useCallback(
    (point: SmartBoxPoint) => {
      if (liveStroke.current) return
      const current = snapshotRef.current
      commit({ ...current, points: [...current.points, point], candidateIndex: 0 })
    },
    [commit],
  )

  const setBox = useCallback(
    (box: PixelRect) => {
      if (liveStroke.current) return
      commit({ ...snapshotRef.current, box, candidateIndex: 0 })
    },
    [commit],
  )

  const selectCandidate = useCallback(
    (index: number) => {
      const current = snapshotRef.current
      if (index === current.candidateIndex) return
      commit({ ...current, candidateIndex: index })
    },
    [commit],
  )

  const beginStroke = useCallback(
    (point: Point, mode: BrushMode, radius: number) => {
      if (imageWidth <= 0 || imageHeight <= 0) return
      // Paint on a private copy; the stroke is committed as one undo step.
      const mask = committedMask ? cloneMask(committedMask) : createMask(imageWidth, imageHeight)
      stampCircle(mask, point, radius, mode)
      liveStroke.current = { stroke: { mode, radius, points: [point] }, mask }
      setLiveVersion((version) => version + 1)
    },
    [committedMask, imageWidth, imageHeight],
  )

  const extendStroke = useCallback((point: Point) => {
    const live = liveStroke.current
    if (!live) return
    const last = live.stroke.points[live.stroke.points.length - 1]
    stampSegment(live.mask, last, point, live.stroke.radius, live.stroke.mode)
    live.stroke.points.push(point)
    setLiveVersion((version) => version + 1)
  }, [])

  const endStroke = useCallback(() => {
    const live = liveStroke.current
    if (!live) return
    liveStroke.current = null
    const current = snapshotRef.current
    commit({ ...current, strokes: [...current.strokes, live.stroke] })
    setLiveVersion((version) => version + 1)
  }, [commit])

  const undo = useCallback(() => {
    if (liveStroke.current) return
    const previous = undoStack.current.pop()
    if (!previous) return
    redoStack.current = [...redoStack.current, snapshotRef.current]
    setHistoryVersion((version) => version + 1)
    show(previous)
  }, [show])

  const redo = useCallback(() => {
    if (liveStroke.current) return
    const next = redoStack.current.pop()
    if (!next) return
    undoStack.current = [...undoStack.current, snapshotRef.current]
    setHistoryVersion((version) => version + 1)
    show(next)
  }, [show])

  const isEmpty =
    snapshot.points.length === 0 && snapshot.box === null && snapshot.strokes.length === 0

  const clear = useCallback(() => {
    const current = snapshotRef.current
    if (current.points.length === 0 && current.box === null && current.strokes.length === 0) return
    commit(EMPTY_SNAPSHOT)
  }, [commit])

  const accept = useCallback(async (): Promise<AcceptedSelection> => {
    if (imageId === null) throw new Error('No image is open.')
    if (loading) throw new Error('Smart Select is still working. Accept once the mask appears.')
    if (!committedMask || !maskBounds(committedMask)) {
      throw new Error('Nothing is selected yet. Click on the object first.')
    }
    const traced = await service.polygonize(imageId, committedMask)
    return {
      polygon: traced.polygon,
      bbox: { x1: traced.bbox[0], y1: traced.bbox[1], x2: traced.bbox[2], y2: traced.bbox[3] },
      area: traced.area,
      parts: traced.parts,
    }
  }, [imageId, loading, committedMask, service])

  const dismissError = useCallback(() => setError(null), [])

  const mask = liveStroke.current?.mask ?? committedMask
  const hasSelection =
    baseMask !== null || snapshot.strokes.some((stroke) => stroke.mode === 'add')

  return useMemo(
    () => ({
      snapshot,
      candidates,
      candidateIndex,
      result,
      mask,
      maskVersion: liveVersion,
      loading,
      error,
      isEmpty,
      hasSelection,
      canUndo: undoStack.current.length > 0,
      canRedo: redoStack.current.length > 0,
      addPoint,
      setBox,
      selectCandidate,
      beginStroke,
      extendStroke,
      endStroke,
      undo,
      redo,
      clear,
      reset,
      accept,
      dismissError,
    }),
    // historyVersion refreshes canUndo/canRedo, which live in refs.
    [
      snapshot, candidates, candidateIndex, result, mask, liveVersion, loading, error,
      isEmpty, hasSelection, historyVersion, addPoint, setBox, selectCandidate,
      beginStroke, extendStroke, endStroke, undo, redo, clear, reset, accept, dismissError,
    ],
  )
}
