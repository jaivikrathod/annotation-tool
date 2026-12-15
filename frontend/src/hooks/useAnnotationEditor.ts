/**
 * Annotation editing state with undo/redo and dirty tracking.
 *
 * Every mutation pushes the previous box list onto an undo stack, so Ctrl+Z /
 * Ctrl+Y work for creating, moving, resizing, reclassifying and deleting.
 */

import { useCallback, useMemo, useRef, useState } from 'react'

import type { Annotation, EditableBox } from '../types'
import {
  clampBoxToImage,
  isBoxUsable,
  nextBoxKey,
  polygonBounds,
  remapPolygon,
} from '../utils/geometry'

const MAX_HISTORY = 100

export interface AnnotationEditor {
  boxes: EditableBox[]
  selectedKey: string | null
  isDirty: boolean
  canUndo: boolean
  canRedo: boolean
  select: (key: string | null) => void
  addBox: (box: Omit<EditableBox, 'key' | 'id'>) => string | null
  updateBox: (key: string, changes: Partial<EditableBox>, options?: { commit?: boolean }) => void
  deleteBox: (key: string) => void
  setBoxClass: (key: string, classLabelId: number) => void
  undo: () => void
  redo: () => void
  /** Load boxes from the server, resetting history and the dirty flag. */
  reset: (annotations: Annotation[]) => void
  /**
   * Load model/copy suggestions. Unlike `reset` this marks the editor dirty,
   * because suggestions are only persisted as confirmed once the user saves.
   */
  loadSuggestions: (annotations: Annotation[]) => void
  /** How many boxes are still unconfirmed suggestions. */
  suggestionCount: number
  /** Mark the current state as saved without changing the boxes. */
  markSaved: () => void
  /** The payload to send to PUT /api/images/{id}/annotations. */
  toPayload: () => {
    class_label_id: number
    x1: number
    y1: number
    x2: number
    y2: number
    polygon?: number[][]
  }[]
}

export function toEditableBoxes(annotations: Annotation[]): EditableBox[] {
  return annotations.map((annotation) => ({
    id: annotation.id,
    key: nextBoxKey(),
    classLabelId: annotation.class_label_id,
    x1: annotation.x1,
    y1: annotation.y1,
    x2: annotation.x2,
    y2: annotation.y2,
    source: annotation.source,
    confidence: annotation.confidence,
    polygon: annotation.polygon ?? null,
  }))
}

/**
 * Keep a segmentation outline on its box after a move or resize.
 *
 * The outline is remapped from its OWN bounds rather than the previous box, so
 * a resize handle dragged through zero width cannot permanently flatten it:
 * while the box is degenerate the outline simply keeps its last good shape.
 */
export function withPolygonFollowingBox(box: EditableBox): EditableBox {
  if (!box.polygon || box.polygon.length < 3) return box
  if (box.x2 - box.x1 < 1 || box.y2 - box.y1 < 1) return box
  const bounds = polygonBounds(box.polygon)
  const aligned =
    Math.abs(bounds.x1 - box.x1) < 1e-6 && Math.abs(bounds.y1 - box.y1) < 1e-6 &&
    Math.abs(bounds.x2 - box.x2) < 1e-6 && Math.abs(bounds.y2 - box.y2) < 1e-6
  return aligned ? box : { ...box, polygon: remapPolygon(box.polygon, bounds, box) }
}

/** True for boxes a model or a copy produced that a human has not saved yet. */
export function isSuggestion(box: EditableBox): boolean {
  return box.source === 'model' || box.source === 'copy'
}

export function useAnnotationEditor(
  imageWidth: number,
  imageHeight: number,
): AnnotationEditor {
  const [boxes, setBoxes] = useState<EditableBox[]>([])
  const [selectedKey, setSelectedKey] = useState<string | null>(null)
  const [isDirty, setIsDirty] = useState(false)

  const undoStack = useRef<EditableBox[][]>([])
  const redoStack = useRef<EditableBox[][]>([])
  // Re-render when the stacks change, since refs alone do not trigger one.
  const [historyVersion, setHistoryVersion] = useState(0)

  const pushHistory = useCallback((previous: EditableBox[]) => {
    undoStack.current = [...undoStack.current.slice(-MAX_HISTORY + 1), previous]
    redoStack.current = []
    setHistoryVersion((version) => version + 1)
  }, [])

  const reset = useCallback((annotations: Annotation[]) => {
    setBoxes(toEditableBoxes(annotations))
    setSelectedKey(null)
    setIsDirty(false)
    undoStack.current = []
    redoStack.current = []
    setHistoryVersion((version) => version + 1)
  }, [])

  const markSaved = useCallback(() => {
    setIsDirty(false)
    // Saving is what promotes suggestions to confirmed annotations.
    setBoxes((current) =>
      current.map((box) => (isSuggestion(box) ? { ...box, source: 'manual' } : box)),
    )
  }, [])

  const loadSuggestions = useCallback(
    (annotations: Annotation[]) => {
      setBoxes((current) => {
        pushHistory(current)
        return toEditableBoxes(annotations)
      })
      setSelectedKey(null)
      // Dirty on purpose: the user must confirm these by saving.
      setIsDirty(true)
    },
    [pushHistory],
  )

  const addBox = useCallback(
    (box: Omit<EditableBox, 'key' | 'id'>): string | null => {
      const candidate: EditableBox = clampBoxToImage(
        { ...box, id: null, key: nextBoxKey() },
        imageWidth,
        imageHeight,
      )
      // A stray click should not create an invisible one-pixel box.
      if (!isBoxUsable(candidate)) return null

      setBoxes((current) => {
        pushHistory(current)
        return [...current, candidate]
      })
      setSelectedKey(candidate.key)
      setIsDirty(true)
      return candidate.key
    },
    [imageWidth, imageHeight, pushHistory],
  )

  const updateBox = useCallback(
    (key: string, changes: Partial<EditableBox>, options?: { commit?: boolean }) => {
      // During a drag, `commit` is false so the whole gesture is one undo step.
      setBoxes((current) => {
        if (options?.commit !== false) pushHistory(current)
        return current.map((box) =>
          box.key === key
            ? withPolygonFollowingBox(
                clampBoxToImage(
                  // Touching a suggestion makes it the user's own box.
                  { ...box, ...changes, source: 'manual' },
                  imageWidth,
                  imageHeight,
                ),
              )
            : box,
        )
      })
      setIsDirty(true)
    },
    [imageWidth, imageHeight, pushHistory],
  )

  const deleteBox = useCallback(
    (key: string) => {
      setBoxes((current) => {
        pushHistory(current)
        return current.filter((box) => box.key !== key)
      })
      setSelectedKey((selected) => (selected === key ? null : selected))
      setIsDirty(true)
    },
    [pushHistory],
  )

  const setBoxClass = useCallback(
    (key: string, classLabelId: number) => {
      setBoxes((current) => {
        pushHistory(current)
        return current.map((box) => (box.key === key ? { ...box, classLabelId } : box))
      })
      setIsDirty(true)
    },
    [pushHistory],
  )

  const undo = useCallback(() => {
    const previous = undoStack.current.pop()
    if (!previous) return
    setBoxes((current) => {
      redoStack.current = [...redoStack.current, current]
      return previous
    })
    setIsDirty(true)
    setSelectedKey(null)
    setHistoryVersion((version) => version + 1)
  }, [])

  const redo = useCallback(() => {
    const next = redoStack.current.pop()
    if (!next) return
    setBoxes((current) => {
      undoStack.current = [...undoStack.current, current]
      return next
    })
    setIsDirty(true)
    setSelectedKey(null)
    setHistoryVersion((version) => version + 1)
  }, [])

  const toPayload = useCallback(
    () =>
      boxes.filter(isBoxUsable).map((box) => ({
        class_label_id: box.classLabelId,
        x1: box.x1,
        y1: box.y1,
        x2: box.x2,
        y2: box.y2,
        // Omitted for plain boxes, so their payload is exactly as before.
        ...(box.polygon && box.polygon.length >= 3 ? { polygon: box.polygon } : {}),
      })),
    [boxes],
  )

  return useMemo(
    () => ({
      boxes,
      selectedKey,
      isDirty,
      canUndo: undoStack.current.length > 0,
      canRedo: redoStack.current.length > 0,
      select: setSelectedKey,
      addBox,
      updateBox,
      deleteBox,
      setBoxClass,
      undo,
      redo,
      reset,
      loadSuggestions,
      suggestionCount: boxes.filter(isSuggestion).length,
      markSaved,
      toPayload,
    }),
    // historyVersion is intentionally a dependency: it is what makes
    // canUndo/canRedo refresh when the ref-backed stacks change.
    [
      boxes, selectedKey, isDirty, historyVersion,
      addBox, updateBox, deleteBox, setBoxClass, undo, redo, reset,
      loadSuggestions, markSaved, toPayload,
    ],
  )
}
