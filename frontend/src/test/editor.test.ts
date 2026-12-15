/** Annotation editor tests: creation, editing, undo/redo and the save payload. */

import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { isSuggestion, useAnnotationEditor } from '../hooks/useAnnotationEditor'
import type { Annotation } from '../types'

const IMAGE_WIDTH = 640
const IMAGE_HEIGHT = 480

const serverAnnotation = (overrides: Partial<Annotation> = {}): Annotation => ({
  id: 1,
  image_id: 1,
  class_label_id: 7,
  class_name: 'pregnancy_test_kit',
  class_index: 0,
  color: '#ff3b30',
  x1: 100,
  y1: 100,
  x2: 300,
  y2: 250,
  source: 'manual',
  confidence: null,
  created_at: '2026-09-14T00:00:00Z',
  ...overrides,
})

function setup() {
  return renderHook(() => useAnnotationEditor(IMAGE_WIDTH, IMAGE_HEIGHT))
}

describe('creating boxes', () => {
  it('adds a box and selects it', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })

    expect(result.current.boxes).toHaveLength(1)
    expect(result.current.selectedKey).toBe(result.current.boxes[0].key)
    expect(result.current.isDirty).toBe(true)
  })

  it('ignores a stray click that produces a one-pixel box', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 50, y1: 50, x2: 50.5, y2: 50.5 })
    })

    expect(result.current.boxes).toHaveLength(0)
    expect(result.current.isDirty).toBe(false)
  })

  it('clamps a new box to the image bounds', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: -50, y1: -50, x2: 900, y2: 900 })
    })

    const created = result.current.boxes[0]
    expect(created.x1).toBe(0)
    expect(created.x2).toBe(IMAGE_WIDTH)
    expect(created.y2).toBe(IMAGE_HEIGHT)
  })
})

describe('editing boxes', () => {
  it('updates coordinates', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    const key = result.current.boxes[0].key

    act(() => {
      result.current.updateBox(key, { x1: 20, y1: 25 })
    })
    expect(result.current.boxes[0].x1).toBe(20)
    expect(result.current.boxes[0].y1).toBe(25)
  })

  it('changes a box class without moving it', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    const key = result.current.boxes[0].key

    act(() => {
      result.current.setBoxClass(key, 99)
    })
    expect(result.current.boxes[0].classLabelId).toBe(99)
    expect(result.current.boxes[0].x1).toBe(10)
  })

  it('deletes a box and clears the selection', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    const key = result.current.boxes[0].key

    act(() => {
      result.current.deleteBox(key)
    })
    expect(result.current.boxes).toHaveLength(0)
    expect(result.current.selectedKey).toBeNull()
  })
})

describe('undo and redo', () => {
  it('undoes a creation', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    expect(result.current.canUndo).toBe(true)

    act(() => result.current.undo())
    expect(result.current.boxes).toHaveLength(0)
  })

  it('redoes an undone creation', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    act(() => result.current.undo())
    expect(result.current.canRedo).toBe(true)

    act(() => result.current.redo())
    expect(result.current.boxes).toHaveLength(1)
  })

  it('undoes a deletion', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    const key = result.current.boxes[0].key
    act(() => result.current.deleteBox(key))
    act(() => result.current.undo())

    expect(result.current.boxes).toHaveLength(1)
  })

  it('treats a whole drag as one undo step', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    const key = result.current.boxes[0].key

    // Intermediate drag frames pass commit:false and must not each push history.
    act(() => {
      result.current.updateBox(key, { x1: 12 }, { commit: false })
      result.current.updateBox(key, { x1: 14 }, { commit: false })
      result.current.updateBox(key, { x1: 16 }, { commit: false })
    })
    act(() => result.current.undo())

    // One undo returns to the state before the box was created.
    expect(result.current.boxes).toHaveLength(0)
  })

  it('does nothing when there is no history', () => {
    const { result } = setup()
    expect(result.current.canUndo).toBe(false)
    act(() => result.current.undo())
    expect(result.current.boxes).toHaveLength(0)
  })
})

describe('loading and saving', () => {
  it('loads server annotations as a clean state', () => {
    const { result } = setup()
    act(() => {
      result.current.reset([serverAnnotation(), serverAnnotation({ id: 2, x1: 400 })])
    })

    expect(result.current.boxes).toHaveLength(2)
    expect(result.current.isDirty).toBe(false)
    expect(result.current.canUndo).toBe(false)
  })

  it('builds a save payload in image pixels', () => {
    const { result } = setup()
    act(() => {
      result.current.reset([serverAnnotation()])
    })

    expect(result.current.toPayload()).toEqual([
      { class_label_id: 7, x1: 100, y1: 100, x2: 300, y2: 250 },
    ])
  })

  it('clears the dirty flag once saved', () => {
    const { result } = setup()
    act(() => {
      result.current.addBox({ classLabelId: 7, x1: 10, y1: 10, x2: 110, y2: 90 })
    })
    expect(result.current.isDirty).toBe(true)

    act(() => result.current.markSaved())
    expect(result.current.isDirty).toBe(false)
  })

  it('omits degenerate boxes from the payload', () => {
    const { result } = setup()
    act(() => {
      result.current.reset([serverAnnotation()])
    })
    const key = result.current.boxes[0].key

    act(() => {
      result.current.updateBox(key, { x2: 100.1 }) // collapsed to ~zero width
    })
    expect(result.current.toPayload()).toHaveLength(0)
  })
})


describe('assisted labelling', () => {
  const suggestion = (overrides: Partial<Annotation> = {}) =>
    serverAnnotation({ source: 'model', confidence: 0.87, ...overrides })

  it('identifies unconfirmed suggestions', () => {
    const { result } = setup()
    act(() => result.current.loadSuggestions([suggestion()]))

    expect(isSuggestion(result.current.boxes[0])).toBe(true)
    expect(result.current.suggestionCount).toBe(1)
  })

  it('treats copied boxes as suggestions too', () => {
    const { result } = setup()
    act(() => result.current.loadSuggestions([suggestion({ source: 'copy', confidence: null })]))

    expect(result.current.suggestionCount).toBe(1)
  })

  it('marks the editor dirty so suggestions must be confirmed', () => {
    const { result } = setup()
    act(() => result.current.loadSuggestions([suggestion()]))

    // Unlike reset(), loading suggestions is an unsaved change.
    expect(result.current.isDirty).toBe(true)
  })

  it('confirms suggestions when saved', () => {
    const { result } = setup()
    act(() => result.current.loadSuggestions([suggestion(), suggestion({ id: 2 })]))
    expect(result.current.suggestionCount).toBe(2)

    act(() => result.current.markSaved())

    expect(result.current.suggestionCount).toBe(0)
    expect(result.current.boxes.every((box) => box.source === 'manual')).toBe(true)
  })

  it('confirms a single suggestion the moment the user edits it', () => {
    const { result } = setup()
    act(() => result.current.loadSuggestions([suggestion(), suggestion({ id: 2 })]))
    const key = result.current.boxes[0].key

    act(() => result.current.updateBox(key, { x1: 130 }))

    // The touched box is now the user's own; the untouched one still needs review.
    expect(result.current.boxes[0].source).toBe('manual')
    expect(result.current.suggestionCount).toBe(1)
  })

  it('can undo a whole batch of suggestions', () => {
    const { result } = setup()
    act(() => result.current.reset([serverAnnotation()]))
    act(() => result.current.loadSuggestions([suggestion(), suggestion({ id: 2 })]))
    expect(result.current.boxes).toHaveLength(2)

    act(() => result.current.undo())

    // Back to the single human-drawn box.
    expect(result.current.boxes).toHaveLength(1)
    expect(result.current.boxes[0].source).toBe('manual')
  })

  it('includes suggestions in the save payload', () => {
    const { result } = setup()
    act(() => result.current.loadSuggestions([suggestion()]))

    // The payload carries no source, so the backend records them as manual.
    expect(result.current.toPayload()).toEqual([
      { class_label_id: 7, x1: 100, y1: 100, x2: 300, y2: 250 },
    ])
  })

  it('reports no suggestions for ordinary loaded annotations', () => {
    const { result } = setup()
    act(() => result.current.reset([serverAnnotation()]))

    expect(result.current.suggestionCount).toBe(0)
    expect(result.current.isDirty).toBe(false)
  })
})
