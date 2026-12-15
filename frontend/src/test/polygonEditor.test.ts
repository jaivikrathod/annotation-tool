/** Segmentation annotations in the editor, and the coordinate helpers behind them. */

import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { useAnnotationEditor, withPolygonFollowingBox } from '../hooks/useAnnotationEditor'
import {
  polygonBounds,
  remapPolygon,
  screenLengthToImage,
  screenToImage,
  zoomAt,
} from '../utils/geometry'

const triangle = [[100, 100], [200, 100], [150, 200]]

describe('polygon geometry', () => {
  it('computes bounds and remaps between rectangles', () => {
    expect(polygonBounds(triangle)).toEqual({ x1: 100, y1: 100, x2: 200, y2: 200 })
    expect(
      remapPolygon(triangle, { x1: 100, y1: 100, x2: 200, y2: 200 }, { x1: 0, y1: 0, x2: 50, y2: 200 }),
    ).toEqual([[0, 0], [50, 0], [25, 200]])
  })

  it('converts a brush radius from screen to image pixels at any zoom', () => {
    expect(screenLengthToImage(12, { scale: 0.25, offsetX: 40, offsetY: 9 })).toBe(48)
    expect(screenLengthToImage(12, { scale: 4, offsetX: 0, offsetY: 0 })).toBe(3)
  })

  it('maps a click to the same image pixel after zooming and panning', () => {
    // Fit a 4000x3000 photo into a 1000px viewport, zoom in at the cursor, pan.
    let view = { scale: 0.25, offsetX: 0, offsetY: 125 }
    const target = { x: 2600, y: 1400 } // an image pixel
    const cursor = { x: target.x * view.scale + view.offsetX, y: target.y * view.scale + view.offsetY }
    view = zoomAt(view, cursor, 3.2)
    expect(screenToImage(cursor, view).x).toBeCloseTo(target.x, 6)
    view = { ...view, offsetX: view.offsetX - 137, offsetY: view.offsetY + 58 }
    const moved = { x: cursor.x - 137, y: cursor.y + 58 }
    const back = screenToImage(moved, view)
    expect(back.x).toBeCloseTo(target.x, 6)
    expect(back.y).toBeCloseTo(target.y, 6)
  })
})

describe('segmentation annotations in the editor', () => {
  it('saves the polygon with its box, and plain boxes exactly as before', () => {
    const { result } = renderHook(() => useAnnotationEditor(640, 480))
    act(() => {
      result.current.addBox({ classLabelId: 1, x1: 100, y1: 100, x2: 200, y2: 200, polygon: triangle })
      result.current.addBox({ classLabelId: 1, x1: 10, y1: 10, x2: 50, y2: 50 })
    })

    expect(result.current.toPayload()).toEqual([
      { class_label_id: 1, x1: 100, y1: 100, x2: 200, y2: 200, polygon: triangle },
      { class_label_id: 1, x1: 10, y1: 10, x2: 50, y2: 50 },
    ])
  })

  it('moves the outline with its box', () => {
    const { result } = renderHook(() => useAnnotationEditor(640, 480))
    let key: string | null = null
    act(() => {
      key = result.current.addBox({ classLabelId: 1, x1: 100, y1: 100, x2: 200, y2: 200, polygon: triangle })
    })
    const box = result.current.boxes[0]
    // The canvas passes the whole box (including the old polygon) when moving.
    act(() => result.current.updateBox(key!, { ...box, x1: 110, y1: 120, x2: 210, y2: 220 }))

    expect(result.current.boxes[0].polygon).toEqual([[110, 120], [210, 120], [160, 220]])
  })

  it('undo removes an accepted Smart Select annotation', () => {
    const { result } = renderHook(() => useAnnotationEditor(640, 480))
    act(() => {
      result.current.addBox({ classLabelId: 1, x1: 100, y1: 100, x2: 200, y2: 200, polygon: triangle })
    })
    expect(result.current.boxes).toHaveLength(1)
    act(() => result.current.undo())
    expect(result.current.boxes).toHaveLength(0)
    act(() => result.current.redo())
    expect(result.current.boxes[0].polygon).toEqual(triangle)
  })

  it('keeps the last good outline while a resize passes through zero width', () => {
    const base = { id: null, key: 'k', classLabelId: 1, polygon: triangle }
    const flat = withPolygonFollowingBox({ ...base, x1: 150, y1: 100, x2: 150.5, y2: 200 })
    expect(flat.polygon).toEqual(triangle)
    const regrown = withPolygonFollowingBox({ ...base, x1: 150, y1: 100, x2: 250, y2: 200 })
    expect(polygonBounds(regrown.polygon!)).toEqual({ x1: 150, y1: 100, x2: 250, y2: 200 })
  })

  it('loads polygons from the server', () => {
    const { result } = renderHook(() => useAnnotationEditor(640, 480))
    act(() =>
      result.current.reset([
        {
          id: 7, image_id: 1, class_label_id: 1, class_name: 'kit', class_index: 0, color: '#f00',
          x1: 100, y1: 100, x2: 200, y2: 200, source: 'manual', confidence: null,
          polygon: triangle, created_at: '',
        },
      ]),
    )
    expect(result.current.boxes[0].polygon).toEqual(triangle)
  })
})
