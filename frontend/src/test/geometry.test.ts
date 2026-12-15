/**
 * Canvas coordinate tests.
 *
 * The critical property: a box drawn on screen must map to the same ORIGINAL
 * IMAGE pixels regardless of zoom, pan or viewport size.
 */

import { describe, expect, it } from 'vitest'

import {
  clampBoxToImage,
  fitToViewport,
  handlePositions,
  hitTestBox,
  hitTestHandle,
  imageToScreen,
  isBoxUsable,
  isPointInBox,
  moveBox,
  normaliseBox,
  resizeBox,
  screenToImage,
  zoomAt,
} from '../utils/geometry'
import type { EditableBox } from '../types'

const box = (overrides: Partial<EditableBox> = {}): EditableBox => ({
  id: null,
  key: 'k1',
  classLabelId: 1,
  x1: 100,
  y1: 100,
  x2: 300,
  y2: 250,
  ...overrides,
})

describe('coordinate transforms', () => {
  it('round-trips image -> screen -> image', () => {
    const view = { scale: 2.5, offsetX: 40, offsetY: -18 }
    const original = { x: 123.5, y: 456.25 }
    const restored = screenToImage(imageToScreen(original, view), view)

    expect(restored.x).toBeCloseTo(original.x, 9)
    expect(restored.y).toBeCloseTo(original.y, 9)
  })

  it('produces identical image coordinates at any zoom level', () => {
    // The same physical screen point, viewed through different transforms,
    // must resolve to the same image pixel when the transforms describe the
    // same view of the image.
    const screenPoint = { x: 300, y: 200 }
    const atOneX = screenToImage(screenPoint, { scale: 1, offsetX: 0, offsetY: 0 })
    expect(atOneX).toEqual({ x: 300, y: 200 })

    const zoomed = { scale: 4, offsetX: 0, offsetY: 0 }
    expect(screenToImage({ x: 1200, y: 800 }, zoomed)).toEqual({ x: 300, y: 200 })
  })

  it('keeps the point under the cursor fixed while zooming', () => {
    const view = { scale: 1, offsetX: 0, offsetY: 0 }
    const anchor = { x: 250, y: 180 }
    const before = screenToImage(anchor, view)

    const zoomed = zoomAt(view, anchor, 2.0)
    const after = screenToImage(anchor, zoomed)

    expect(after.x).toBeCloseTo(before.x, 6)
    expect(after.y).toBeCloseTo(before.y, 6)
    expect(zoomed.scale).toBe(2)
  })

  it('clamps zoom to sane limits', () => {
    let view = { scale: 1, offsetX: 0, offsetY: 0 }
    for (let i = 0; i < 100; i += 1) view = zoomAt(view, { x: 0, y: 0 }, 2)
    expect(view.scale).toBeLessThanOrEqual(40)

    for (let i = 0; i < 200; i += 1) view = zoomAt(view, { x: 0, y: 0 }, 0.5)
    expect(view.scale).toBeGreaterThanOrEqual(0.02)
  })

  it('fits an image into a viewport and centres it', () => {
    const view = fitToViewport(1000, 500, 800, 600, 0)
    expect(view.scale).toBe(0.8) // width-limited
    expect(view.offsetX).toBe(0)
    expect(view.offsetY).toBe((600 - 500 * 0.8) / 2)
  })

  it('survives a degenerate viewport without dividing by zero', () => {
    expect(fitToViewport(0, 0, 800, 600)).toEqual({ scale: 1, offsetX: 0, offsetY: 0 })
  })
})

describe('box normalisation', () => {
  it('orders corners drawn in any direction', () => {
    const dragged = normaliseBox({ x1: 300, y1: 250, x2: 100, y2: 100 })
    expect(dragged).toEqual({ x1: 100, y1: 100, x2: 300, y2: 250 })
  })

  it('clamps to the image bounds', () => {
    const clamped = clampBoxToImage(box({ x1: -40, y1: -10, x2: 900, y2: 700 }), 640, 480)
    expect(clamped.x1).toBe(0)
    expect(clamped.y1).toBe(0)
    expect(clamped.x2).toBe(640)
    expect(clamped.y2).toBe(480)
  })

  it('rejects a box too small to be intentional', () => {
    expect(isBoxUsable(box({ x1: 10, y1: 10, x2: 11, y2: 11 }))).toBe(false)
    expect(isBoxUsable(box())).toBe(true)
  })
})

describe('hit testing', () => {
  it('detects a point inside a box', () => {
    expect(isPointInBox({ x: 200, y: 180 }, box())).toBe(true)
    expect(isPointInBox({ x: 50, y: 50 }, box())).toBe(false)
  })

  it('returns the topmost box when they overlap', () => {
    const lower = box({ key: 'lower' })
    const upper = box({ key: 'upper' })
    expect(hitTestBox({ x: 200, y: 180 }, [lower, upper])?.key).toBe('upper')
  })

  it('returns null when nothing is hit', () => {
    expect(hitTestBox({ x: 5, y: 5 }, [box()])).toBeNull()
  })

  it('finds resize handles in screen space at any zoom', () => {
    const view = { scale: 3, offsetX: 25, offsetY: 10 }
    const corner = imageToScreen({ x: 100, y: 100 }, view)

    expect(hitTestHandle(corner, box(), view)).toBe('nw')
    expect(hitTestHandle({ x: corner.x + 200, y: corner.y + 200 }, box(), view)).toBeNull()
  })

  it('exposes all eight handles', () => {
    expect(Object.keys(handlePositions(box()))).toHaveLength(8)
    expect(handlePositions(box()).se).toEqual({ x: 300, y: 250 })
  })
})

describe('box editing', () => {
  it('resizes from the dragged handle only', () => {
    const resized = resizeBox(box(), 'se', { x: 400, y: 400 })
    expect(resized.x1).toBe(100) // opposite corner is untouched
    expect(resized.y1).toBe(100)
    expect(resized.x2).toBe(400)
    expect(resized.y2).toBe(400)
  })

  it('resizes a single edge for a side handle', () => {
    const resized = resizeBox(box(), 'n', { x: 999, y: 40 })
    expect(resized.y1).toBe(40)
    expect(resized.x1).toBe(100) // x is unaffected by a north handle
    expect(resized.x2).toBe(300)
  })

  it('moves a box without changing its size', () => {
    const moved = moveBox(box(), 50, -30, 640, 480)
    expect(moved.x1).toBe(150)
    expect(moved.y1).toBe(70)
    expect(moved.x2 - moved.x1).toBe(200)
    expect(moved.y2 - moved.y1).toBe(150)
  })

  it('stops a moved box at the image edge instead of squashing it', () => {
    const moved = moveBox(box(), 10_000, 10_000, 640, 480)
    expect(moved.x2).toBe(640)
    expect(moved.y2).toBe(480)
    expect(moved.x2 - moved.x1).toBe(200) // size preserved
    expect(moved.y2 - moved.y1).toBe(150)
  })
})
