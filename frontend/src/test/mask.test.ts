/** Mask maths for Smart Select: RLE, brush strokes and overlay rendering. */

import { describe, expect, it } from 'vitest'

import {
  applyStroke,
  composeMask,
  createMask,
  decodeRle,
  encodeRle,
  hexToRgb,
  maskArea,
  maskBounds,
  renderMaskOverlay,
  stampCircle,
} from '../utils/mask'

describe('run-length encoding', () => {
  it('matches the backend format: row-major, starting with a zero run', () => {
    const mask = createMask(3, 2)
    mask.data.set([1, 1, 0, 0, 0, 1])
    // Same fixture as backend/tests/test_smart_select.py.
    expect(encodeRle(mask)).toEqual({ size: [2, 3], counts: [0, 2, 3, 1] })
  })

  it('round-trips arbitrary masks', () => {
    const mask = createMask(37, 23)
    for (let i = 0; i < mask.data.length; i += 1) mask.data[i] = (i * 7919) % 3 === 0 ? 1 : 0
    const decoded = decodeRle(encodeRle(mask))
    expect(decoded.width).toBe(37)
    expect(decoded.height).toBe(23)
    expect(Array.from(decoded.data)).toEqual(Array.from(mask.data))
  })

  it('rejects run lengths that do not cover the mask', () => {
    expect(() => decodeRle({ size: [2, 2], counts: [1, 1] })).toThrow(/do not match/)
    expect(() => decodeRle({ size: [2, 2], counts: [9] })).toThrow(/do not match/)
    expect(() => decodeRle({ size: [0, 2], counts: [] })).toThrow(/positive/)
  })
})

describe('brush strokes', () => {
  it('stamps a filled circle of about the right area', () => {
    const mask = createMask(100, 100)
    stampCircle(mask, { x: 50, y: 50 }, 10, 'add')
    expect(maskArea(mask)).toBeGreaterThan(Math.PI * 100 * 0.9)
    expect(maskArea(mask)).toBeLessThan(Math.PI * 100 * 1.1)
    expect(maskBounds(mask)).toEqual({ x1: 40, y1: 40, x2: 60, y2: 60 })
  })

  it('paints a continuous line with no gaps, and the eraser removes it', () => {
    const mask = createMask(100, 20)
    applyStroke(mask, { mode: 'add', radius: 2, points: [{ x: 5, y: 10 }, { x: 95, y: 10 }] })
    for (let x = 5; x < 95; x += 1) expect(mask.data[10 * 100 + x]).toBe(1)

    applyStroke(mask, { mode: 'erase', radius: 3, points: [{ x: 50, y: 10 }] })
    expect(mask.data[10 * 100 + 50]).toBe(0)
    expect(mask.data[10 * 100 + 20]).toBe(1)
  })

  it('ignores the parts of a stroke outside the image', () => {
    const mask = createMask(10, 10)
    applyStroke(mask, { mode: 'add', radius: 5, points: [{ x: -3, y: -3 }] })
    // Only pixel (0,0) has its centre (0.5, 0.5) within 5px of (-3, -3).
    expect(maskBounds(mask)).toEqual({ x1: 0, y1: 0, x2: 1, y2: 1 })
  })

  it('composes model output with strokes without mutating the model mask', () => {
    const base = createMask(20, 20)
    base.data.fill(1, 0, 20) // top row
    const composed = composeMask(
      base,
      [{ mode: 'add', radius: 1, points: [{ x: 10.5, y: 10.5 }] }],
      20,
      20,
    )
    expect(composed.data[10 * 20 + 10]).toBe(1)
    expect(composed.data[5]).toBe(1)
    expect(base.data[10 * 20 + 10]).toBe(0)
  })
})

describe('overlay rendering', () => {
  it('downsamples large masks but keeps the aspect ratio', () => {
    const mask = createMask(4000, 10)
    const overlay = renderMaskOverlay(mask, [255, 0, 0], { maxSide: 1600 })
    expect(overlay.width).toBe(1600)
    expect(overlay.height).toBe(4)
    expect(overlay.pixels.length).toBe(1600 * 4 * 4)
  })

  it('draws a translucent fill with an opaque outline', () => {
    const mask = createMask(10, 10)
    for (let y = 2; y < 8; y += 1) for (let x = 2; x < 8; x += 1) mask.data[y * 10 + x] = 1
    const { pixels } = renderMaskOverlay(mask, [0, 128, 255], { fillAlpha: 100 })
    const alphaAt = (x: number, y: number) => pixels[(y * 10 + x) * 4 + 3]
    expect(alphaAt(0, 0)).toBe(0) // unselected
    expect(alphaAt(2, 5)).toBe(255) // outline
    expect(alphaAt(5, 5)).toBe(100) // interior
    expect(pixels[(5 * 10 + 5) * 4 + 1]).toBe(128)
  })

  it('parses class colours', () => {
    expect(hexToRgb('#ff3b30')).toEqual([255, 59, 48])
    expect(hexToRgb('not a colour')).toEqual([10, 132, 255])
  })
})
