/**
 * Pure binary-mask maths for Smart Select.
 *
 * Masks live in ORIGINAL IMAGE PIXELS, exactly like boxes: one byte per image
 * pixel, row-major. The view transform is applied only when the rendered
 * overlay is drawn, so a mask stays aligned under any zoom or pan.
 *
 * The RLE format matches `backend/app/utils/masks.py`: `size` is
 * [height, width], `counts` alternates runs of 0 and 1 starting with zeros.
 */

import type { RleMask } from '../types'
import type { Point } from './geometry'

export interface BinaryMask {
  width: number
  height: number
  /** 1 = selected, 0 = not. Length width * height, row-major. */
  data: Uint8Array
}

export type BrushMode = 'add' | 'erase'

/** One continuous brush or eraser drag, in image pixels. */
export interface BrushStroke {
  mode: BrushMode
  /** Radius in image pixels. */
  radius: number
  points: Point[]
}

export function createMask(width: number, height: number): BinaryMask {
  return { width, height, data: new Uint8Array(width * height) }
}

export function cloneMask(mask: BinaryMask): BinaryMask {
  return { width: mask.width, height: mask.height, data: mask.data.slice() }
}

export function decodeRle(rle: RleMask): BinaryMask {
  const [height, width] = rle.size
  if (!(height > 0 && width > 0)) throw new Error('Mask size must be positive')
  const mask = createMask(width, height)
  let offset = 0
  let value = 0
  for (const count of rle.counts) {
    if (count < 0 || offset + count > mask.data.length) {
      throw new Error('Mask run lengths do not match its size')
    }
    if (value === 1) mask.data.fill(1, offset, offset + count)
    offset += count
    value ^= 1
  }
  if (offset !== mask.data.length) throw new Error('Mask run lengths do not match its size')
  return mask
}

export function encodeRle(mask: BinaryMask): RleMask {
  const counts: number[] = []
  let current = 0
  let run = 0
  const { data } = mask
  for (let index = 0; index < data.length; index += 1) {
    const value = data[index] ? 1 : 0
    if (value === current) {
      run += 1
    } else {
      counts.push(run)
      current = value
      run = 1
    }
  }
  counts.push(run)
  return { size: [mask.height, mask.width], counts }
}

export function maskArea(mask: BinaryMask): number {
  let area = 0
  for (let index = 0; index < mask.data.length; index += 1) area += mask.data[index]
  return area
}

/** Pixel-corner bounds of the selection, or null when nothing is selected. */
export function maskBounds(
  mask: BinaryMask,
): { x1: number; y1: number; x2: number; y2: number } | null {
  let minX = mask.width
  let minY = mask.height
  let maxX = -1
  let maxY = -1
  for (let y = 0; y < mask.height; y += 1) {
    const row = y * mask.width
    for (let x = 0; x < mask.width; x += 1) {
      if (!mask.data[row + x]) continue
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
  }
  return maxX < 0 ? null : { x1: minX, y1: minY, x2: maxX + 1, y2: maxY + 1 }
}

/** Paint or erase a filled circle. A pixel is inside when its centre is. */
export function stampCircle(mask: BinaryMask, center: Point, radius: number, mode: BrushMode): void {
  const value = mode === 'add' ? 1 : 0
  const r = Math.max(radius, 0.5)
  const rowStart = Math.max(0, Math.ceil(center.y - r - 0.5))
  const rowEnd = Math.min(mask.height - 1, Math.floor(center.y + r - 0.5))
  for (let row = rowStart; row <= rowEnd; row += 1) {
    const dy = row + 0.5 - center.y
    const half = Math.sqrt(Math.max(r * r - dy * dy, 0))
    const colStart = Math.max(0, Math.ceil(center.x - half - 0.5))
    const colEnd = Math.min(mask.width - 1, Math.floor(center.x + half - 0.5))
    if (colEnd < colStart) continue
    const offset = row * mask.width
    mask.data.fill(value, offset + colStart, offset + colEnd + 1)
  }
}

/** Paint a straight brush segment, stamping closely enough to leave no gaps. */
export function stampSegment(
  mask: BinaryMask,
  from: Point,
  to: Point,
  radius: number,
  mode: BrushMode,
): void {
  const distance = Math.hypot(to.x - from.x, to.y - from.y)
  const spacing = Math.max(radius / 3, 0.5)
  const steps = Math.max(1, Math.ceil(distance / spacing))
  for (let step = 0; step <= steps; step += 1) {
    const t = step / steps
    stampCircle(mask, { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t }, radius, mode)
  }
}

/** Apply a whole stroke to a mask in place. */
export function applyStroke(mask: BinaryMask, stroke: BrushStroke): void {
  const [first, ...rest] = stroke.points
  if (!first) return
  if (rest.length === 0) {
    stampCircle(mask, first, stroke.radius, stroke.mode)
    return
  }
  let previous = first
  for (const point of rest) {
    stampSegment(mask, previous, point, stroke.radius, stroke.mode)
    previous = point
  }
}

/**
 * The mask the user sees: the model's candidate with every manual stroke
 * replayed on top. Keeping strokes separate from the model output is what lets
 * a new click regenerate the mask without discarding hand corrections.
 */
export function composeMask(
  base: BinaryMask | null,
  strokes: BrushStroke[],
  width: number,
  height: number,
): BinaryMask {
  const mask = base ? cloneMask(base) : createMask(width, height)
  for (const stroke of strokes) applyStroke(mask, stroke)
  return mask
}

export function hexToRgb(hex: string): [number, number, number] {
  const match = /^#?([0-9a-f]{6})$/i.exec(hex.trim())
  if (!match) return [10, 132, 255]
  const value = Number.parseInt(match[1], 16)
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255]
}

export interface MaskOverlay {
  width: number
  height: number
  /** RGBA pixels, ready for `new ImageData(pixels, width, height)`. */
  pixels: Uint8ClampedArray
}

/**
 * Rasterise a mask as a translucent fill with an opaque outline.
 *
 * Large photos are rendered at most `maxSide` pixels across; the canvas then
 * stretches the overlay back over the full image, so alignment is unaffected
 * and redrawing during a brush drag stays cheap.
 */
export function renderMaskOverlay(
  mask: BinaryMask,
  color: [number, number, number],
  { maxSide = 1600, fillAlpha = 110 }: { maxSide?: number; fillAlpha?: number } = {},
): MaskOverlay {
  const scale = Math.min(1, maxSide / Math.max(mask.width, mask.height))
  const width = Math.max(1, Math.round(mask.width * scale))
  const height = Math.max(1, Math.round(mask.height * scale))

  const columns = new Uint32Array(width)
  for (let x = 0; x < width; x += 1) {
    columns[x] = Math.min(mask.width - 1, Math.floor(((x + 0.5) * mask.width) / width))
  }

  const selected = new Uint8Array(width * height)
  for (let y = 0; y < height; y += 1) {
    const sourceRow = Math.min(mask.height - 1, Math.floor(((y + 0.5) * mask.height) / height))
    const sourceOffset = sourceRow * mask.width
    const offset = y * width
    for (let x = 0; x < width; x += 1) selected[offset + x] = mask.data[sourceOffset + columns[x]]
  }

  const pixels = new Uint8ClampedArray(width * height * 4)
  const [r, g, b] = color
  for (let y = 0; y < height; y += 1) {
    const offset = y * width
    for (let x = 0; x < width; x += 1) {
      const index = offset + x
      if (!selected[index]) continue
      const edge =
        x === 0 || y === 0 || x === width - 1 || y === height - 1 ||
        !selected[index - 1] || !selected[index + 1] ||
        !selected[index - width] || !selected[index + width]
      const p = index * 4
      pixels[p] = edge ? 255 : r
      pixels[p + 1] = edge ? 255 : g
      pixels[p + 2] = edge ? 255 : b
      pixels[p + 3] = edge ? 255 : fillAlpha
    }
  }
  return { width, height, pixels }
}
