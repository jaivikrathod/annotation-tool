/**
 * Pure coordinate maths for the annotation canvas.
 *
 * THE INVARIANT: boxes are always stored in ORIGINAL IMAGE PIXELS. The view
 * transform (zoom + pan) is applied only when drawing and is inverted when
 * reading the mouse. This is why boxes stay correctly aligned no matter how
 * the user zooms, pans, or resizes the browser window.
 */

import type { EditableBox } from '../types'

export interface ViewTransform {
  /** Pixels on screen per pixel of the original image. */
  scale: number
  /** Screen-space offset of the image origin, in CSS pixels. */
  offsetX: number
  offsetY: number
}

export interface Point {
  x: number
  y: number
}

export type HandleId = 'nw' | 'ne' | 'se' | 'sw' | 'n' | 'e' | 's' | 'w'

/** Screen radius of a resize handle, in CSS pixels. */
export const HANDLE_SIZE = 8
/** Below this size in image pixels a drag is treated as a click, not a box. */
export const MIN_BOX_SIZE = 2

export const identityTransform: ViewTransform = { scale: 1, offsetX: 0, offsetY: 0 }

/** Image pixel -> screen pixel. */
export function imageToScreen(point: Point, view: ViewTransform): Point {
  return {
    x: point.x * view.scale + view.offsetX,
    y: point.y * view.scale + view.offsetY,
  }
}

/** Screen pixel -> image pixel. The exact inverse of {@link imageToScreen}. */
export function screenToImage(point: Point, view: ViewTransform): Point {
  return {
    x: (point.x - view.offsetX) / view.scale,
    y: (point.y - view.offsetY) / view.scale,
  }
}

/** Compute the transform that fits an image inside a viewport, centred. */
export function fitToViewport(
  imageWidth: number,
  imageHeight: number,
  viewportWidth: number,
  viewportHeight: number,
  padding = 24,
): ViewTransform {
  if (imageWidth <= 0 || imageHeight <= 0 || viewportWidth <= 0 || viewportHeight <= 0) {
    return identityTransform
  }
  const available = {
    width: Math.max(viewportWidth - padding * 2, 1),
    height: Math.max(viewportHeight - padding * 2, 1),
  }
  const scale = Math.min(available.width / imageWidth, available.height / imageHeight)
  return {
    scale,
    offsetX: (viewportWidth - imageWidth * scale) / 2,
    offsetY: (viewportHeight - imageHeight * scale) / 2,
  }
}

export const MIN_SCALE = 0.02
export const MAX_SCALE = 40

/**
 * Zoom about a fixed screen point (the mouse cursor), so the image pixel under
 * the cursor stays exactly under the cursor.
 */
export function zoomAt(view: ViewTransform, anchor: Point, factor: number): ViewTransform {
  const nextScale = clamp(view.scale * factor, MIN_SCALE, MAX_SCALE)
  const effective = nextScale / view.scale
  return {
    scale: nextScale,
    offsetX: anchor.x - (anchor.x - view.offsetX) * effective,
    offsetY: anchor.y - (anchor.y - view.offsetY) * effective,
  }
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

/** Order the corners so x1<=x2 and y1<=y2, whichever way the box was drawn. */
export function normaliseBox<T extends { x1: number; y1: number; x2: number; y2: number }>(
  box: T,
): T {
  return {
    ...box,
    x1: Math.min(box.x1, box.x2),
    y1: Math.min(box.y1, box.y2),
    x2: Math.max(box.x1, box.x2),
    y2: Math.max(box.y1, box.y2),
  }
}

/** Clamp a box to the image bounds without changing its class or identity. */
export function clampBoxToImage<T extends { x1: number; y1: number; x2: number; y2: number }>(
  box: T,
  imageWidth: number,
  imageHeight: number,
): T {
  const ordered = normaliseBox(box)
  return {
    ...ordered,
    x1: clamp(ordered.x1, 0, imageWidth),
    y1: clamp(ordered.y1, 0, imageHeight),
    x2: clamp(ordered.x2, 0, imageWidth),
    y2: clamp(ordered.y2, 0, imageHeight),
  }
}

export function boxWidth(box: { x1: number; x2: number }): number {
  return Math.abs(box.x2 - box.x1)
}

export function boxHeight(box: { y1: number; y2: number }): number {
  return Math.abs(box.y2 - box.y1)
}

/** True when a box is large enough to be worth keeping. */
export function isBoxUsable(box: EditableBox): boolean {
  return boxWidth(box) >= MIN_BOX_SIZE && boxHeight(box) >= MIN_BOX_SIZE
}

export function isPointInBox(point: Point, box: EditableBox): boolean {
  const ordered = normaliseBox(box)
  return (
    point.x >= ordered.x1 && point.x <= ordered.x2 &&
    point.y >= ordered.y1 && point.y <= ordered.y2
  )
}

/** The eight resize handles of a box, in image coordinates. */
export function handlePositions(box: EditableBox): Record<HandleId, Point> {
  const b = normaliseBox(box)
  const midX = (b.x1 + b.x2) / 2
  const midY = (b.y1 + b.y2) / 2
  return {
    nw: { x: b.x1, y: b.y1 },
    n: { x: midX, y: b.y1 },
    ne: { x: b.x2, y: b.y1 },
    e: { x: b.x2, y: midY },
    se: { x: b.x2, y: b.y2 },
    s: { x: midX, y: b.y2 },
    sw: { x: b.x1, y: b.y2 },
    w: { x: b.x1, y: midY },
  }
}

/**
 * Which handle (if any) is under a screen point. Hit-testing happens in SCREEN
 * space so handles stay equally easy to grab at any zoom level.
 */
export function hitTestHandle(
  screenPoint: Point,
  box: EditableBox,
  view: ViewTransform,
  radius = HANDLE_SIZE,
): HandleId | null {
  const handles = handlePositions(box)
  for (const [id, position] of Object.entries(handles) as [HandleId, Point][]) {
    const screen = imageToScreen(position, view)
    if (Math.abs(screen.x - screenPoint.x) <= radius && Math.abs(screen.y - screenPoint.y) <= radius) {
      return id
    }
  }
  return null
}

/** Topmost box under a point. Later boxes are drawn on top, so search back-to-front. */
export function hitTestBox(imagePoint: Point, boxes: EditableBox[]): EditableBox | null {
  for (let index = boxes.length - 1; index >= 0; index -= 1) {
    if (isPointInBox(imagePoint, boxes[index])) return boxes[index]
  }
  return null
}

/** Apply a resize-handle drag, in image coordinates. */
export function resizeBox(box: EditableBox, handle: HandleId, point: Point): EditableBox {
  const next = { ...box }
  if (handle.includes('n')) next.y1 = point.y
  if (handle.includes('s')) next.y2 = point.y
  if (handle.includes('w')) next.x1 = point.x
  if (handle.includes('e')) next.x2 = point.x
  return next
}

/** Translate a box by a delta in image coordinates, keeping it inside the image. */
export function moveBox(
  box: EditableBox,
  deltaX: number,
  deltaY: number,
  imageWidth: number,
  imageHeight: number,
): EditableBox {
  const ordered = normaliseBox(box)
  const width = ordered.x2 - ordered.x1
  const height = ordered.y2 - ordered.y1
  // Clamp the origin so the whole box stays on the image rather than squashing.
  const x1 = clamp(ordered.x1 + deltaX, 0, Math.max(imageWidth - width, 0))
  const y1 = clamp(ordered.y1 + deltaY, 0, Math.max(imageHeight - height, 0))
  return { ...ordered, x1, y1, x2: x1 + width, y2: y1 + height }
}

export const cursorForHandle: Record<HandleId, string> = {
  nw: 'nwse-resize',
  se: 'nwse-resize',
  ne: 'nesw-resize',
  sw: 'nesw-resize',
  n: 'ns-resize',
  s: 'ns-resize',
  e: 'ew-resize',
  w: 'ew-resize',
}

/** A length on screen (e.g. a brush radius in CSS pixels) in image pixels. */
export function screenLengthToImage(length: number, view: ViewTransform): number {
  return length / view.scale
}

type Rect = { x1: number; y1: number; x2: number; y2: number }

/** Bounds of a polygon, in the polygon's own coordinates. */
export function polygonBounds(polygon: number[][]): Rect {
  let x1 = Infinity
  let y1 = Infinity
  let x2 = -Infinity
  let y2 = -Infinity
  for (const [x, y] of polygon) {
    x1 = Math.min(x1, x)
    y1 = Math.min(y1, y)
    x2 = Math.max(x2, x)
    y2 = Math.max(y2, y)
  }
  return { x1, y1, x2, y2 }
}

/** Move/scale a polygon so the rectangle `from` lands on `to`. */
export function remapPolygon(polygon: number[][], from: Rect, to: Rect): number[][] {
  const fromWidth = from.x2 - from.x1
  const fromHeight = from.y2 - from.y1
  // A zero-size source cannot be scaled; translating is the sane answer.
  const scaleX = fromWidth > 1e-9 ? (to.x2 - to.x1) / fromWidth : 1
  const scaleY = fromHeight > 1e-9 ? (to.y2 - to.y1) / fromHeight : 1
  return polygon.map(([x, y]) => [to.x1 + (x - from.x1) * scaleX, to.y1 + (y - from.y1) * scaleY])
}

let keyCounter = 0
/** Stable client-side key for a box, independent of any server id. */
export function nextBoxKey(): string {
  keyCounter += 1
  return `box-${Date.now().toString(36)}-${keyCounter}`
}
