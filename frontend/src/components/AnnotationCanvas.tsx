/**
 * The annotation canvas: zoom, pan, draw, select, move, resize and delete.
 *
 * Rendering is done with the 2D canvas API. All box state is kept in ORIGINAL
 * IMAGE PIXELS; the view transform is applied at draw time and inverted on
 * every pointer event, which is what keeps boxes perfectly aligned at any zoom
 * or pan and across window resizes.
 *
 * Smart Select plugs in as an optional layer: while it is set, pointer input
 * becomes prompts and brush strokes (still converted to image pixels here),
 * and its mask is drawn with the same transform as the image itself.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import type { ClassLabel, EditableBox, PixelRect, SmartBoxPoint } from '../types'
import {
  HANDLE_SIZE,
  MIN_BOX_SIZE,
  type HandleId,
  type Point,
  type ViewTransform,
  clamp,
  cursorForHandle,
  fitToViewport,
  handlePositions,
  hitTestBox,
  hitTestHandle,
  imageToScreen,
  moveBox,
  normaliseBox,
  resizeBox,
  screenLengthToImage,
  screenToImage,
  zoomAt,
} from '../utils/geometry'
import { hexToRgb, renderMaskOverlay, type BinaryMask, type BrushMode } from '../utils/mask'

type Gesture =
  | { kind: 'none' }
  | { kind: 'pan'; startScreen: Point; startOffset: { x: number; y: number } }
  | { kind: 'draw'; startImage: Point; currentImage: Point }
  | { kind: 'move'; key: string; lastImage: Point }
  | { kind: 'resize'; key: string; handle: HandleId }
  | { kind: 'smartBox'; startImage: Point; currentImage: Point }
  | { kind: 'brush' }

export type SmartCanvasTool = 'point' | 'box' | 'brush' | 'eraser'

/** Smart Select's view of the canvas. Coordinates are image pixels throughout. */
export interface SmartSelectLayer {
  tool: SmartCanvasTool
  /** What a plain left click means. Shift-click or right-click inverts it. */
  positiveByDefault: boolean
  points: SmartBoxPoint[]
  box: PixelRect | null
  mask: BinaryMask | null
  /** Changes whenever `mask` was painted in place. */
  maskVersion: number
  color: string
  /** Brush radius in CSS pixels, so the brush feels the same at any zoom. */
  brushRadius: number
  onPoint: (point: SmartBoxPoint) => void
  onBox: (box: PixelRect) => void
  onStrokeStart: (point: Point, mode: BrushMode, radius: number) => void
  onStrokeMove: (point: Point) => void
  onStrokeEnd: () => void
}

export interface AnnotationCanvasProps {
  imageUrl: string
  imageWidth: number
  imageHeight: number
  boxes: EditableBox[]
  classes: ClassLabel[]
  selectedKey: string | null
  activeClassId: number | null
  /** When false, dragging pans instead of drawing new boxes. */
  drawingEnabled: boolean
  /** Smart Select is active: pointer input prompts the segmentation model. */
  smartSelect?: SmartSelectLayer | null
  onSelect: (key: string | null) => void
  onCreate: (box: { x1: number; y1: number; x2: number; y2: number; classLabelId: number }) => void
  onUpdate: (key: string, changes: Partial<EditableBox>, options?: { commit?: boolean }) => void
  onViewChange?: (view: ViewTransform) => void
  /** Registers a fit-to-screen callback with the parent toolbar. */
  registerFit?: (fit: () => void) => void
}

export function AnnotationCanvas({
  imageUrl,
  imageWidth,
  imageHeight,
  boxes,
  classes,
  selectedKey,
  activeClassId,
  drawingEnabled,
  smartSelect = null,
  onSelect,
  onCreate,
  onUpdate,
  onViewChange,
  registerFit,
}: AnnotationCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const imageRef = useRef<HTMLImageElement | null>(null)
  const overlayRef = useRef<HTMLCanvasElement | null>(null)

  const [view, setView] = useState<ViewTransform>({ scale: 1, offsetX: 0, offsetY: 0 })
  const [gesture, setGesture] = useState<Gesture>({ kind: 'none' })
  const [imageLoaded, setImageLoaded] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [cursor, setCursor] = useState('crosshair')
  const [viewport, setViewport] = useState({ width: 0, height: 0 })
  const [overlayVersion, setOverlayVersion] = useState(0)
  /** Screen position of the pointer, for the brush outline. */
  const [pointer, setPointer] = useState<Point | null>(null)

  const colorFor = useCallback(
    (classLabelId: number) =>
      classes.find((c) => c.id === classLabelId)?.color ?? '#ff3b30',
    [classes],
  )
  const nameFor = useCallback(
    (classLabelId: number) =>
      classes.find((c) => c.id === classLabelId)?.name ?? 'unknown',
    [classes],
  )

  // --- Image loading ---------------------------------------------------
  useEffect(() => {
    setImageLoaded(false)
    setLoadError(null)
    const image = new Image()
    image.onload = () => {
      imageRef.current = image
      setImageLoaded(true)
    }
    image.onerror = () => {
      imageRef.current = null
      setLoadError('Image could not be loaded. It may have been moved or deleted.')
    }
    image.src = imageUrl
    return () => {
      image.onload = null
      image.onerror = null
    }
  }, [imageUrl])

  // --- Viewport tracking -----------------------------------------------
  useLayoutEffect(() => {
    const element = containerRef.current
    if (!element) return undefined

    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setViewport({ width, height })
    })
    observer.observe(element)
    setViewport({ width: element.clientWidth, height: element.clientHeight })
    return () => observer.disconnect()
  }, [])

  const fit = useCallback(() => {
    if (!viewport.width || !viewport.height) return
    setView(fitToViewport(imageWidth, imageHeight, viewport.width, viewport.height))
  }, [imageWidth, imageHeight, viewport.width, viewport.height])

  // Fit whenever a new image loads or the viewport size changes.
  useEffect(() => {
    if (imageLoaded) fit()
  }, [imageLoaded, fit])

  useEffect(() => {
    registerFit?.(fit)
  }, [registerFit, fit])

  useEffect(() => {
    onViewChange?.(view)
  }, [view, onViewChange])

  // --- Smart Select mask overlay ----------------------------------------
  const smartMask = smartSelect?.mask ?? null
  const smartMaskVersion = smartSelect?.maskVersion ?? 0
  const smartColor = smartSelect?.color ?? '#0a84ff'
  useEffect(() => {
    if (!smartMask) {
      overlayRef.current = null
      setOverlayVersion((version) => version + 1)
      return undefined
    }
    // Rasterising a large mask takes milliseconds, so a fast brush drag is
    // coalesced to at most one overlay rebuild per frame.
    const frame = requestAnimationFrame(() => {
      const overlay = renderMaskOverlay(smartMask, hexToRgb(smartColor))
      const target = overlayRef.current ?? document.createElement('canvas')
      target.width = overlay.width
      target.height = overlay.height
      const context = target.getContext('2d')
      if (!context) return
      const pixels = context.createImageData(overlay.width, overlay.height)
      pixels.data.set(overlay.pixels)
      context.putImageData(pixels, 0, 0)
      overlayRef.current = target
      setOverlayVersion((version) => version + 1)
    })
    return () => cancelAnimationFrame(frame)
  }, [smartMask, smartMaskVersion, smartColor])

  // --- Drawing ---------------------------------------------------------
  useEffect(() => {
    const canvas = canvasRef.current
    const image = imageRef.current
    if (!canvas || !viewport.width || !viewport.height) return

    // Render at device resolution so boxes and text stay crisp on HiDPI.
    const ratio = window.devicePixelRatio || 1
    canvas.width = viewport.width * ratio
    canvas.height = viewport.height * ratio
    canvas.style.width = `${viewport.width}px`
    canvas.style.height = `${viewport.height}px`

    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    ctx.clearRect(0, 0, viewport.width, viewport.height)

    if (!image) return

    ctx.imageSmoothingEnabled = view.scale < 4
    ctx.drawImage(
      image,
      view.offsetX,
      view.offsetY,
      imageWidth * view.scale,
      imageHeight * view.scale,
    )

    for (const box of boxes) {
      const isSuggestion = box.source === 'model' || box.source === 'copy'
      const label = isSuggestion && box.confidence != null
        ? `${nameFor(box.classLabelId)} ${box.confidence.toFixed(2)}?`
        : isSuggestion
          ? `${nameFor(box.classLabelId)} ?`
          : nameFor(box.classLabelId)
      drawBox(
        ctx, box, view, colorFor(box.classLabelId), label,
        box.key === selectedKey, isSuggestion,
      )
    }

    if (smartSelect) {
      drawSmartLayer(ctx, smartSelect, view, imageWidth, imageHeight, overlayRef.current, gesture, pointer)
    }

    // The in-progress rubber band.
    if (gesture.kind === 'draw') {
      const start = imageToScreen(gesture.startImage, view)
      const current = imageToScreen(gesture.currentImage, view)
      ctx.save()
      ctx.strokeStyle = activeClassId ? colorFor(activeClassId) : '#0a84ff'
      ctx.setLineDash([5, 4])
      ctx.lineWidth = 2
      ctx.strokeRect(start.x, start.y, current.x - start.x, current.y - start.y)
      ctx.restore()
    }
  }, [
    boxes, view, viewport, imageWidth, imageHeight, selectedKey, gesture,
    colorFor, nameFor, activeClassId, imageLoaded, smartSelect, overlayVersion, pointer,
  ])

  // --- Pointer helpers -------------------------------------------------
  const screenPointOf = useCallback((event: React.PointerEvent | React.WheelEvent): Point => {
    const rect = canvasRef.current?.getBoundingClientRect()
    return {
      x: event.clientX - (rect?.left ?? 0),
      y: event.clientY - (rect?.top ?? 0),
    }
  }, [])

  const clampToImage = (point: Point): Point => ({
    x: clamp(point.x, 0, imageWidth),
    y: clamp(point.y, 0, imageHeight),
  })

  const handleSmartPointerDown = (
    layer: SmartSelectLayer,
    event: React.PointerEvent<HTMLCanvasElement>,
    imagePoint: Point,
  ) => {
    if (layer.tool === 'point') {
      if (event.button !== 0 && event.button !== 2) return
      // A click off the image cannot describe an object in it.
      if (
        imagePoint.x < 0 || imagePoint.y < 0 ||
        imagePoint.x > imageWidth || imagePoint.y > imageHeight
      ) {
        return
      }
      const inverted = event.shiftKey || event.button === 2
      layer.onPoint({ x: imagePoint.x, y: imagePoint.y, positive: layer.positiveByDefault !== inverted })
      return
    }
    if (event.button !== 0) return

    if (layer.tool === 'box') {
      const start = clampToImage(imagePoint)
      setGesture({ kind: 'smartBox', startImage: start, currentImage: start })
      return
    }

    const mode: BrushMode = layer.tool === 'brush' ? 'add' : 'erase'
    layer.onStrokeStart(imagePoint, mode, screenLengthToImage(layer.brushRadius, view))
    setGesture({ kind: 'brush' })
  }

  const handlePointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    event.currentTarget.setPointerCapture(event.pointerId)
    const screen = screenPointOf(event)
    const imagePoint = screenToImage(screen, view)

    // Middle button, space-drag or a modifier always pans. Pan mode does not
    // apply to Smart Select, whose clicks are prompts rather than drags.
    const wantsPan = event.button === 1 || event.altKey || (!drawingEnabled && !smartSelect)
    if (wantsPan) {
      setGesture({
        kind: 'pan',
        startScreen: screen,
        startOffset: { x: view.offsetX, y: view.offsetY },
      })
      return
    }

    if (smartSelect) {
      handleSmartPointerDown(smartSelect, event, imagePoint)
      return
    }
    if (event.button !== 0) return

    // 1. A handle of the selected box wins over everything else.
    const selected = boxes.find((box) => box.key === selectedKey)
    if (selected) {
      const handle = hitTestHandle(screen, selected, view)
      if (handle) {
        setGesture({ kind: 'resize', key: selected.key, handle })
        return
      }
    }

    // 2. Clicking inside an existing box selects and starts moving it.
    const hit = hitTestBox(imagePoint, boxes)
    if (hit) {
      onSelect(hit.key)
      setGesture({ kind: 'move', key: hit.key, lastImage: imagePoint })
      return
    }

    // 3. Otherwise start drawing a new box (a class must be chosen first).
    onSelect(null)
    if (activeClassId === null) return
    setGesture({ kind: 'draw', startImage: imagePoint, currentImage: imagePoint })
  }

  const handlePointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const screen = screenPointOf(event)
    const imagePoint = screenToImage(screen, view)

    switch (gesture.kind) {
      case 'pan':
        setView((current) => ({
          ...current,
          offsetX: gesture.startOffset.x + (screen.x - gesture.startScreen.x),
          offsetY: gesture.startOffset.y + (screen.y - gesture.startScreen.y),
        }))
        return
      case 'draw':
        setGesture({ ...gesture, currentImage: imagePoint })
        return
      case 'smartBox':
        setGesture({ ...gesture, currentImage: clampToImage(imagePoint) })
        return
      case 'brush':
        smartSelect?.onStrokeMove(imagePoint)
        setPointer(screen)
        return
      case 'move': {
        const deltaX = imagePoint.x - gesture.lastImage.x
        const deltaY = imagePoint.y - gesture.lastImage.y
        const box = boxes.find((candidate) => candidate.key === gesture.key)
        if (box) {
          const moved = moveBox(box, deltaX, deltaY, imageWidth, imageHeight)
          // commit:false keeps the whole drag as a single undo step.
          onUpdate(gesture.key, moved, { commit: false })
        }
        setGesture({ ...gesture, lastImage: imagePoint })
        return
      }
      case 'resize': {
        const box = boxes.find((candidate) => candidate.key === gesture.key)
        if (box) onUpdate(gesture.key, resizeBox(box, gesture.handle, imagePoint), { commit: false })
        return
      }
      default:
        break
    }

    if (smartSelect) {
      const brushing = smartSelect.tool === 'brush' || smartSelect.tool === 'eraser'
      setCursor(brushing ? 'none' : 'crosshair')
      setPointer(brushing ? screen : null)
      return
    }

    // Idle: reflect what the cursor is over.
    const selected = boxes.find((box) => box.key === selectedKey)
    const handle = selected ? hitTestHandle(screen, selected, view) : null
    if (handle) setCursor(cursorForHandle[handle])
    else if (!drawingEnabled) setCursor('grab')
    else if (hitTestBox(imagePoint, boxes)) setCursor('move')
    else setCursor(activeClassId === null ? 'not-allowed' : 'crosshair')
  }

  const handlePointerUp = (event: React.PointerEvent<HTMLCanvasElement>) => {
    event.currentTarget.releasePointerCapture(event.pointerId)

    if (gesture.kind === 'draw' && activeClassId !== null) {
      const box = normaliseBox({
        x1: gesture.startImage.x,
        y1: gesture.startImage.y,
        x2: gesture.currentImage.x,
        y2: gesture.currentImage.y,
      })
      onCreate({ ...box, classLabelId: activeClassId })
    }

    if (gesture.kind === 'smartBox' && smartSelect) {
      const box = normaliseBox({
        x1: gesture.startImage.x,
        y1: gesture.startImage.y,
        x2: gesture.currentImage.x,
        y2: gesture.currentImage.y,
      })
      // A click without a drag is not a box prompt.
      if (box.x2 - box.x1 >= MIN_BOX_SIZE && box.y2 - box.y1 >= MIN_BOX_SIZE) {
        smartSelect.onBox(box)
      }
    }

    if (gesture.kind === 'brush') smartSelect?.onStrokeEnd()

    // A move/resize drag commits one history entry when the gesture ends.
    if (gesture.kind === 'move' || gesture.kind === 'resize') {
      const box = boxes.find((candidate) => candidate.key === gesture.key)
      if (box) onUpdate(gesture.key, normaliseBox(box), { commit: true })
    }

    setGesture({ kind: 'none' })
  }

  const handleWheel = (event: React.WheelEvent<HTMLCanvasElement>) => {
    const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15
    setView((current) => zoomAt(current, screenPointOf(event), factor))
  }

  // The wheel listener must be non-passive to call preventDefault, which React's
  // synthetic onWheel cannot guarantee. This stops the page scrolling on zoom.
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return undefined
    const block = (event: WheelEvent) => event.preventDefault()
    canvas.addEventListener('wheel', block, { passive: false })
    return () => canvas.removeEventListener('wheel', block)
  }, [])

  return (
    <div className="canvas-container" ref={containerRef}>
      {loadError && <div className="canvas-error">{loadError}</div>}
      <canvas
        ref={canvasRef}
        className="annotation-canvas"
        style={{ cursor }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => setPointer(null)}
        // Right-click is a negative point in Smart Select; elsewhere the
        // browser menu is left alone.
        onContextMenu={(event) => {
          if (smartSelect) event.preventDefault()
        }}
        onWheel={handleWheel}
        data-testid="annotation-canvas"
      />
      <div className="canvas-zoom-badge">{Math.round(view.scale * 100)}%</div>
    </div>
  )
}

/** Draw one box with its label chip and, when selected, its resize handles.
 *
 * Unconfirmed suggestions (from auto-labelling or a copy) are drawn dashed, so
 * it is always obvious which boxes still need a human's eye. A box carrying a
 * segmentation outline shows the outline, with the box itself kept faint.
 */
function drawBox(
  ctx: CanvasRenderingContext2D,
  box: EditableBox,
  view: ViewTransform,
  color: string,
  label: string,
  isSelected: boolean,
  isSuggestion = false,
) {
  const ordered = normaliseBox(box)
  const topLeft = imageToScreen({ x: ordered.x1, y: ordered.y1 }, view)
  const bottomRight = imageToScreen({ x: ordered.x2, y: ordered.y2 }, view)
  const width = bottomRight.x - topLeft.x
  const height = bottomRight.y - topLeft.y

  ctx.save()
  ctx.strokeStyle = color
  ctx.fillStyle = color
  if (isSuggestion) ctx.setLineDash([7, 5])

  if (box.polygon && box.polygon.length >= 3) {
    ctx.beginPath()
    box.polygon.forEach(([x, y], index) => {
      const screen = imageToScreen({ x, y }, view)
      if (index === 0) ctx.moveTo(screen.x, screen.y)
      else ctx.lineTo(screen.x, screen.y)
    })
    ctx.closePath()
    ctx.globalAlpha = isSelected ? 0.32 : isSuggestion ? 0.1 : 0.22
    ctx.fill()
    ctx.globalAlpha = 1
    ctx.lineWidth = isSelected ? 3 : 2
    ctx.stroke()

    ctx.setLineDash([3, 3])
    ctx.lineWidth = 1
    ctx.globalAlpha = isSelected ? 0.9 : 0.45
    ctx.strokeRect(topLeft.x, topLeft.y, width, height)
    ctx.globalAlpha = 1
    ctx.setLineDash([])
  } else {
    ctx.lineWidth = isSelected ? 3 : 2
    ctx.strokeRect(topLeft.x, topLeft.y, width, height)
    ctx.setLineDash([])

    // A translucent fill makes overlapping boxes readable.
    ctx.globalAlpha = isSelected ? 0.22 : isSuggestion ? 0.05 : 0.1
    ctx.fillRect(topLeft.x, topLeft.y, width, height)
    ctx.globalAlpha = 1
  }

  // Label chip, flipped below the edge when the box touches the top.
  ctx.font = '600 12px system-ui, -apple-system, sans-serif'
  const textWidth = ctx.measureText(label).width
  const chipHeight = 18
  const chipY = topLeft.y - chipHeight < 0 ? topLeft.y : topLeft.y - chipHeight
  ctx.fillStyle = color
  ctx.fillRect(topLeft.x, chipY, textWidth + 10, chipHeight)
  ctx.fillStyle = '#ffffff'
  ctx.fillText(label, topLeft.x + 5, chipY + 13)

  if (isSelected) {
    ctx.fillStyle = '#ffffff'
    ctx.strokeStyle = color
    ctx.lineWidth = 2
    for (const position of Object.values(handlePositions(ordered))) {
      const screen = imageToScreen(position, view)
      ctx.beginPath()
      ctx.rect(
        screen.x - HANDLE_SIZE / 2,
        screen.y - HANDLE_SIZE / 2,
        HANDLE_SIZE,
        HANDLE_SIZE,
      )
      ctx.fill()
      ctx.stroke()
    }
  }
  ctx.restore()
}

/** The Smart Select mask, its prompts and the brush outline. */
function drawSmartLayer(
  ctx: CanvasRenderingContext2D,
  layer: SmartSelectLayer,
  view: ViewTransform,
  imageWidth: number,
  imageHeight: number,
  overlay: HTMLCanvasElement | null,
  gesture: Gesture,
  pointer: Point | null,
) {
  ctx.save()
  if (overlay) {
    // Same transform as the photo, so the mask cannot drift at any zoom.
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(overlay, view.offsetX, view.offsetY, imageWidth * view.scale, imageHeight * view.scale)
  }

  const boxes: PixelRect[] = []
  if (layer.box) boxes.push(layer.box)
  if (gesture.kind === 'smartBox') {
    boxes.push(normaliseBox({
      x1: gesture.startImage.x, y1: gesture.startImage.y,
      x2: gesture.currentImage.x, y2: gesture.currentImage.y,
    }))
  }
  for (const box of boxes) {
    const start = imageToScreen({ x: box.x1, y: box.y1 }, view)
    const end = imageToScreen({ x: box.x2, y: box.y2 }, view)
    ctx.setLineDash([6, 4])
    ctx.lineWidth = 2
    ctx.strokeStyle = '#ffffff'
    ctx.strokeRect(start.x, start.y, end.x - start.x, end.y - start.y)
    ctx.setLineDash([6, 4])
    ctx.lineDashOffset = 5
    ctx.strokeStyle = layer.color
    ctx.strokeRect(start.x, start.y, end.x - start.x, end.y - start.y)
    ctx.lineDashOffset = 0
  }
  ctx.setLineDash([])

  // Green "+" = part of the object; red "−" = not part of it.
  for (const point of layer.points) {
    const screen = imageToScreen(point, view)
    ctx.beginPath()
    ctx.arc(screen.x, screen.y, 8, 0, Math.PI * 2)
    ctx.fillStyle = point.positive ? '#30d158' : '#ff3b30'
    ctx.fill()
    ctx.lineWidth = 2
    ctx.strokeStyle = '#ffffff'
    ctx.stroke()
    ctx.beginPath()
    ctx.moveTo(screen.x - 4, screen.y)
    ctx.lineTo(screen.x + 4, screen.y)
    if (point.positive) {
      ctx.moveTo(screen.x, screen.y - 4)
      ctx.lineTo(screen.x, screen.y + 4)
    }
    ctx.stroke()
  }

  if (pointer && (layer.tool === 'brush' || layer.tool === 'eraser')) {
    ctx.beginPath()
    ctx.arc(pointer.x, pointer.y, layer.brushRadius, 0, Math.PI * 2)
    ctx.lineWidth = 1.5
    ctx.strokeStyle = '#ffffff'
    if (layer.tool === 'eraser') ctx.setLineDash([4, 3])
    ctx.stroke()
    ctx.setLineDash([])
    ctx.beginPath()
    ctx.arc(pointer.x, pointer.y, layer.brushRadius + 1.5, 0, Math.PI * 2)
    ctx.strokeStyle = '#000000'
    ctx.lineWidth = 1
    ctx.stroke()
  }
  ctx.restore()
}
