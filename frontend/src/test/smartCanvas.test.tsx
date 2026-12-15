/**
 * Smart Select input on the real canvas component: every click must reach the
 * model in ORIGINAL IMAGE PIXELS, whatever the zoom and pan.
 *
 * jsdom never loads the image, so the view starts at scale 1 / offset 0 and
 * the tests drive it with the same wheel and middle-drag gestures a user would.
 */

import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { AnnotationCanvas, type SmartSelectLayer } from '../components/AnnotationCanvas'
import { SmartSelectPanel, type SmartSelectPanelProps } from '../components/SmartSelectPanel'
import type { ClassLabel } from '../types'

const classes: ClassLabel[] = [
  { id: 1, project_id: 1, name: 'pregnancy_test_kit', class_index: 0, color: '#ff3b30' },
  { id: 2, project_id: 1, name: 'phone', class_index: 1, color: '#0a84ff' },
]

function renderCanvas(layer: Partial<SmartSelectLayer> | null = {}) {
  const smart: SmartSelectLayer | null = layer && {
    tool: 'point',
    positiveByDefault: true,
    points: [],
    box: null,
    mask: null,
    maskVersion: 0,
    color: '#ff3b30',
    brushRadius: 10,
    onPoint: vi.fn(),
    onBox: vi.fn(),
    onStrokeStart: vi.fn(),
    onStrokeMove: vi.fn(),
    onStrokeEnd: vi.fn(),
    ...layer,
  }
  const onCreate = vi.fn()
  render(
    <AnnotationCanvas
      imageUrl="photo.jpg"
      imageWidth={640}
      imageHeight={480}
      boxes={[]}
      classes={classes}
      selectedKey={null}
      activeClassId={1}
      drawingEnabled
      smartSelect={smart}
      onSelect={vi.fn()}
      onCreate={onCreate}
      onUpdate={vi.fn()}
    />,
  )
  return { smart, onCreate, canvas: screen.getByTestId('annotation-canvas') }
}

const click = (canvas: HTMLElement, x: number, y: number, init: PointerEventInit = {}) => {
  fireEvent.pointerDown(canvas, { clientX: x, clientY: y, button: 0, ...init })
  fireEvent.pointerUp(canvas, { clientX: x, clientY: y, button: 0, ...init })
}

describe('Smart Select on the canvas', () => {
  it('a click becomes a positive point in image pixels', () => {
    const { smart, canvas } = renderCanvas()
    click(canvas, 100, 50)
    expect(smart!.onPoint).toHaveBeenCalledWith({ x: 100, y: 50, positive: true })
  })

  it('shift-click and right-click are negative points; the menu is suppressed', () => {
    const { smart, canvas } = renderCanvas()
    click(canvas, 10, 20, { shiftKey: true })
    click(canvas, 30, 40, { button: 2 })
    expect(smart!.onPoint).toHaveBeenNthCalledWith(1, { x: 10, y: 20, positive: false })
    expect(smart!.onPoint).toHaveBeenNthCalledWith(2, { x: 30, y: 40, positive: false })
    const menu = new MouseEvent('contextmenu', { bubbles: true, cancelable: true })
    canvas.dispatchEvent(menu)
    expect(menu.defaultPrevented).toBe(true)
  })

  it('exclude mode makes plain clicks negative and shift-clicks positive', () => {
    const { smart, canvas } = renderCanvas({ positiveByDefault: false })
    click(canvas, 5, 5)
    click(canvas, 6, 6, { shiftKey: true })
    expect(smart!.onPoint).toHaveBeenNthCalledWith(1, { x: 5, y: 5, positive: false })
    expect(smart!.onPoint).toHaveBeenNthCalledWith(2, { x: 6, y: 6, positive: true })
  })

  it('maps clicks correctly after zooming', () => {
    const { smart, canvas } = renderCanvas()
    // Zoom in about the origin: scale becomes 1.15.
    fireEvent.wheel(canvas, { deltaY: -100, clientX: 0, clientY: 0 })
    click(canvas, 115, 57.5)
    const point = vi.mocked(smart!.onPoint).mock.calls[0][0]
    expect(point.x).toBeCloseTo(100, 6)
    expect(point.y).toBeCloseTo(50, 6)
  })

  it('maps clicks correctly after panning', () => {
    const { smart, canvas } = renderCanvas()
    fireEvent.pointerDown(canvas, { clientX: 0, clientY: 0, button: 1 })
    fireEvent.pointerMove(canvas, { clientX: 40, clientY: 30, button: 1 })
    fireEvent.pointerUp(canvas, { clientX: 40, clientY: 30, button: 1 })
    click(canvas, 140, 80)
    expect(smart!.onPoint).toHaveBeenCalledWith({ x: 100, y: 50, positive: true })
  })

  it('maps clicks correctly after zooming about the cursor and panning', () => {
    const { smart, canvas } = renderCanvas()
    fireEvent.wheel(canvas, { deltaY: -100, clientX: 200, clientY: 100 }) // scale 1.15 about (200,100)
    fireEvent.pointerDown(canvas, { clientX: 0, clientY: 0, altKey: true })
    fireEvent.pointerMove(canvas, { clientX: -25, clientY: 60, altKey: true })
    fireEvent.pointerUp(canvas, { clientX: -25, clientY: 60, altKey: true })
    // offset = 200 - 200*1.15 - 25 = -55, 100 - 100*1.15 + 60 = 45
    click(canvas, 300 * 1.15 - 55, 240 * 1.15 + 45)
    const point = vi.mocked(smart!.onPoint).mock.calls[0][0]
    expect(point.x).toBeCloseTo(300, 6)
    expect(point.y).toBeCloseTo(240, 6)
  })

  it('ignores clicks outside the image', () => {
    const { smart, canvas } = renderCanvas()
    click(canvas, 700, 20)
    click(canvas, 20, -3)
    expect(smart!.onPoint).not.toHaveBeenCalled()
  })

  it('the box tool sends a normalised, clamped box', () => {
    const { smart, canvas } = renderCanvas({ tool: 'box' })
    fireEvent.pointerDown(canvas, { clientX: 300, clientY: 200, button: 0 })
    fireEvent.pointerMove(canvas, { clientX: 700, clientY: 100, button: 0 })
    fireEvent.pointerUp(canvas, { clientX: 700, clientY: 100, button: 0 })
    expect(smart!.onBox).toHaveBeenCalledWith({ x1: 300, y1: 100, x2: 640, y2: 200 })
    expect(smart!.onPoint).not.toHaveBeenCalled()
  })

  it('a click without a drag is not a box', () => {
    const { smart, canvas } = renderCanvas({ tool: 'box' })
    click(canvas, 300, 200)
    expect(smart!.onBox).not.toHaveBeenCalled()
  })

  it('the brush radius is converted from screen to image pixels', () => {
    const { smart, canvas } = renderCanvas({ tool: 'brush', brushRadius: 23 })
    fireEvent.wheel(canvas, { deltaY: -100, clientX: 0, clientY: 0 }) // scale 1.15
    fireEvent.pointerDown(canvas, { clientX: 115, clientY: 115, button: 0 })
    fireEvent.pointerMove(canvas, { clientX: 230, clientY: 115, button: 0 })
    fireEvent.pointerUp(canvas, { clientX: 230, clientY: 115, button: 0 })

    const [start, mode, radius] = vi.mocked(smart!.onStrokeStart).mock.calls[0]
    expect(start.x).toBeCloseTo(100, 6)
    expect(mode).toBe('add')
    expect(radius).toBeCloseTo(20, 6)
    expect(vi.mocked(smart!.onStrokeMove).mock.calls[0][0].x).toBeCloseTo(200, 6)
    expect(smart!.onStrokeEnd).toHaveBeenCalledTimes(1)
  })

  it('the eraser tool paints in erase mode', () => {
    const { smart, canvas } = renderCanvas({ tool: 'eraser' })
    click(canvas, 10, 10)
    expect(vi.mocked(smart!.onStrokeStart).mock.calls[0][1]).toBe('erase')
  })

  it('without Smart Select, dragging still draws a normal box', () => {
    const { canvas, onCreate } = renderCanvas(null)
    fireEvent.pointerDown(canvas, { clientX: 10, clientY: 10, button: 0 })
    fireEvent.pointerMove(canvas, { clientX: 60, clientY: 90, button: 0 })
    fireEvent.pointerUp(canvas, { clientX: 60, clientY: 90, button: 0 })
    expect(onCreate).toHaveBeenCalledWith({ x1: 10, y1: 10, x2: 60, y2: 90, classLabelId: 1 })
  })
})

describe('Smart Select panel', () => {
  function renderPanel(overrides: Partial<SmartSelectPanelProps> = {}) {
    const props: SmartSelectPanelProps = {
      tool: 'point', onToolChange: vi.fn(),
      polarity: 'positive', onPolarityChange: vi.fn(),
      brushSize: 24, onBrushSizeChange: vi.fn(),
      classes, activeClassId: 1, onClassChange: vi.fn(),
      candidates: [], candidateIndex: 0, onSelectCandidate: vi.fn(),
      loading: false, accepting: false, error: null, onDismissError: vi.fn(),
      canUndo: false, canRedo: false, onUndo: vi.fn(), onRedo: vi.fn(),
      canClear: false, onClear: vi.fn(),
      canAccept: false, onAccept: vi.fn(), onReject: vi.fn(),
      status: {
        available: true, model: 'sam2.1_t.pt', model_family: 'SAM 2.1', device: 'cpu',
        loaded: true, weights_present: true, download_allowed: true, busy: false,
        cached_images: 1, allowed_models: [], last_error: null,
      },
      timing: null,
      ...overrides,
    }
    render(<SmartSelectPanel {...props} />)
    return props
  }

  it('shows the tools, the model and the device', () => {
    renderPanel()
    for (const name of [/Point/, /Box/, /Add area/, /Remove area/]) {
      expect(screen.getByRole('button', { name })).toBeInTheDocument()
    }
    expect(screen.getByText(/SAM 2.1 on CPU/)).toBeInTheDocument()
  })

  it('switches tool, polarity and class', () => {
    const props = renderPanel()
    fireEvent.click(screen.getByRole('button', { name: /Box/ }))
    fireEvent.click(screen.getByRole('button', { name: /Exclude/ }))
    fireEvent.change(screen.getByLabelText('Class for the selection'), { target: { value: '2' } })
    expect(props.onToolChange).toHaveBeenCalledWith('box')
    expect(props.onPolarityChange).toHaveBeenCalledWith('negative')
    expect(props.onClassChange).toHaveBeenCalledWith(2)
  })

  it('lists candidates with scores and selects one', () => {
    const props = renderPanel({
      candidates: [{ score: 0.97, area: 500 }, { score: 0.41, area: 40 }],
    })
    fireEvent.click(screen.getByRole('button', { name: '2 · 0.41' }))
    expect(props.onSelectCandidate).toHaveBeenCalledWith(1)
    expect(screen.getByRole('button', { name: '1 · 0.97' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('accept is disabled until there is a selection; reject always works', () => {
    const props = renderPanel()
    expect(screen.getByRole('button', { name: /Accept/ })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: /Reject/ }))
    expect(props.onReject).toHaveBeenCalled()
  })

  it('shows progress and errors', () => {
    renderPanel({ loading: true, error: 'The Smart Select model sam2.1_t.pt is not installed.' })
    expect(screen.getByText('Segmenting…')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('not installed')
  })
})
