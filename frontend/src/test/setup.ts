import '@testing-library/jest-dom/vitest'

// jsdom has no ResizeObserver; the canvas uses it to track its viewport.
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver = globalThis.ResizeObserver ?? (ResizeObserverStub as never)

// jsdom cannot draw. Returning no context makes the canvas skip rendering,
// while pointer handling — what the tests exercise — still runs.
HTMLCanvasElement.prototype.getContext = (() => null) as never

// Nor does it implement pointer capture or PointerEvent (needed for clientX).
Element.prototype.setPointerCapture ??= () => {}
Element.prototype.releasePointerCapture ??= () => {}
if (typeof globalThis.PointerEvent === 'undefined') {
  class PointerEventStub extends MouseEvent {
    readonly pointerId: number
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init)
      this.pointerId = init.pointerId ?? 1
    }
  }
  globalThis.PointerEvent = PointerEventStub as never
}
