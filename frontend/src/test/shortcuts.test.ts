/** Keyboard-shortcut tests. */

import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { describeEvent, useKeyboardShortcuts } from '../hooks/useKeyboardShortcuts'

function press(init: KeyboardEventInit & { key: string }, target?: HTMLElement) {
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init })
  ;(target ?? window).dispatchEvent(event)
  return event
}

describe('describeEvent', () => {
  it('normalises plain keys to lowercase', () => {
    expect(describeEvent(new KeyboardEvent('keydown', { key: 'N' }))).toBe('n')
  })

  it('includes modifiers', () => {
    expect(describeEvent(new KeyboardEvent('keydown', { key: 'z', ctrlKey: true }))).toBe('ctrl+z')
    expect(
      describeEvent(new KeyboardEvent('keydown', { key: 'Z', ctrlKey: true, shiftKey: true })),
    ).toBe('ctrl+shift+z')
  })

  it('keeps named keys intact', () => {
    expect(describeEvent(new KeyboardEvent('keydown', { key: 'Delete' }))).toBe('Delete')
    expect(describeEvent(new KeyboardEvent('keydown', { key: 'Escape' }))).toBe('Escape')
  })

  it('treats Cmd as Ctrl for macOS parity', () => {
    expect(describeEvent(new KeyboardEvent('keydown', { key: 's', metaKey: true }))).toBe('ctrl+s')
  })
})

describe('useKeyboardShortcuts', () => {
  it('fires the matching handler', () => {
    const save = vi.fn()
    const next = vi.fn()
    renderHook(() => useKeyboardShortcuts({ s: save, n: next }))

    press({ key: 's' })
    expect(save).toHaveBeenCalledOnce()
    expect(next).not.toHaveBeenCalled()
  })

  it('prevents the browser default for a handled key', () => {
    renderHook(() => useKeyboardShortcuts({ 'ctrl+s': vi.fn() }))
    const event = press({ key: 's', ctrlKey: true })
    expect(event.defaultPrevented).toBe(true)
  })

  it('ignores keys while the user is typing in an input', () => {
    const handler = vi.fn()
    renderHook(() => useKeyboardShortcuts({ n: handler }))

    const input = document.createElement('input')
    document.body.appendChild(input)
    press({ key: 'n' }, input)

    expect(handler).not.toHaveBeenCalled()
    input.remove()
  })

  it('does nothing when disabled', () => {
    const handler = vi.fn()
    renderHook(() => useKeyboardShortcuts({ n: handler }, false))
    press({ key: 'n' })
    expect(handler).not.toHaveBeenCalled()
  })

  it('unbinds on unmount', () => {
    const handler = vi.fn()
    const { unmount } = renderHook(() => useKeyboardShortcuts({ n: handler }))
    unmount()
    press({ key: 'n' })
    expect(handler).not.toHaveBeenCalled()
  })
})
