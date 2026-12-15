/**
 * Global keyboard shortcuts.
 *
 * Bindings live in one place so they can be documented, tested and later made
 * user-configurable. Shortcuts are suppressed while the user is typing in an
 * input, so annotating never fights with form fields.
 */

import { useEffect } from 'react'

export interface ShortcutMap {
  [combination: string]: (event: KeyboardEvent) => void
}

/** Default bindings, documented in the README and the UI help panel. */
export const DEFAULT_SHORTCUTS = {
  delete: ['Delete', 'Backspace'],
  undo: 'ctrl+z',
  redo: 'ctrl+y',
  annotationMode: 'a',
  nextImage: 'n',
  previousImage: 'p',
  save: 's',
  fitToScreen: 'f',
  escape: 'Escape',
} as const

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  return (
    target.tagName === 'INPUT' ||
    target.tagName === 'TEXTAREA' ||
    target.tagName === 'SELECT' ||
    target.isContentEditable
  )
}

/** Normalise a key event into a lookup string such as `ctrl+z` or `n`. */
export function describeEvent(event: KeyboardEvent): string {
  const parts: string[] = []
  if (event.ctrlKey || event.metaKey) parts.push('ctrl')
  if (event.shiftKey) parts.push('shift')
  if (event.altKey) parts.push('alt')
  parts.push(event.key.length === 1 ? event.key.toLowerCase() : event.key)
  return parts.join('+')
}

export function useKeyboardShortcuts(shortcuts: ShortcutMap, enabled = true): void {
  useEffect(() => {
    if (!enabled) return undefined

    const handler = (event: KeyboardEvent) => {
      if (isTypingTarget(event.target)) return
      const handlerForCombo = shortcuts[describeEvent(event)]
      if (handlerForCombo) {
        event.preventDefault()
        handlerForCombo(event)
      }
    }

    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [shortcuts, enabled])
}
