/** The Smart Select session: prompts, candidates, refinement, undo and accept. */

import { act, renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { useSmartSelect, type SmartSelectService } from '../hooks/useSmartSelect'
import type { DecodedCandidate, SegmentPrompt, SegmentationResult } from '../services/aiSegmentation'
import { ApiError } from '../services/api'
import { createMask, maskArea, maskBounds, type BinaryMask } from '../utils/mask'

const W = 100
const H = 100

function rectMask(x1: number, y1: number, x2: number, y2: number): BinaryMask {
  const mask = createMask(W, H)
  for (let y = y1; y < y2; y += 1) for (let x = x1; x < x2; x += 1) mask.data[y * W + x] = 1
  return mask
}

function candidate(mask: BinaryMask, score: number): DecodedCandidate {
  const b = maskBounds(mask)!
  return {
    mask,
    polygon: [[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]],
    bbox: b,
    area: maskArea(mask),
    score,
    parts: 1,
  }
}

function result(candidates: DecodedCandidate[]): SegmentationResult {
  return {
    candidates, bestIndex: 0, model: 'sam2.1_t.pt', modelFamily: 'SAM 2.1', device: 'cpu',
    embeddingCached: false, encodeSeconds: 0, elapsedSeconds: 0.1,
  }
}

/** A stand-in model: a 20x20 square around the first positive click. */
function fakeService() {
  const segment = vi.fn(async (_imageId: number, prompt: SegmentPrompt) => {
    if (prompt.box) {
      const { x1, y1, x2, y2 } = prompt.box
      return result([candidate(rectMask(x1, y1, x2, y2), 0.97)])
    }
    const first = prompt.points.find((point) => point.positive)!
    const mask = rectMask(first.x - 10, first.y - 10, first.x + 10, first.y + 10)
    for (const point of prompt.points.filter((p) => !p.positive)) {
      mask.data[point.y * W + point.x] = 0
    }
    if (prompt.points.length > 1) return result([candidate(mask, 0.95)])
    // One click is ambiguous: the whole object and a detail of it.
    return result([
      candidate(mask, 0.9),
      candidate(rectMask(first.x - 2, first.y - 2, first.x + 2, first.y + 2), 0.4),
    ])
  })
  const polygonize = vi.fn(async (_imageId: number, mask: BinaryMask) => {
    const b = maskBounds(mask)!
    return {
      polygon: [[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]],
      bbox: [b.x1, b.y1, b.x2, b.y2],
      area: maskArea(mask),
      parts: 1,
    }
  })
  return { segment, polygonize } as unknown as SmartSelectService & {
    segment: typeof segment
    polygonize: typeof polygonize
  }
}

function setup(service = fakeService()) {
  const hook = renderHook(
    ({ imageId }) => useSmartSelect(imageId, W, H, service),
    { initialProps: { imageId: 1 as number | null } },
  )
  return { ...hook, service }
}

async function settle(hook: ReturnType<typeof setup>) {
  await waitFor(() => expect(hook.result.current.loading).toBe(false))
}

describe('useSmartSelect', () => {
  it('starts empty with nothing to accept', () => {
    const { result: r } = setup()
    expect(r.current.isEmpty).toBe(true)
    expect(r.current.mask).toBeNull()
    expect(r.current.hasSelection).toBe(false)
  })

  it('a positive click produces ranked candidates and a mask', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    expect(hook.result.current.loading).toBe(true)
    await settle(hook)

    expect(hook.service.segment).toHaveBeenCalledWith(
      1,
      { points: [{ x: 50, y: 50, positive: true }], box: null },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    )
    expect(hook.result.current.candidates.map((c) => c.score)).toEqual([0.9, 0.4])
    expect(maskArea(hook.result.current.mask!)).toBe(400)
  })

  it('switching candidates changes the mask and is undoable', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)

    act(() => hook.result.current.selectCandidate(1))
    expect(maskArea(hook.result.current.mask!)).toBe(16)
    act(() => hook.result.current.undo())
    expect(maskArea(hook.result.current.mask!)).toBe(400)
  })

  it('a negative point is sent with the positive one and refines the mask', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)
    act(() => hook.result.current.addPoint({ x: 45, y: 45, positive: false }))
    await settle(hook)

    const [, prompt] = hook.service.segment.mock.calls.at(-1)!
    expect(prompt.points).toEqual([
      { x: 50, y: 50, positive: true },
      { x: 45, y: 45, positive: false },
    ])
    expect(hook.result.current.mask!.data[45 * W + 45]).toBe(0)
  })

  it('a box prompt segments the object inside it', async () => {
    const hook = setup()
    act(() => hook.result.current.setBox({ x1: 10, y1: 20, x2: 30, y2: 60 }))
    await settle(hook)
    expect(maskBounds(hook.result.current.mask!)).toEqual({ x1: 10, y1: 20, x2: 30, y2: 60 })
  })

  it('brush edits survive a new click, undo without re-asking the model', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)

    // Paint an area the model missed.
    act(() => {
      hook.result.current.beginStroke({ x: 5, y: 5 }, 'add', 2)
      hook.result.current.extendStroke({ x: 20, y: 5 })
      hook.result.current.endStroke()
    })
    expect(hook.result.current.mask!.data[5 * W + 12]).toBe(1)

    act(() => hook.result.current.addPoint({ x: 55, y: 55, positive: true }))
    await settle(hook)
    expect(hook.result.current.mask!.data[5 * W + 12]).toBe(1) // stroke replayed
    const calls = hook.service.segment.mock.calls.length

    act(() => hook.result.current.undo()) // the second click: cached result reused
    await settle(hook)
    expect(hook.service.segment.mock.calls.length).toBe(calls)
    expect(hook.result.current.mask!.data[5 * W + 12]).toBe(1)

    act(() => hook.result.current.undo()) // the stroke
    expect(hook.result.current.mask!.data[5 * W + 12]).toBe(0)
    act(() => hook.result.current.redo())
    expect(hook.result.current.mask!.data[5 * W + 12]).toBe(1)
  })

  it('the eraser removes pixels from the selection', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)
    act(() => {
      hook.result.current.beginStroke({ x: 50, y: 50 }, 'erase', 3)
      hook.result.current.endStroke()
    })
    expect(hook.result.current.mask!.data[50 * W + 50]).toBe(0)
  })

  it('accept traces the refined mask into annotation geometry', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)

    let accepted: Awaited<ReturnType<typeof hook.result.current.accept>> | null = null
    await act(async () => {
      accepted = await hook.result.current.accept()
    })

    expect(hook.service.polygonize).toHaveBeenCalledTimes(1)
    expect(accepted).toEqual({
      polygon: [[40, 40], [60, 40], [60, 60], [40, 60]],
      bbox: { x1: 40, y1: 40, x2: 60, y2: 60 },
      area: 400,
      parts: 1,
    })
  })

  it('refuses to accept an empty selection', async () => {
    const hook = setup()
    await expect(hook.result.current.accept()).rejects.toThrow(/Nothing is selected/)
  })

  it('reject (reset) discards the session and its history', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)
    act(() => hook.result.current.reset())
    expect(hook.result.current.isEmpty).toBe(true)
    expect(hook.result.current.mask).toBeNull()
    expect(hook.result.current.canUndo).toBe(false)
  })

  it('shows a readable message when the model finds nothing', async () => {
    const service = fakeService()
    service.segment.mockRejectedValueOnce(
      new ApiError('No object was found there.', 422, 'no_object_found'),
    )
    const hook = setup(service)
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)
    expect(hook.result.current.error).toBe('No object was found there.')
  })

  it('a different image starts a fresh session', async () => {
    const hook = setup()
    act(() => hook.result.current.addPoint({ x: 50, y: 50, positive: true }))
    await settle(hook)
    hook.rerender({ imageId: 2 })
    expect(hook.result.current.isEmpty).toBe(true)
    expect(hook.result.current.candidates).toEqual([])
  })
})
