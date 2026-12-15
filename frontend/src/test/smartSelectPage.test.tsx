/**
 * End-to-end Smart Select flow on the real annotation page, against a mocked
 * local API:
 *
 *   open image -> Smart Select -> click object -> mask -> refine -> class
 *   -> accept -> save -> undo -> reload -> annotation still there
 */

import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { AnnotationPage } from '../pages/Annotation'
import type { Annotation, ImageMeta, Project } from '../types'
import { createMask, decodeRle, encodeRle, maskArea, maskBounds } from '../utils/mask'

const mocks = vi.hoisted(() => ({ api: {} as Record<string, ReturnType<typeof vi.fn>> }))

vi.mock('../services/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../services/api')>()
  return { ...actual, api: mocks.api }
})

const project = {
  id: 1, name: 'Kits', slug: 'kits', description: '', created_at: '', updated_at: '',
  classes: [
    { id: 1, project_id: 1, name: 'person', class_index: 0, color: '#0a84ff' },
    { id: 2, project_id: 1, name: 'pregnancy_test', class_index: 1, color: '#ff3b30' },
  ],
  stats: {
    total_images: 1, annotated_images: 0, unannotated_images: 1,
    total_annotations: 0, class_count: 2, completion_percent: 0,
  },
} as Project

const image: ImageMeta = {
  id: 5, project_id: 1, filename: 'holding_test.jpg', file_path: '/photos/holding_test.jpg',
  width: 640, height: 480, is_annotated: false, annotation_count: 0, split: null,
  attributes: {}, created_at: '',
}

/** The "model" finds a 100x80 test kit around the click. */
function objectMask() {
  const mask = createMask(640, 480)
  for (let y = 185; y < 265; y += 1) mask.data.fill(1, y * 640 + 250, y * 640 + 350)
  return mask
}

let stored: Annotation[] = []

beforeEach(() => {
  stored = []
  const mask = objectMask()
  Object.assign(mocks.api, {
    getProject: vi.fn().mockResolvedValue(project),
    listImages: vi.fn().mockResolvedValue({ items: [image], total: 1, offset: 0, limit: 100 }),
    getImage: vi.fn().mockResolvedValue(image),
    listAnnotations: vi.fn(async () => stored),
    listModels: vi.fn().mockResolvedValue([]),
    neighbours: vi.fn().mockResolvedValue({ previous_id: null, next_id: null }),
    imageFileUrl: vi.fn(() => '/api/images/5/file'),
    thumbnailUrl: vi.fn(() => '/api/images/5/thumbnail'),
    aiStatus: vi.fn().mockResolvedValue({
      available: true, model: 'sam2.1_t.pt', model_family: 'SAM 2.1', device: 'cpu',
      loaded: true, weights_present: true, download_allowed: true, busy: false,
      cached_images: 1, allowed_models: ['sam2.1_t.pt'], last_error: null,
    }),
    segment: vi.fn().mockResolvedValue({
      image_id: 5, width: 640, height: 480, model: 'sam2.1_t.pt', model_family: 'SAM 2.1',
      device: 'cpu', best_index: 0, embedding_cached: false, encode_seconds: 3.9,
      elapsed_seconds: 4.1,
      candidates: [
        {
          mask: encodeRle(mask), polygon: [[250, 185], [350, 185], [350, 265], [250, 265]],
          bbox: [250, 185, 350, 265], area: maskArea(mask), score: 0.96, parts: 1,
        },
      ],
    }),
    polygonize: vi.fn(async ({ mask }: { mask: { size: number[]; counts: number[] } }) => {
      const b = maskBounds(decodeRle(mask))!
      return {
        polygon: [[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]],
        bbox: [b.x1, b.y1, b.x2, b.y2],
        area: maskArea(decodeRle(mask)),
        parts: 1,
      }
    }),
    saveAnnotations: vi.fn(async (_id: number, payload: Annotation[]) => {
      stored = payload.map((item, index) => ({
        ...item, id: index + 1, image_id: 5, class_name: '', class_index: 0, color: '',
        source: 'manual', confidence: null, created_at: '',
      }))
      return stored
    }),
    copyAnnotations: vi.fn(),
    autoAnnotate: vi.fn(),
    addClass: vi.fn(),
  })
})

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/projects/1/annotate?image=5']}>
      <Routes>
        <Route path="/projects/:projectId/annotate" element={<AnnotationPage />} />
      </Routes>
    </MemoryRouter>,
  )
}

// The filename also appears in the sidebar, so address the caption itself.
const caption = () => {
  const element = document.querySelector<HTMLElement>('.canvas-caption')
  if (!element) throw new Error('The canvas caption is not rendered yet')
  return element
}

describe('Smart Select on the annotation page', () => {
  it('click, refine, accept, save, undo and reload', async () => {
    const page = renderPage()
    const canvas = await screen.findByTestId('annotation-canvas')

    // Activate the tool.
    fireEvent.click(screen.getByRole('button', { name: /Smart Select/ }))
    const panel = await screen.findByTestId('smart-select-panel')
    expect(await within(panel).findByText(/SAM 2.1 on CPU/)).toBeInTheDocument()

    // Click the object: the model is asked in image pixels, for this image.
    fireEvent.pointerDown(canvas, { clientX: 300, clientY: 225, button: 0 })
    fireEvent.pointerUp(canvas, { clientX: 300, clientY: 225, button: 0 })
    await waitFor(() => expect(mocks.api.segment).toHaveBeenCalledTimes(1))
    expect(mocks.api.segment.mock.calls[0][0]).toEqual({
      image_id: 5, points: [{ x: 300, y: 225, positive: true }], box: null,
    })
    const accept = within(panel).getByRole('button', { name: /Accept/ })
    await waitFor(() => expect(accept).toBeEnabled())

    // Refine: erase the top-left corner of the mask.
    fireEvent.click(within(panel).getByRole('button', { name: /Remove area/ }))
    fireEvent.pointerDown(canvas, { clientX: 250, clientY: 185, button: 0 })
    fireEvent.pointerUp(canvas, { clientX: 250, clientY: 185, button: 0 })

    // Pick the class, then accept.
    fireEvent.change(within(panel).getByLabelText('Class for the selection'), {
      target: { value: '2' },
    })
    fireEvent.click(accept)

    await waitFor(() => expect(mocks.api.polygonize).toHaveBeenCalledTimes(1))
    const sentMask = decodeRle(mocks.api.polygonize.mock.calls[0][0].mask)
    expect(sentMask.width).toBe(640)
    expect(maskArea(sentMask)).toBeLessThan(maskArea(objectMask())) // the erase was applied
    await waitFor(() => expect(caption()).toHaveTextContent('1 box'))

    // Save: the annotation carries its class and polygon.
    fireEvent.click(screen.getByRole('button', { name: /^Save/ }))
    await waitFor(() => expect(mocks.api.saveAnnotations).toHaveBeenCalled())
    const [imageId, payload] = mocks.api.saveAnnotations.mock.calls.at(-1)!
    expect(imageId).toBe(5)
    expect(payload).toHaveLength(1)
    expect(payload[0].class_label_id).toBe(2)
    expect(payload[0].polygon).toHaveLength(4)
    expect([payload[0].x2, payload[0].y2]).toEqual([350, 265])

    // Ctrl+Z removes the accepted annotation (the session history is empty).
    fireEvent.keyDown(window, { key: 'z', ctrlKey: true })
    await waitFor(() => expect(caption()).toHaveTextContent('0 boxes'))
    fireEvent.keyDown(window, { key: 'y', ctrlKey: true })
    await waitFor(() => expect(caption()).toHaveTextContent('1 box'))

    // Reload the page: the saved segmentation comes back intact.
    page.unmount()
    mocks.api.saveAnnotations.mockClear()
    renderPage()
    await screen.findByTestId('annotation-canvas')
    await waitFor(() => expect(caption()).toHaveTextContent('1 box'))
    fireEvent.click(screen.getByRole('button', { name: /^Save/ }))
    await waitFor(() => expect(mocks.api.saveAnnotations).toHaveBeenCalled())
    expect(mocks.api.saveAnnotations.mock.calls.at(-1)![1][0].polygon).toEqual(payload[0].polygon)
  })

  it('reject discards the selection without touching annotations', async () => {
    renderPage()
    const canvas = await screen.findByTestId('annotation-canvas')
    fireEvent.click(screen.getByRole('button', { name: /Smart Select/ }))
    const panel = await screen.findByTestId('smart-select-panel')

    fireEvent.pointerDown(canvas, { clientX: 300, clientY: 225, button: 0 })
    fireEvent.pointerUp(canvas, { clientX: 300, clientY: 225, button: 0 })
    const accept = within(panel).getByRole('button', { name: /Accept/ })
    await waitFor(() => expect(accept).toBeEnabled())

    fireEvent.click(within(panel).getByRole('button', { name: /Reject/ }))
    await waitFor(() => expect(accept).toBeDisabled())
    expect(caption()).toHaveTextContent('0 boxes')
    expect(mocks.api.polygonize).not.toHaveBeenCalled()
  })

  it('shows the backend message when the model is not installed', async () => {
    const { ApiError } = await import('../services/api')
    mocks.api.segment.mockRejectedValueOnce(
      new ApiError('The Smart Select model sam2.1_t.pt is not installed.', 503, 'model_unavailable'),
    )
    renderPage()
    const canvas = await screen.findByTestId('annotation-canvas')
    fireEvent.click(screen.getByRole('button', { name: /Smart Select/ }))
    const panel = await screen.findByTestId('smart-select-panel')

    fireEvent.pointerDown(canvas, { clientX: 300, clientY: 225, button: 0 })
    fireEvent.pointerUp(canvas, { clientX: 300, clientY: 225, button: 0 })

    expect(await within(panel).findByRole('alert')).toHaveTextContent('is not installed')
  })
})
