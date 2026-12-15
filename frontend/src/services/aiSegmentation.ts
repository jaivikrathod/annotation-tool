/**
 * Smart Select client: talks to the LOCAL segmentation endpoints only.
 *
 * Keeps the AI-specific concerns — timeouts, cancellation, mask decoding and
 * turning backend error codes into guidance — out of the canvas and the page.
 * URLs are still built exclusively in `api.ts`.
 */

import type { PixelRect, PolygonizeResponse, SmartBoxPoint, SmartSelectStatus } from '../types'
import { decodeRle, encodeRle, type BinaryMask } from '../utils/mask'
import { AbortedError, api, ApiError } from './api'

/** CPU encoding of a large photo can take several seconds; hangs cannot. */
export const SEGMENT_TIMEOUT_MS = 120_000

export interface SegmentPrompt {
  points: SmartBoxPoint[]
  box: PixelRect | null
}

export interface DecodedCandidate {
  mask: BinaryMask
  polygon: number[][]
  bbox: PixelRect
  area: number
  score: number | null
  parts: number
}

export interface SegmentationResult {
  candidates: DecodedCandidate[]
  bestIndex: number
  model: string
  modelFamily: string
  device: string
  embeddingCached: boolean
  encodeSeconds: number
  elapsedSeconds: number
}

/** A stable key for a prompt, so identical prompts reuse an earlier result. */
export function promptKey(prompt: SegmentPrompt): string {
  return JSON.stringify({
    p: prompt.points.map((point) => [round(point.x), round(point.y), point.positive ? 1 : 0]),
    b: prompt.box ? [prompt.box.x1, prompt.box.y1, prompt.box.x2, prompt.box.y2].map(round) : null,
  })
}

export function hasPrompt(prompt: SegmentPrompt): boolean {
  return prompt.box !== null || prompt.points.some((point) => point.positive)
}

async function segment(
  imageId: number,
  prompt: SegmentPrompt,
  { signal, timeoutMs = SEGMENT_TIMEOUT_MS }: { signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<SegmentationResult> {
  const controller = new AbortController()
  let timedOut = false
  const onAbort = () => controller.abort()
  signal?.addEventListener('abort', onAbort)
  if (signal?.aborted) controller.abort()
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)

  try {
    const response = await api.segment(
      { image_id: imageId, points: prompt.points, box: prompt.box },
      controller.signal,
    )
    return {
      candidates: response.candidates.map((candidate) => ({
        mask: decodeRle(candidate.mask),
        polygon: candidate.polygon,
        bbox: {
          x1: candidate.bbox[0],
          y1: candidate.bbox[1],
          x2: candidate.bbox[2],
          y2: candidate.bbox[3],
        },
        area: candidate.area,
        score: candidate.score,
        parts: candidate.parts,
      })),
      bestIndex: response.best_index,
      model: response.model,
      modelFamily: response.model_family,
      device: response.device,
      embeddingCached: response.embedding_cached,
      encodeSeconds: response.encode_seconds,
      elapsedSeconds: response.elapsed_seconds,
    }
  } catch (cause) {
    if (cause instanceof AbortedError && timedOut) {
      throw new ApiError(
        'Smart Select took too long to respond. The backend may be overloaded; try again.',
        0,
        'timeout',
      )
    }
    throw cause
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', onAbort)
  }
}

async function polygonize(imageId: number, mask: BinaryMask, signal?: AbortSignal): Promise<PolygonizeResponse> {
  return api.polygonize({ image_id: imageId, mask: encodeRle(mask) }, signal)
}

/** A human-readable sentence for any Smart Select failure. */
export function describeSegmentationError(cause: unknown): string {
  if (cause instanceof ApiError) {
    switch (cause.code) {
      case 'network_error':
        return 'Could not reach the local backend, so Smart Select is unavailable. Is it running?'
      case 'model_unavailable':
      case 'no_object_found':
      case 'timeout':
      case 'validation_error':
      case 'image_load_failed':
      case 'inference_error':
        return cause.message
      default:
        return cause.status >= 500
          ? 'Smart Select failed unexpectedly. Details are in data/logs/app.log.'
          : cause.message
    }
  }
  return cause instanceof Error ? cause.message : String(cause)
}

export const aiSegmentationService = {
  status: (): Promise<SmartSelectStatus> => api.aiStatus(),
  segment,
  polygonize,
  describeError: describeSegmentationError,
}

function round(value: number): number {
  return Math.round(value * 100) / 100
}
