/**
 * Typed client for the local backend.
 *
 * Every request goes to the same origin (proxied to 127.0.0.1:8000 in dev).
 * There is no other base URL in this application, by design.
 */

import type {
  ActiveLearningResponse,
  Annotation,
  AttributeDefinition,
  AttributeValues,
  AutoAnnotateResult,
  ClassLabel,
  Dataset,
  DatasetStats,
  DeviceInfo,
  DifficultExamplesResponse,
  EvaluationResult,
  ImageMeta,
  ImportResult,
  InferenceResponse,
  InterchangeResult,
  ModelOption,
  PackageImportResponse,
  Page,
  PixelRect,
  Polygon,
  PolygonizeResponse,
  PreviewSample,
  Project,
  ProjectSettings,
  ProjectTemplate,
  RleMask,
  SegmentResponse,
  SmartBoxPoint,
  SmartBoxResponse,
  SmartSelectStatus,
  SystemInfo,
  TaskType,
  TrainedModel,
  TrainingRun,
  TrainingStatus,
  ValidationReport,
} from '../types'

const API_BASE = '/api'

/** An error carrying the backend's readable message rather than a stack trace. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string = 'error',
    readonly detail?: string,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

/** Thrown when a request was deliberately cancelled; callers ignore it. */
export class AbortedError extends Error {
  constructor() {
    super('Request cancelled')
    this.name = 'AbortedError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers:
        init?.body instanceof FormData
          ? init?.headers
          : { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    })
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === 'AbortError') {
      throw new AbortedError()
    }
    throw new ApiError(
      'Could not reach the local backend. Is it running on port 8000?',
      0,
      'network_error',
      String(cause),
    )
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`
    let code = 'error'
    let detail: string | undefined
    try {
      const body = await response.json()
      message = body.message ?? message
      code = body.code ?? code
      detail = body.detail
    } catch {
      // The body was not JSON; keep the generic message.
    }
    throw new ApiError(message, response.status, code, detail)
  }

  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

const get = <T,>(path: string) => request<T>(path)
const post = <T,>(path: string, body?: unknown) =>
  request<T>(path, { method: 'POST', body: JSON.stringify(body ?? {}) })
const put = <T,>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PUT', body: JSON.stringify(body ?? {}) })
const patch = <T,>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PATCH', body: JSON.stringify(body ?? {}) })
const del = <T,>(path: string) => request<T>(path, { method: 'DELETE' })

export const api = {
  // --- System --------------------------------------------------------
  health: () => get<{ status: string; offline: boolean }>('/system/health'),
  info: () => get<SystemInfo>('/system/info'),
  devices: () => get<DeviceInfo>('/system/devices'),
  modelOptions: (task: TaskType = 'detect') => get<ModelOption[]>(`/system/models?task=${task}`),

  // --- Projects ------------------------------------------------------
  listProjects: () => get<Project[]>('/projects'),
  getProject: (id: number) => get<Project>(`/projects/${id}`),
  projectTemplates: () => get<ProjectTemplate[]>('/projects/templates'),
  createProject: (body: {
    name: string
    description?: string
    classes?: string[]
    task?: TaskType
    template?: string | null
    attribute_schema?: AttributeDefinition[]
    settings?: ProjectSettings
  }) =>
    post<Project>('/projects', body),
  updateProject: (
    id: number,
    body: {
      name?: string
      description?: string
      task?: TaskType
      settings?: ProjectSettings
      attribute_schema?: AttributeDefinition[]
    },
  ) =>
    patch<Project>(`/projects/${id}`, body),
  deleteProject: (id: number, deleteFiles = false) =>
    del<{ message: string }>(`/projects/${id}?delete_files=${deleteFiles}`),

  // --- Classes -------------------------------------------------------
  listClasses: (projectId: number) => get<ClassLabel[]>(`/projects/${projectId}/classes`),
  addClass: (projectId: number, body: { name: string; color?: string }) =>
    post<ClassLabel>(`/projects/${projectId}/classes`, body),
  updateClass: (projectId: number, classId: number, body: { name?: string; color?: string }) =>
    patch<ClassLabel>(`/projects/${projectId}/classes/${classId}`, body),
  deleteClass: (projectId: number, classId: number) =>
    del<{ message: string }>(`/projects/${projectId}/classes/${classId}`),

  // --- Images --------------------------------------------------------
  importFolder: (projectId: number, body: { directory: string; recursive?: boolean }) =>
    post<ImportResult>(`/projects/${projectId}/import`, body),
  listImages: (
    projectId: number,
    params: { offset?: number; limit?: number; annotated?: boolean; search?: string } = {},
  ) => {
    const query = new URLSearchParams()
    if (params.offset !== undefined) query.set('offset', String(params.offset))
    if (params.limit !== undefined) query.set('limit', String(params.limit))
    if (params.annotated !== undefined) query.set('annotated', String(params.annotated))
    if (params.search) query.set('search', params.search)
    return get<Page<ImageMeta>>(`/projects/${projectId}/images?${query}`)
  },
  getImage: (imageId: number) => get<ImageMeta>(`/images/${imageId}`),
  imageFileUrl: (imageId: number) => `${API_BASE}/images/${imageId}/file`,
  thumbnailUrl: (imageId: number) => `${API_BASE}/images/${imageId}/thumbnail`,
  neighbours: (imageId: number) =>
    get<{ previous_id: number | null; next_id: number | null }>(`/images/${imageId}/neighbours`),
  updateImage: (
    imageId: number,
    body: { is_annotated?: boolean; split?: string; attributes?: AttributeValues },
  ) =>
    patch<ImageMeta>(`/images/${imageId}`, body),
  deleteImage: (imageId: number) => del<{ message: string }>(`/images/${imageId}`),

  // --- Annotations ---------------------------------------------------
  listAnnotations: (imageId: number) => get<Annotation[]>(`/images/${imageId}/annotations`),
  /** Atomic save of the whole box set — this is what auto-save calls. */
  saveAnnotations: (
    imageId: number,
    annotations: {
      class_label_id: number
      x1: number
      y1: number
      x2: number
      y2: number
      polygon?: Polygon | null
    }[],
  ) => put<Annotation[]>(`/images/${imageId}/annotations`, { annotations, mark_reviewed: true }),
  /** Copy another image's boxes onto this one (no model needed). */
  copyAnnotations: (imageId: number, fromImageId?: number | null) =>
    post<Annotation[]>(`/images/${imageId}/copy-annotations`, {
      from_image_id: fromImageId ?? null,
      replace: true,
      scale_to_fit: true,
    }),
  /** Ask the segmentation model for the border of the clicked object. */
  smartBox: (imageId: number, points: SmartBoxPoint[], signal?: AbortSignal, model?: string) =>
    request<SmartBoxResponse>(`/images/${imageId}/smart-box`, {
      method: 'POST',
      body: JSON.stringify({ points, model: model ?? null }),
      signal,
    }),
  /** Pre-label one image with a trained model. */
  autoAnnotate: (
    imageId: number,
    body: { run_id?: string | null; confidence_threshold?: number; replace?: boolean } = {},
  ) => post<AutoAnnotateResult>(`/images/${imageId}/auto-annotate`, body),
  /** Pre-label many images at once. */
  autoAnnotateProject: (
    projectId: number,
    body: {
      run_id?: string | null
      confidence_threshold?: number
      only_unannotated?: boolean
      max_images?: number
    } = {},
  ) => post<AutoAnnotateResult>(`/projects/${projectId}/auto-annotate`, body),

  // --- Smart Select (local AI segmentation) --------------------------
  /** Which segmentation model and device are in use, and whether it is loaded. */
  aiStatus: () => get<SmartSelectStatus>('/ai/status'),
  /** Segment one object from clicks and/or a box. The image never leaves the machine. */
  segment: (
    body: {
      image_id: number
      points: SmartBoxPoint[]
      box: PixelRect | null
      multimask?: boolean | null
      model?: string | null
    },
    signal?: AbortSignal,
  ) =>
    request<SegmentResponse>('/ai/segment', {
      method: 'POST',
      body: JSON.stringify(body),
      signal,
    }),
  /** Trace a (hand-refined) mask into the polygon stored on an annotation. */
  polygonize: (body: { image_id: number; mask: RleMask; tolerance?: number | null }, signal?: AbortSignal) =>
    request<PolygonizeResponse>('/ai/polygonize', {
      method: 'POST',
      body: JSON.stringify(body),
      signal,
    }),

  yoloPreview: (imageId: number) =>
    get<{ filename: string; lines: string[]; content: string }>(`/images/${imageId}/yolo`),

  // --- Datasets ------------------------------------------------------
  datasetStats: (projectId: number) => get<DatasetStats>(`/projects/${projectId}/dataset/stats`),
  validateDataset: (projectId: number, datasetId?: number) =>
    post<ValidationReport>(
      `/projects/${projectId}/dataset/validate${datasetId ? `?dataset_id=${datasetId}` : ''}`,
    ),
  generateDataset: (
    projectId: number,
    body: {
      split?: { train: number; val: number; test: number }
      seed?: number
      copy_images?: boolean
      include_background_images?: boolean
      label_format?: 'detect' | 'segment' | null
    },
  ) => post<Dataset>(`/projects/${projectId}/dataset/generate`, body),
  listDatasets: (projectId: number) => get<Dataset[]>(`/projects/${projectId}/datasets`),
  previewDataset: (projectId: number, count = 12, seed?: number) =>
    get<PreviewSample[]>(
      `/projects/${projectId}/dataset/preview?count=${count}${seed !== undefined ? `&seed=${seed}` : ''}`,
    ),
  exportDatasetUrl: (datasetId: number) => `${API_BASE}/datasets/${datasetId}/export`,
  importYoloDataset: (projectId: number, body: { directory: string }) =>
    post<{
      imported_images: number
      imported_annotations: number
      created_classes: string[]
      errors: string[]
    }>(`/projects/${projectId}/dataset/import`, body),

  // --- COCO and project packages -----------------------------------
  exportCocoUrl: (projectId: number) => `${API_BASE}/projects/${projectId}/export/coco`,
  exportPackageUrl: (projectId: number, includeImages = true) =>
    `${API_BASE}/projects/${projectId}/export/package?include_images=${includeImages}`,
  importCoco: (projectId: number, body: { json_path: string; images_dir?: string | null }) =>
    post<InterchangeResult>(`/projects/${projectId}/import/coco`, body),
  importPackage: (body: { path: string; name?: string | null; images_dir?: string | null }) =>
    post<PackageImportResponse>('/projects/import/package', body),

  // --- Training ------------------------------------------------------
  startTraining: (
    projectId: number,
    body: {
      dataset_id?: number | null
      training_mode?: 'pretrained' | 'continue'
      model_size?: string
      base_run_id?: string | null
      epochs?: number
      imgsz?: number | null
      batch_size?: number
      learning_rate?: number
      device?: string
      workers?: number
    },
  ) => post<TrainingRun>(`/projects/${projectId}/training/start`, body),
  stopTraining: (runId: string) => post<TrainingRun>(`/training/${runId}/stop`),
  trainingStatus: (runId: string) => get<TrainingStatus>(`/training/${runId}/status`),
  listTrainingRuns: (projectId: number) => get<TrainingRun[]>(`/projects/${projectId}/training`),
  activeRun: (projectId: number) => get<TrainingRun | null>(`/projects/${projectId}/training/active`),
  listModels: (projectId: number) => get<TrainedModel[]>(`/projects/${projectId}/models`),

  // --- Evaluation ----------------------------------------------------
  evaluate: (runId: string, split: 'val' | 'test' = 'val', device = 'auto') =>
    post<EvaluationResult>(`/training/${runId}/evaluate`, { split, device }),
  difficultExamples: (runId: string, split: 'val' | 'test' = 'val', limit = 50) =>
    get<DifficultExamplesResponse>(
      `/training/${runId}/difficult-examples?split=${split}&limit=${limit}`,
    ),
  artifactUrl: (runId: string, name: string) =>
    `${API_BASE}/training/${runId}/artifacts/${encodeURIComponent(name)}`,

  // --- Inference -----------------------------------------------------
  predict: (body: {
    project_id: number
    run_id?: string | null
    image_id?: number | null
    image_path?: string | null
    directory?: string | null
    confidence_threshold?: number
    iou_threshold?: number
    device?: string
  }) => post<InferenceResponse>('/inference', body),
  predictUpload: (projectId: number, file: File, runId: string | null, confidence: number) => {
    const form = new FormData()
    form.append('file', file)
    const query = new URLSearchParams({ confidence_threshold: String(confidence) })
    if (runId) query.set('run_id', runId)
    return request<InferenceResponse>(
      `/projects/${projectId}/inference/upload?${query}`,
      { method: 'POST', body: form },
    )
  },
  predictionImageUrl: (runId: string, name: string) =>
    `${API_BASE}/inference/${runId}/image?name=${encodeURIComponent(name)}`,
  activeLearning: (body: {
    project_id: number
    run_id?: string | null
    directory?: string | null
    low_confidence_threshold?: number
    max_images?: number
    import_candidates?: boolean
  }) => post<ActiveLearningResponse>('/active-learning', body),
}
