/**
 * Shared types mirroring the backend Pydantic schemas.
 *
 * Coordinate convention: every box crossing the API is in ORIGINAL IMAGE
 * PIXELS. The canvas converts to/from screen space at render time only.
 */

export interface ClassLabel {
  id: number
  project_id: number
  name: string
  class_index: number
  color: string
}

export interface ProjectStats {
  total_images: number
  annotated_images: number
  unannotated_images: number
  total_annotations: number
  class_count: number
  completion_percent: number
}

/** What a project's labels mean; decides tools, export format and model. */
export type TaskType = 'detect' | 'segment' | 'classify'

export const TASK_LABELS: Record<TaskType, string> = {
  detect: 'Object detection',
  segment: 'Instance segmentation',
  classify: 'Image classification',
}

export const TASK_HINTS: Record<TaskType, string> = {
  detect: 'Draw boxes around objects. Trains a YOLO detector.',
  segment: 'Outline objects with polygons or Smart Select. Trains a YOLO segmentation model.',
  classify: 'Give each whole image one class. Trains a YOLO classifier.',
}

export interface SplitDefaults {
  train: number
  val: number
  test: number
}

export interface ProjectSettings {
  model_size: 'nano' | 'small' | 'medium' | 'large'
  imgsz: number | null
  epochs: number
  batch_size: number
  split: SplitDefaults
}

export type AttributeType = 'select' | 'boolean' | 'text' | 'number'

/** One image-level field filled in for every image, e.g. a test result. */
export interface AttributeDefinition {
  key: string
  label: string
  type: AttributeType
  options: string[]
  required: boolean
}

export type AttributeValue = string | number | boolean
export type AttributeValues = Record<string, AttributeValue>

export interface ProjectTemplate {
  key: string
  name: string
  description: string
  task: TaskType
  classes: string[]
  attribute_schema: AttributeDefinition[]
  settings: ProjectSettings
}

export interface Project {
  id: number
  name: string
  slug: string
  description: string
  task: TaskType
  settings: ProjectSettings
  attribute_schema: AttributeDefinition[]
  created_at: string
  updated_at: string
  classes: ClassLabel[]
  stats: ProjectStats
}

export interface ImageMeta {
  id: number
  project_id: number
  filename: string
  file_path: string
  width: number
  height: number
  is_annotated: boolean
  annotation_count: number
  split: string | null
  attributes: AttributeValues
  created_at: string
}

export interface Annotation {
  id: number
  image_id: number
  class_label_id: number
  class_name: string
  class_index: number
  color: string
  x1: number
  y1: number
  x2: number
  y2: number
  source: string
  confidence: number | null
  /** Segmentation outline in image pixels; the box is its bounds. */
  polygon?: Polygon | null
  created_at: string
}

/** `[[x, y], ...]` in original image pixels. */
export type Polygon = number[][]

/** A box being edited on the canvas. `id` is null until it has been saved. */
export interface EditableBox {
  id: number | null
  /** Stable key for React lists and selection, independent of the server id. */
  key: string
  classLabelId: number
  x1: number
  y1: number
  x2: number
  y2: number
  /**
   * Where the box came from. "manual" is confirmed human work; "model" and
   * "copy" are unconfirmed suggestions, drawn dashed until the user saves.
   */
  source?: string
  /** Model confidence, when the box came from auto-labelling. */
  confidence?: number | null
  /**
   * Segmentation outline (from Smart Select). When present the box is kept
   * equal to its bounds, and moving/resizing the box carries the outline.
   */
  polygon?: Polygon | null
}

export interface AutoAnnotateResult {
  image_id: number | null
  images_processed: number
  images_with_suggestions: number
  annotations_created: number
  skipped_unmapped_classes: string[]
  errors: string[]
  annotations: Annotation[]
}

export interface Page<T> {
  items: T[]
  total: number
  offset: number
  limit: number
}

export interface DatasetStats {
  total_images: number
  annotated_images: number
  unannotated_images: number
  total_annotations: number
  class_count: number
  per_class_counts: Record<string, number>
}

export interface ValidationIssue {
  level: 'error' | 'warning' | 'info'
  code: string
  message: string
  image: string | null
}

export interface ValidationReport {
  ok: boolean
  image_count: number
  label_file_count: number
  annotation_count: number
  class_count: number
  error_count: number
  warning_count: number
  issues: ValidationIssue[]
  summary: string[]
}

export interface Dataset {
  id: number
  project_id: number
  version: string
  root_path: string
  train_count: number
  val_count: number
  test_count: number
  annotation_count: number
  class_count: number
  seed: number
  config: Record<string, unknown>
  created_at: string
}

export interface PreviewBox {
  x1: number
  y1: number
  x2: number
  y2: number
  label: string
  color: string
}

export interface PreviewSample {
  image_id: number
  filename: string
  width: number
  height: number
  boxes: PreviewBox[]
}

export interface DeviceInfo {
  torch_available: boolean
  torch_version: string | null
  cuda_available: boolean
  mps_available: boolean
  devices: { id: string; name: string }[]
  recommended: string
}

export interface ModelOption {
  key: string
  size: string
  weights: string
  label: string
  description: string
  is_default: boolean
  task?: TaskType
}

export interface TrainingRun {
  id: number
  project_id: number
  dataset_id: number | null
  run_id: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'stopped'
  training_mode: string
  base_model: string
  base_run_id: string | null
  epochs: number
  current_epoch: number
  imgsz: number
  batch_size: number
  learning_rate: number
  device: string
  output_dir: string
  best_weights_path: string | null
  last_weights_path: string | null
  metrics: Record<string, unknown>
  config: Record<string, unknown>
  error_message: string | null
  started_at: string | null
  finished_at: string | null
  created_at: string
}

export interface TrainingMetrics {
  epoch: number
  train_box_loss: number | null
  train_cls_loss: number | null
  train_dfl_loss: number | null
  val_box_loss: number | null
  val_cls_loss: number | null
  val_dfl_loss: number | null
  precision: number | null
  recall: number | null
  map50: number | null
  map50_95: number | null
  train_seg_loss?: number | null
  val_seg_loss?: number | null
  mask_map50?: number | null
  mask_map50_95?: number | null
  train_loss?: number | null
  val_loss?: number | null
  top1?: number | null
  top5?: number | null
}

export interface TrainingStatus {
  run_id: string
  status: TrainingRun['status']
  current_epoch: number
  total_epochs: number
  progress_percent: number
  latest: TrainingMetrics
  history: TrainingMetrics[]
  error_message: string | null
  log_tail: string[]
}

export interface TrainedModel {
  run_id: string
  project_id: number
  status: string
  weights_path: string
  weights_kind: 'best' | 'last'
  epochs: number
  metrics: Record<string, unknown>
  dataset_version: string | null
  created_at: string
}

export interface EvaluationResult {
  run_id: string
  split: string
  precision: number | null
  recall: number | null
  map50: number | null
  map50_95: number | null
  mask_map50?: number | null
  mask_map50_95?: number | null
  top1?: number | null
  top5?: number | null
  task?: TaskType
  per_class: Record<string, unknown>[]
  artifacts: Record<string, string>
}

export interface Detection {
  class_id: number
  class_name: string
  confidence: number
  bbox: { x1: number; y1: number; x2: number; y2: number }
  polygon?: Polygon | null
}

export interface ClassScore {
  class_id: number
  class_name: string
  confidence: number
}

export interface ImageResult {
  image: string
  image_path: string
  width: number
  height: number
  detections: Detection[]
  top_classes?: ClassScore[]
  annotated_path: string | null
  error: string | null
}

export interface InferenceResponse {
  run_id: string
  output_dir: string
  image_count: number
  detection_count: number
  results: ImageResult[]
}

export interface CandidateImage {
  image_path: string
  filename: string
  reason: string
  max_confidence: number | null
  min_confidence: number | null
  detection_count: number
  imported_image_id: number | null
}

export interface ActiveLearningResponse {
  run_id: string
  scanned: number
  candidates: CandidateImage[]
  imported: number
}

export interface DifficultExample {
  image_path: string
  filename: string
  category: string
  detail: string
  ground_truth_count: number
  detection_count: number
  max_confidence: number | null
}

export interface DifficultExamplesResponse {
  run_id: string
  split: string
  scanned: number
  examples: DifficultExample[]
}

export interface ImportResult {
  imported: number
  skipped_duplicates: number
  skipped_existing: number
  failed: number
  errors: string[]
  total_found: number
}

export interface SystemInfo {
  data_root: string
  models_dir: string
  database_path: string
  detected_device: string
  cuda_available: boolean
  torch_available: boolean
  smart_select?: SmartSelectStatus
  privacy: {
    external_services: string[]
    telemetry: boolean
    images_leave_machine: boolean
    note: string
  }
}


export interface SmartBoxPoint {
  x: number
  y: number
  positive: boolean
}

export interface SmartBoxResponse {
  x1: number
  y1: number
  x2: number
  y2: number
  confidence: number | null
  elapsed_seconds: number
}

// --- Smart Select (AI-assisted segmentation) -----------------------------

/** Row-major run-length mask: `size` is [height, width], counts start with zeros. */
export interface RleMask {
  size: number[]
  counts: number[]
}

export interface PixelRect {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface MaskCandidateRead {
  mask: RleMask
  polygon: Polygon
  /** [x1, y1, x2, y2] */
  bbox: number[]
  area: number
  score: number | null
  parts: number
}

export interface SegmentResponse {
  image_id: number
  width: number
  height: number
  model: string
  model_family: string
  device: string
  candidates: MaskCandidateRead[]
  best_index: number
  embedding_cached: boolean
  encode_seconds: number
  elapsed_seconds: number
}

export interface PolygonizeResponse {
  polygon: Polygon
  bbox: number[]
  area: number
  parts: number
}

export interface SmartSelectStatus {
  available: boolean
  model: string
  model_family: string
  device: string
  loaded: boolean
  weights_present: boolean
  download_allowed: boolean
  busy: boolean
  cached_images: number
  allowed_models: string[]
  last_error: string | null
}

export interface InterchangeResult {
  imported_images: number
  imported_annotations: number
  created_classes: string[]
  skipped: number
  errors: string[]
}

export interface PackageImportResponse {
  project_id: number
  project_name: string
  result: InterchangeResult
}
