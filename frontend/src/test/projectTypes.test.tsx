/**
 * Task-aware pages against a mocked local API: classification labelling,
 * image fields, the "New project" form and the project settings page.
 */

import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ImageAttributesPanel } from '../components/ImageAttributesPanel'
import { AnnotationPage } from '../pages/Annotation'
import { ProjectSettingsPage } from '../pages/ProjectSettings'
import { ProjectsPage } from '../pages/Projects'
import type { AttributeDefinition, ImageMeta, Project } from '../types'

const mocks = vi.hoisted(() => ({ api: {} as Record<string, ReturnType<typeof vi.fn>> }))

vi.mock('../services/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../services/api')>()
  return { ...actual, api: mocks.api }
})

const resultField: AttributeDefinition = {
  key: 'result', label: 'Test result', type: 'select',
  options: ['positive', 'negative'], required: true,
}

const stats = {
  total_images: 2, annotated_images: 0, unannotated_images: 2,
  total_annotations: 0, class_count: 2, completion_percent: 0,
}

const classifyProject: Project = {
  id: 1, name: 'Sorting', slug: 'sorting', description: '', created_at: '', updated_at: '',
  task: 'classify',
  settings: {
    model_size: 'nano', imgsz: 224, epochs: 100, batch_size: -1,
    split: { train: 0.7, val: 0.2, test: 0.1 },
  },
  attribute_schema: [resultField],
  classes: [
    { id: 11, project_id: 1, name: 'day', class_index: 0, color: '#0a84ff' },
    { id: 12, project_id: 1, name: 'night', class_index: 1, color: '#ff3b30' },
  ],
  stats,
}

const image = (id: number, filename: string): ImageMeta => ({
  id, project_id: 1, filename, file_path: `/photos/${filename}`, width: 400, height: 300,
  is_annotated: false, annotation_count: 0, split: null, attributes: {}, created_at: '',
})

const first = image(5, 'a.jpg')
const second = image(6, 'b.jpg')

beforeEach(() => {
  for (const key of Object.keys(mocks.api)) delete mocks.api[key]
  Object.assign(mocks.api, {
    getProject: vi.fn().mockResolvedValue(classifyProject),
    listImages: vi.fn().mockResolvedValue({ items: [first, second], total: 2, offset: 0, limit: 100 }),
    getImage: vi.fn(async (id: number) => (id === 5 ? first : second)),
    listAnnotations: vi.fn().mockResolvedValue([]),
    listModels: vi.fn().mockResolvedValue([]),
    neighbours: vi.fn(async (id: number) =>
      id === 5 ? { previous_id: null, next_id: 6 } : { previous_id: 5, next_id: null },
    ),
    imageFileUrl: vi.fn((id: number) => `/api/images/${id}/file`),
    thumbnailUrl: vi.fn((id: number) => `/api/images/${id}/thumbnail`),
    saveAnnotations: vi.fn().mockResolvedValue([]),
    updateImage: vi.fn(async (id: number, body: { attributes: Record<string, unknown> }) => ({
      ...(id === 5 ? first : second), attributes: body.attributes,
    })),
    addClass: vi.fn(),
  })
})

function renderAnnotation() {
  return render(
    <MemoryRouter initialEntries={['/projects/1/annotate?image=5']}>
      <Routes>
        <Route path="/projects/:projectId/annotate" element={<AnnotationPage />} />
      </Routes>
    </MemoryRouter>,
  )
}

describe('classification projects', () => {
  it('show a class picker instead of drawing tools', async () => {
    renderAnnotation()
    const picker = await screen.findByRole('radiogroup', { name: 'Image class' })
    expect(within(picker).getByRole('radio', { name: /day/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Smart Select/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Draw mode/ })).not.toBeInTheDocument()
    expect(screen.queryByTestId('annotation-canvas')).not.toBeInTheDocument()
  })

  it('a digit key labels the whole image, saves it and moves to the next image', async () => {
    renderAnnotation()
    await screen.findByText(/Press 1–9/)

    fireEvent.keyDown(window, { key: '2' })

    await waitFor(() => expect(mocks.api.saveAnnotations).toHaveBeenCalledTimes(1))
    const [imageId, payload] = mocks.api.saveAnnotations.mock.calls[0]
    expect(imageId).toBe(5)
    expect(payload).toHaveLength(1)
    expect(payload[0]).toMatchObject({ class_label_id: 12, x1: 0, y1: 0, x2: 400, y2: 300 })
    await waitFor(() => expect(mocks.api.getImage).toHaveBeenCalledWith(6))
  })

  it('stays on the image when auto-advance is off', async () => {
    renderAnnotation()
    await screen.findByText(/Press 1–9/)
    fireEvent.click(screen.getByLabelText('Next image after choosing'))

    fireEvent.click(screen.getByRole('radio', { name: /day/ }))

    expect(await screen.findByText('day', { selector: '.classify-label' })).toBeInTheDocument()
    expect(mocks.api.getImage).not.toHaveBeenCalledWith(6)
  })
})

describe('image fields', () => {
  it('save straight away when a choice is made', async () => {
    renderAnnotation()
    const select = await screen.findByLabelText('Test result')
    expect(screen.getByText(/required/)).toBeInTheDocument()

    fireEvent.change(select, { target: { value: 'negative' } })

    await waitFor(() =>
      expect(mocks.api.updateImage).toHaveBeenCalledWith(5, { attributes: { result: 'negative' } }),
    )
  })

  it('text fields save on blur, not on every key', async () => {
    const onSave = vi.fn().mockResolvedValue(undefined)
    render(
      <ImageAttributesPanel
        schema={[{ key: 'note', label: 'Note', type: 'text', options: [], required: false }]}
        values={{}}
        onSave={onSave}
      />,
    )
    const input = screen.getByLabelText('Note')
    fireEvent.change(input, { target: { value: 'faint line' } })
    expect(onSave).not.toHaveBeenCalled()
    fireEvent.blur(input)
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({ note: 'faint line' }))
  })
})

describe('new project form', () => {
  it('creates a project from a template with its task', async () => {
    Object.assign(mocks.api, {
      listProjects: vi.fn().mockResolvedValue([]),
      info: vi.fn().mockResolvedValue(null),
      projectTemplates: vi.fn().mockResolvedValue([
        {
          key: 'photo-quality', name: 'Photo quality check', description: 'Sort images.',
          task: 'classify', classes: ['good', 'blurry'], attribute_schema: [],
          settings: classifyProject.settings,
        },
      ]),
      createProject: vi.fn().mockResolvedValue({ ...classifyProject, id: 9 }),
    })
    render(
      <MemoryRouter>
        <ProjectsPage />
      </MemoryRouter>,
    )

    fireEvent.click(await screen.findByRole('button', { name: 'Photo quality check' }))
    expect(screen.getByRole('radio', { name: /Image classification/ })).toBeChecked()
    expect(screen.getByPlaceholderText('apple, banana')).toHaveValue('good, blurry')

    fireEvent.change(screen.getByPlaceholderText('Fruit Detection'), { target: { value: 'Shots' } })
    fireEvent.click(screen.getByRole('button', { name: 'Create project' }))

    await waitFor(() =>
      expect(mocks.api.createProject).toHaveBeenCalledWith({
        name: 'Shots', task: 'classify', template: 'photo-quality', classes: ['good', 'blurry'],
      }),
    )
  })
})

describe('project settings page', () => {
  it('saves task, defaults and image fields together', async () => {
    const detectProject: Project = { ...classifyProject, task: 'detect', attribute_schema: [] }
    Object.assign(mocks.api, {
      getProject: vi.fn().mockResolvedValue(detectProject),
      updateProject: vi.fn(async (_id: number, body: Partial<Project>) => ({ ...detectProject, ...body })),
      exportPackageUrl: vi.fn(() => '/package'),
      exportCocoUrl: vi.fn(() => '/coco'),
    })
    render(
      <MemoryRouter initialEntries={['/projects/1/settings']}>
        <Routes>
          <Route path="/projects/:projectId/settings" element={<ProjectSettingsPage />} />
        </Routes>
      </MemoryRouter>,
    )

    fireEvent.click(await screen.findByRole('radio', { name: /Instance segmentation/ }))
    fireEvent.change(screen.getByLabelText('Epochs'), { target: { value: '25' } })
    fireEvent.click(screen.getByRole('button', { name: '+ Add field' }))
    fireEvent.change(screen.getByPlaceholderText('result'), { target: { value: 'result' } })
    fireEvent.change(screen.getByPlaceholderText('positive, negative'), {
      target: { value: 'positive, negative, ' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Save settings' }))

    await waitFor(() => expect(mocks.api.updateProject).toHaveBeenCalledTimes(1))
    const body = mocks.api.updateProject.mock.calls[0][1]
    expect(body.task).toBe('segment')
    expect(body.settings.epochs).toBe(25)
    expect(body.attribute_schema).toEqual([
      { key: 'result', label: '', type: 'select', options: ['positive', 'negative'], required: false },
    ])
    expect(await screen.findByText('Settings saved.')).toBeInTheDocument()
  })

  it('refuses to save splits that do not add up', async () => {
    Object.assign(mocks.api, {
      exportPackageUrl: vi.fn(() => '/package'),
      exportCocoUrl: vi.fn(() => '/coco'),
      updateProject: vi.fn(),
    })
    render(
      <MemoryRouter initialEntries={['/projects/1/settings']}>
        <Routes>
          <Route path="/projects/:projectId/settings" element={<ProjectSettingsPage />} />
        </Routes>
      </MemoryRouter>,
    )
    fireEvent.change(await screen.findByLabelText('train split'), { target: { value: '0.9' } })
    expect(screen.getByText(/must add up to 1.0/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save settings' })).toBeDisabled()
  })
})
