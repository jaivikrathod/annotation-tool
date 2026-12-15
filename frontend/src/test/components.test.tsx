/** Component tests: class selection and the selected-box panel. */

import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { ClassSelector } from '../components/ClassSelector'
import { ValidationSummary } from '../components/Common'
import type { ClassLabel, EditableBox } from '../types'

const classes: ClassLabel[] = [
  { id: 1, project_id: 1, name: 'pregnancy_test_kit', class_index: 0, color: '#ff3b30' },
  { id: 2, project_id: 1, name: 'test_strip', class_index: 1, color: '#0a84ff' },
]

const box: EditableBox = {
  id: 10, key: 'k1', classLabelId: 1, x1: 120, y1: 250, x2: 450, y2: 520,
}

function renderSelector(overrides: Partial<Parameters<typeof ClassSelector>[0]> = {}) {
  const props = {
    classes,
    activeClassId: 1,
    selectedBox: null as EditableBox | null,
    imageWidth: 1000,
    imageHeight: 1000,
    onActivate: vi.fn(),
    onAddClass: vi.fn().mockResolvedValue(undefined),
    onChangeBoxClass: vi.fn(),
    onDeleteBox: vi.fn(),
    ...overrides,
  }
  render(<ClassSelector {...props} />)
  return props
}

describe('class selection', () => {
  it('lists every project class', () => {
    renderSelector()
    expect(screen.getByText('pregnancy_test_kit')).toBeInTheDocument()
    expect(screen.getByText('test_strip')).toBeInTheDocument()
  })

  it('activates a class when clicked', async () => {
    const user = userEvent.setup()
    const props = renderSelector()

    await user.click(screen.getByText('test_strip'))
    expect(props.onActivate).toHaveBeenCalledWith(2)
  })

  it('marks the active class', () => {
    renderSelector({ activeClassId: 2 })
    expect(screen.getByText('test_strip').closest('button')).toHaveClass('active')
    expect(screen.getByText('pregnancy_test_kit').closest('button')).not.toHaveClass('active')
  })

  it('adds a new class', async () => {
    const user = userEvent.setup()
    const props = renderSelector()

    await user.type(screen.getByPlaceholderText('New class name…'), 'control_line')
    await user.click(screen.getByRole('button', { name: 'Add' }))

    expect(props.onAddClass).toHaveBeenCalledWith('control_line')
  })

  it('will not add an empty class name', async () => {
    renderSelector()
    expect(screen.getByRole('button', { name: 'Add' })).toBeDisabled()
  })

  it('prompts for a class when the project has none', () => {
    renderSelector({ classes: [] })
    expect(screen.getByText(/Add a class before drawing/)).toBeInTheDocument()
  })
})

describe('selected box panel', () => {
  it('invites the user to select something when nothing is selected', () => {
    renderSelector()
    expect(screen.getByText(/Select a box to see its coordinates/)).toBeInTheDocument()
  })

  it('shows the box coordinates in image pixels', () => {
    renderSelector({ selectedBox: box })
    expect(screen.getByText('120.0')).toBeInTheDocument()
    expect(screen.getByText('250.0')).toBeInTheDocument()
    expect(screen.getByText('450.0')).toBeInTheDocument()
    expect(screen.getByText('520.0')).toBeInTheDocument()
    // Width and height, derived.
    expect(screen.getByText('330.0')).toBeInTheDocument()
    expect(screen.getByText('270.0')).toBeInTheDocument()
  })

  it('shows the equivalent normalised YOLO values', () => {
    renderSelector({ selectedBox: box })
    // centre (285, 385) and size (330, 270) over a 1000x1000 image
    expect(screen.getByText(/0\.2850 0\.3850 0\.3300 0\.2700/)).toBeInTheDocument()
  })

  it('changes the class of the selected box', async () => {
    const user = userEvent.setup()
    const props = renderSelector({ selectedBox: box })

    await user.selectOptions(screen.getByRole('combobox'), '2')
    expect(props.onChangeBoxClass).toHaveBeenCalledWith(2)
  })

  it('deletes the selected box', async () => {
    const user = userEvent.setup()
    const props = renderSelector({ selectedBox: box })

    await user.click(screen.getByRole('button', { name: /Delete box/ }))
    expect(props.onDeleteBox).toHaveBeenCalled()
  })
})

describe('validation summary', () => {
  it('renders nothing without a report', () => {
    const { container } = render(<ValidationSummary report={null} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('shows a passing report', () => {
    render(
      <ValidationSummary
        report={{
          ok: true,
          summary: ['✓ 850 images', '✓ 1,240 annotations'],
          issues: [],
          error_count: 0,
          warning_count: 0,
        }}
      />,
    )
    expect(screen.getByText('✓ 850 images')).toBeInTheDocument()
    expect(screen.queryByText(/issue/)).not.toBeInTheDocument()
  })

  it('surfaces issues on a failing report', () => {
    render(
      <ValidationSummary
        report={{
          ok: false,
          summary: ['✗ 2 errors must be fixed'],
          issues: [
            { level: 'error', message: 'bad.jpg: a bounding box has zero width' },
            { level: 'warning', message: 'other.jpg has not been annotated yet' },
          ],
          error_count: 1,
          warning_count: 1,
        }}
      />,
    )
    expect(screen.getByText(/2 issues/)).toBeInTheDocument()
    expect(screen.getByText(/zero width/)).toBeInTheDocument()
  })
})
