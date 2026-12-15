/** Application shell: routing and the top navigation bar. */

import { NavLink, Navigate, Route, Routes, useParams } from 'react-router-dom'

import { AnnotationPage } from './pages/Annotation'
import { DatasetPage } from './pages/Dataset'
import { InferencePage } from './pages/Inference'
import { ProjectSettingsPage } from './pages/ProjectSettings'
import { ProjectsPage } from './pages/Projects'
import { TrainingPage } from './pages/Training'

function ProjectNav() {
  const { projectId } = useParams<{ projectId: string }>()
  if (!projectId) return null

  const tabs = [
    { to: `/projects/${projectId}/annotate`, label: 'Annotate' },
    { to: `/projects/${projectId}/dataset`, label: 'Dataset' },
    { to: `/projects/${projectId}/train`, label: 'Train' },
    { to: `/projects/${projectId}/inference`, label: 'Inference' },
    { to: `/projects/${projectId}/settings`, label: 'Settings' },
  ]
  return (
    <nav className="tabs">
      {tabs.map((tab) => (
        <NavLink
          key={tab.to}
          to={tab.to}
          className={({ isActive }) => (isActive ? 'tab active' : 'tab')}
        >
          {tab.label}
        </NavLink>
      ))}
    </nav>
  )
}

function Layout({ children }: { children: React.ReactNode }) {
  return (
    <div className="app">
      <header className="app-header">
        <NavLink to="/" className="brand">
          <span className="brand-mark" aria-hidden="true" />
          Local Annotation Tool
        </NavLink>
        <Routes>
          <Route path="/projects/:projectId/*" element={<ProjectNav />} />
          <Route path="*" element={null} />
        </Routes>
        <span className="offline-badge" title="This application makes no external network calls">
          Offline · local only
        </span>
      </header>
      <div className="app-body">{children}</div>
    </div>
  )
}

export default function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<ProjectsPage />} />
        <Route path="/projects/:projectId/annotate" element={<AnnotationPage />} />
        <Route path="/projects/:projectId/dataset" element={<DatasetPage />} />
        <Route path="/projects/:projectId/train" element={<TrainingPage />} />
        <Route path="/projects/:projectId/inference" element={<InferencePage />} />
        <Route path="/projects/:projectId/settings" element={<ProjectSettingsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  )
}
