import { useEffect, useState } from 'react'
import InvestigationWorkspace from './InvestigationWorkspace'
import type { WorkspaceSection } from './InvestigationWorkspace'

function ModuleHeading({ eyebrow, title, text }: { eyebrow: string; title: string; text: string }) {
  return <div className="page-heading module-page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{text}</p></div></div>
}

function WorkspaceModule({ sections, eyebrow, title, text }: { sections: WorkspaceSection[]; eyebrow: string; title: string; text: string }) {
  const [accessRevision, setAccessRevision] = useState(0)
  useEffect(() => {
    const handler = () => setAccessRevision(value => value + 1)
    window.addEventListener('fraudshift:session-changed', handler)
    return () => window.removeEventListener('fraudshift:session-changed', handler)
  }, [])
  return <><ModuleHeading eyebrow={eyebrow} title={title} text={text}/><InvestigationWorkspace accessRevision={accessRevision} sections={sections}/></>
}

const investigationTabs: Array<{ id: WorkspaceSection; label: string; icon: string; description: string }> = [
  { id: 'data', label: 'Data integration', icon: 'upload', description: 'Upload, map and validate source data.' },
  { id: 'transaction', label: 'Transaction investigation', icon: 'scan', description: 'Inspect risk, entities and related activity.' },
  { id: 'emerging', label: 'Emerging fraud intelligence', icon: 'pulse', description: 'Compare drift, novelty and anomaly signals.' },
  { id: 'cases', label: 'Case management', icon: 'briefcase', description: 'Open, assign and remove case evidence.' },
]

export function InvestigationWorkspacePage() {
  const [tab, setTab] = useState<WorkspaceSection>('data')
  const [accessRevision, setAccessRevision] = useState(0)
  useEffect(() => {
    const handler = () => setAccessRevision(value => value + 1)
    window.addEventListener('fraudshift:session-changed', handler)
    return () => window.removeEventListener('fraudshift:session-changed', handler)
  }, [])
  return <>
    <div className="investigation-hero panel">
      <div className="investigation-hero-copy"><div className="eyebrow">INVESTIGATION COMMAND CENTRE</div><h1>Investigation Workspace</h1><p>A unified environment to investigate suspicious transactions, analyse fraud signals and preserve evidence.</p></div>
      <div className="investigation-hero-art" aria-hidden="true"><span className="hero-shield">⌁</span><span className="hero-ring ring-one"/><span className="hero-ring ring-two"/><i className="hero-node node-one"/><i className="hero-node node-two"/><i className="hero-node node-three"/></div>
    </div>
    <div className="workspace-tabs" role="tablist" aria-label="Investigation workspace modules">
      {investigationTabs.map(item => <button key={item.id} role="tab" aria-selected={tab === item.id} className={tab === item.id ? 'workspace-tab active' : 'workspace-tab'} onClick={() => setTab(item.id)}><span className="workspace-tab-icon">{item.icon === 'upload' ? '⇧' : item.icon === 'pulse' ? '⌁' : item.icon === 'scan' ? '⌕' : '▤'}</span><span><strong>{item.label}</strong><small>{item.description}</small></span></button>)}
    </div>
    <InvestigationWorkspace accessRevision={accessRevision} sections={[tab]} />
  </>
}

export function DataIntegrationPage() {
  return <WorkspaceModule sections={['data']} eyebrow="DATA INTEGRATION" title="Prepare data with provenance." text="Inspect incoming transaction files, map only source-provided fields, validate quality and preserve the source timestamp semantics before investigation."/>
}

export function EmergingIntelligencePage() {
  return <WorkspaceModule sections={['emerging']} eyebrow="EMERGING FRAUD INTELLIGENCE" title="Separate the signals." text="Compare a historical reference window with a later dataset using the backend's drift, novelty and independent anomaly diagnostics. These signals are not confirmed fraud."/>
}

export function InvestigationPage() {
  return <WorkspaceModule sections={['transaction', 'cases']} eyebrow="INVESTIGATION WORKSPACE" title="Investigate one transaction at a time." text="Search scored or unscored transactions, inspect risk explanations and entity context, then associate evidence with an auditable analyst case."/>
}
