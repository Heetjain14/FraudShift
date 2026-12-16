import { useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import {
  Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api, ApiError, clearSessionToken, getSessionToken, request, setSessionToken } from './lib/api'
import { InvestigationWorkspacePage } from './ModulePages'
import { InvestigationProvider } from './InvestigationContext'
import type { CommonReport, ModelMetadata, ModelStatus, Reports, ScoringResult } from './lib/types'

type Page = 'overview' | 'scoring' | 'graph' | 'investigation' | 'model' | 'reports' | 'methodology'

const navigation: Array<{ id: Page; label: string; icon: string }> = [
  { id: 'overview', label: 'Overview', icon: 'grid' },
  { id: 'scoring', label: 'Transaction monitoring', icon: 'scan' },
  { id: 'investigation', label: 'Investigation workspace', icon: 'book' },
  { id: 'graph', label: 'Graph intelligence', icon: 'nodes' },
  { id: 'model', label: 'Model centre', icon: 'chart' },
  { id: 'reports', label: 'Reports & audit', icon: 'lock' },
  { id: 'methodology', label: 'Research protocol', icon: 'book' },
]

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const }
  const paths: Record<string, React.ReactNode> = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></>,
    scan: <><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M7 12h10M12 7v10"/></>,
    nodes: <><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="7" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="m8.2 7 7.3-.1M7.4 8l3.3 7.7m5.9-6.5-3.3 6.5"/></>,
    chart: <><path d="M4 19V5M4 19h17"/><path d="m7 15 4-4 3 2 6-7"/><path d="M17 6h3v3"/></>,
    book: <><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21z"/><path d="M4 5.5v13A2.5 2.5 0 0 1 6.5 16H20M8 7h8M8 10h7"/></>,
    shield: <><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z"/><path d="m9 12 2 2 4-4"/></>,
    arrow: <><path d="M7 17 17 7M7 7h10v10"/></>,
    upload: <><path d="M12 16V4m0 0L7 9m5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></>,
    download: <><path d="M12 4v12m0 0 5-5m-5 5-5-5"/><path d="M4 17v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></>,
    check: <path d="m5 12 4 4L19 6"/>,
    alert: <><path d="M10.3 3.9 2.5 17.4A1.8 1.8 0 0 0 4 20h16a1.8 1.8 0 0 0 1.5-2.6L13.7 3.9a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4m0 3h.01"/></>,
    pulse: <><path d="M3 12h4l3-8 4 16 3-8h4"/></>,
    lock: <><rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/></>,
    close: <><path d="m18 6-12 12M6 6l12 12"/></>,
  }
  return <svg {...common} aria-hidden="true">{paths[name] || paths.grid}</svg>
}

const modelNames: Record<string, string> = { sgd: 'SGD logistic', mlp: 'PyTorch MLP', graphsage: 'GraphSAGE' }
const modelAccent: Record<string, string> = { sgd: '#91a5bd', mlp: '#5b9dff', graphsage: '#31d6c0' }

function fmt(value?: number, digits = 3) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}
function number(value?: number) { return typeof value === 'number' ? new Intl.NumberFormat('en-US').format(value) : '—' }
function saveCsv(result: ScoringResult) {
  const rows = result.rows
  if (!rows.length) return
  const columns = [...new Set(rows.flatMap((row) => Object.keys(row)))]
  const quote = (value: unknown) => `"${String(value ?? '').replaceAll('"', '""')}"`
  const csv = [columns.map(quote).join(','), ...rows.map((row) => columns.map((column) => quote(row[column])).join(','))].join('\r\n')
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
  link.download = 'fraudshift_scored_transactions.csv'
  link.click()
  URL.revokeObjectURL(link.href)
}

function App() {
  const [page, setPage] = useState<Page>('overview')
  const [health, setHealth] = useState<ModelStatus | null>(null)
  const [models, setModels] = useState<Record<string, ModelMetadata>>({})
  const [reports, setReports] = useState<Reports | null>(null)
  const [booting, setBooting] = useState(true)
  const [apiError, setApiError] = useState('')
  const [mobileNav, setMobileNav] = useState(false)
  const [accessRevision, setAccessRevision] = useState(0)
  const [sessionInput, setSessionInput] = useState(() => getSessionToken())
  const [authState, setAuthState] = useState<'disconnected' | 'connecting' | 'connected' | 'invalid'>(
    () => getSessionToken() ? 'connecting' : 'disconnected',
  )

  useEffect(() => {
    let active = true
    setBooting(true)
    Promise.all([api.health(), api.models(), api.reports()])
      .then(([status, modelResponse, reportResponse]) => {
        if (!active) return
        setHealth(status); setModels(modelResponse.models); setReports(reportResponse); setApiError('')
        if (getSessionToken()) setAuthState('connected')
      })
      .catch((error: Error) => {
        if (!active) return
        setApiError(error.message)
        setAuthState(error instanceof ApiError && error.status === 401 ? 'invalid' : getSessionToken() ? 'invalid' : 'disconnected')
      })
      .finally(() => { if (active) setBooting(false) })
    return () => { active = false }
  }, [accessRevision])

  function connect() {
    const candidate = sessionInput.trim()
    if (!candidate) { setAuthState('invalid'); setApiError('Enter a bearer token to connect.'); return }
    setSessionToken(candidate)
    window.dispatchEvent(new Event('fraudshift:session-changed'))
    setAuthState('connecting')
    setApiError('')
    setAccessRevision((value) => value + 1)
  }

  function disconnect() {
    clearSessionToken()
    window.dispatchEvent(new Event('fraudshift:session-changed'))
    setSessionInput('')
    setAuthState('disconnected')
    setHealth(null); setModels({}); setReports(null); setApiError('')
  }

  const common = reports?.common_holdout ?? null
  const title = navigation.find((item) => item.id === page)?.label ?? 'Overview'

  return (
    <InvestigationProvider><div className="min-h-screen bg-ink text-slate-100">
      <div className="ambient ambient-one" /><div className="ambient ambient-two" />
      <div className="app-shell">
        <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
          <div className="brand-lockup">
            <div className="brand-mark"><Icon name="shield" size={21} /></div>
            <div><div className="brand-name">fraud<span>shift</span></div><div className="brand-caption">RISK INTELLIGENCE</div></div>
            <button className="mobile-close" onClick={() => setMobileNav(false)} aria-label="Close menu"><Icon name="close" /></button>
          </div>
          <div className="sidebar-label">INTELLIGENCE WORKSPACES</div>
          <nav className="nav-list" aria-label="Main navigation">
            {navigation.map((item) => (
              <button key={item.id} className={`nav-item ${page === item.id ? 'nav-active' : ''}`} onClick={() => { setPage(item.id); setMobileNav(false) }}>
                <Icon name={item.icon} /><span>{item.label}</span>{page === item.id && <span className="nav-indicator" />}
              </button>
            ))}
          </nav>
          <div className="sidebar-spacer" />
          <div className="environment-card">
            <div className="environment-heading"><span className={`status-dot ${health?.status === 'ok' ? 'dot-live' : ''}`} />Local environment</div>
            <p>{booting ? 'Connecting to local API…' : health?.status === 'ok' ? 'Inference API connected' : 'API unavailable'}</p>
            <div className="environment-foot"><span>OFFLINE RESEARCH</span><span className="mono">v0.1</span></div>
          </div>
          <div className="sidebar-footer">FraudShift · Research prototype<br />No live payment stream connected</div>
        </aside>

        {mobileNav && <button className="mobile-scrim" onClick={() => setMobileNav(false)} aria-label="Close navigation" />}
        <main className="main-column">
          <header className="topbar">
            <div className="topbar-left">
              <button className="menu-toggle" onClick={() => setMobileNav(true)} aria-label="Open menu"><span /><span /><span /></button>
              <div className="breadcrumb"><span>FraudShift</span><span className="crumb-slash">/</span><strong>{title}</strong></div>
            </div>
            <div className="topbar-status"><span className={`status-dot ${health?.status === 'ok' ? 'dot-live' : ''}`} />{health?.status === 'ok' ? 'API connected' : 'Local only'}<span className={`session-chip session-${authState}`}><i />{authState === 'connected' ? 'Session connected' : authState === 'connecting' ? 'Connecting' : authState === 'invalid' ? 'Session expired' : 'Session required'}</span></div>
          </header>

          <div className="page-content">
            <SessionAccess token={sessionInput} status={authState} error={apiError} onTokenChange={setSessionInput} onConnect={connect} onDisconnect={disconnect} />
            {apiError && <div className="notice notice-error"><Icon name="alert" /><div><strong>{authState === 'invalid' ? 'Authentication failed' : 'Backend connection unavailable'}</strong><p>{apiError}{authState === 'invalid' ? ' Check the bearer token and connect again.' : '. Start the FastAPI service to load reports and score transactions.'}</p></div></div>}
            {booting ? <LoadingState /> : (
              <>
                {page === 'overview' && <Overview report={common} models={models} status={health} onNavigate={setPage} />}
                {page === 'scoring' && <ScoringPage models={models} />}
                {page === 'investigation' && <InvestigationWorkspacePage />}
                {page === 'graph' && <GraphPage metadata={models.graphsage} />}
                {page === 'model' && <ModelLab reports={reports} models={models} />}
                {page === 'reports' && <ReportsAuditPage reports={reports} />}
                {page === 'methodology' && <Methodology report={common} />}
              </>
            )}
          </div>
          <footer className="page-footer"><span>FRAUDSHIFT · TEMPORAL GRAPH LEARNING RESEARCH</span><span>Offline evaluation only · Investigator review required</span></footer>
        </main>
      </div>
    </div></InvestigationProvider>
  )
}

function SessionAccess({ token, status, error, onTokenChange, onConnect, onDisconnect }: {
  token: string
  status: 'disconnected' | 'connecting' | 'connected' | 'invalid'
  error: string
  onTokenChange: (value: string) => void
  onConnect: () => void
  onDisconnect: () => void
}) {
  const label = status === 'connected' ? 'Connected' : status === 'connecting' ? 'Connecting…' : status === 'invalid' ? 'Authentication failed' : 'Disconnected'
  return <section className="session-access panel" aria-label="Session access">
    <div className="session-access-copy"><div className="eyebrow">SESSION ACCESS</div><strong>{label}</strong><p>{status === 'connected' ? 'Bearer token is stored for this browser session.' : 'Connect with a local bearer token to access protected dashboard and investigation APIs.'}</p>{error && status === 'invalid' && <span className="session-access-error">{error}</span>}</div>
    <div className="session-access-controls"><label htmlFor="session-token">Bearer token</label><input id="session-token" type="password" autoComplete="off" value={token} onChange={(event) => onTokenChange(event.target.value)} placeholder="Paste local bearer token"/><button className="button-primary" disabled={status === 'connecting' || !token.trim()} onClick={onConnect}>Connect</button><button className="button-secondary" disabled={status === 'disconnected'} onClick={onDisconnect}>Disconnect</button></div>
  </section>
}

function LoadingState() {
  return <div className="loading-state"><div className="spinner" /><p>Loading saved models and evaluation reports</p><span>Reading local artifacts · no training is performed</span></div>
}

function PageHeading({ eyebrow, title, text, action }: { eyebrow: string; title: string; text: string; action?: ReactNode }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{text}</p></div>{action}</div>
}

function Panel({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <section className={`panel ${className}`}>{children}</section>
}

function SectionTitle({ label, aside }: { label: string; aside?: string }) {
  return <div className="section-title"><h2>{label}</h2>{aside && <span>{aside}</span>}</div>
}

function Overview({ report, models, status, onNavigate }: { report: CommonReport | null; models: Record<string, ModelMetadata>; status: ModelStatus | null; onNavigate: (page: Page) => void }) {
  const chartRows = useMemo(() => Object.entries(report?.metrics ?? {}).map(([key, value]) => ({
    model: key === 'GraphSAGE' ? 'GraphSAGE' : key,
    AP: value.average_precision,
    'ROC-AUC': value.roc_auc,
  })), [report])
  const readyCount = Object.values(status?.models ?? {}).filter((item) => item.runtime_state === 'loaded').length
  return <>
    <PageHeading eyebrow="PAYMENT RISK · RESEARCH WORKSPACE" title="Behavior-aware risk, in context." text="Explore temporal model evaluations and score transaction files against saved FraudShift checkpoints." action={<span className="offline-pill"><span className="status-dot dot-live" />OFFLINE EVALUATION</span>} />
    <div className="signal-band" aria-label="Research environment signals">
      <div className="signal-lead"><span className="signal-pulse" /><div><span className="signal-kicker">COMMAND CENTER</span><strong>Local intelligence surface</strong></div></div>
      <div className="signal-cell"><span>HOLDOUT WINDOW</span><strong>{report ? `${number(report.holdout.time_min)} — ${number(report.holdout.time_max)}` : 'Unavailable'}</strong></div>
      <div className="signal-cell"><span>LABELLED EVENTS</span><strong>{report ? number(report.holdout.rows) : 'Unavailable'}</strong></div>
      <div className="signal-cell"><span>RUNTIME POSTURE</span><strong>{status?.status === 'ok' ? 'Operational' : 'Check API'}</strong></div>
      <div className="signal-cell signal-note"><span>DATA MODE</span><strong>Research only</strong></div>
    </div>
    <div className="hero-banner">
      <div className="hero-grid" />
      <div className="hero-content"><div className="hero-kicker"><span className="tiny-orb" /> TEMPORAL GRAPH LEARNING</div><h2>See the signal.<br /><span>Understand the shift.</span></h2><p>A research environment for payment-fraud scoring under time change and unfamiliar entity values. Every score comes from a saved model and is designed for analyst review.</p><div className="hero-actions"><button className="button-primary" onClick={() => onNavigate('scoring')}>Score transactions <Icon name="arrow" size={16} /></button><button className="button-quiet" onClick={() => onNavigate('methodology')}>Explore methodology</button></div></div>
      <div className="hero-orbit orbit-a"/><div className="hero-orbit orbit-b"/><div className="hero-center"><Icon name="pulse" size={28}/><span>TIME<br/>AWARE</span></div>
      <div className="hero-footnote"><span>MODEL OUTPUTS</span><span>≠</span><span>LIVE TRANSACTION ACTIVITY</span></div>
    </div>

    {report ? <div className="stat-grid">
      <StatCard label="Final holdout" value={number(report.holdout.rows)} detail="Labelled training rows" icon="grid" color="blue" />
      <StatCard label="Fraud examples" value={number(report.holdout.fraud_rows)} detail="In shared chronological holdout" icon="alert" color="rose" />
      <StatCard label="Transaction time" value={`${number(report.holdout.time_min)}–${number(report.holdout.time_max)}`} detail="TransactionDT evaluation window" icon="pulse" color="teal" compact />
      <StatCard label="Saved models loaded" value={`${readyCount} / 3`} detail="Loaded in local Python process" icon="shield" color="violet" />
    </div> : <div className="notice notice-warn"><Icon name="alert"/><span>Common-holdout report is unavailable. No evaluation metrics are being substituted.</span></div>}

    <div className="content-grid overview-grid">
      <Panel className="chart-panel"><div className="panel-top"><SectionTitle label="Shared holdout · model comparison" aside="SAVED CHECKPOINTS"/><span className="chart-legend"><i className="legend-teal"/> Average precision <i className="legend-blue"/> ROC-AUC</span></div>
        {chartRows.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartRows} barGap={6} margin={{ top: 18, right: 12, bottom: 0, left: -20 }}>
          <CartesianGrid stroke="#1b2d41" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="model" stroke="#667b92" axisLine={false} tickLine={false} tick={{ fill: '#9aacc0', fontSize: 12 }}/><YAxis domain={[0, 1]} stroke="#667b92" axisLine={false} tickLine={false} tick={{ fill: '#71859a', fontSize: 11 }} tickFormatter={(v) => Number(v).toFixed(1)}/><Tooltip cursor={{ fill: 'rgba(255,255,255,.03)' }} contentStyle={{ background: '#0d1c2d', border: '1px solid #20364d', borderRadius: 12, color: '#e9f1fa' }} formatter={(value) => [Number(value).toFixed(4), '']}/><Bar dataKey="AP" fill="#31d6c0" radius={[5, 5, 0, 0]} maxBarSize={30}/><Bar dataKey="ROC-AUC" fill="#5b9dff" radius={[5, 5, 0, 0]} maxBarSize={30}/>
        </BarChart></ResponsiveContainer></div> : <EmptyState title="No comparison report" detail="The shared-holdout report has not been found among local artifacts."/>}
        <div className="chart-foot"><span><Icon name="lock" size={14}/> Offline labelled-training evaluation</span><span>Not production monitoring</span></div>
      </Panel>
      <Panel className="model-status-panel"><SectionTitle label="Model availability" aside="LOCAL ARTIFACTS"/><div className="model-status-list">
        {Object.entries(modelNames).map(([key, name]) => <div className="model-status-row" key={key}><div className={`model-mini-icon model-${key}`}><Icon name={key === 'graphsage' ? 'nodes' : key === 'mlp' ? 'pulse' : 'chart'} size={16}/></div><div className="model-status-copy"><strong>{name}</strong><span>{models[key]?.available ? `${number(models[key].feature_count)} input features` : models[key]?.message ?? 'Artifact unavailable'}</span></div><span className={`availability ${models[key]?.available ? 'available' : 'unavailable'}`}><i/>{models[key]?.runtime_state === 'loaded' ? 'Loaded' : models[key]?.available ? 'Runtime unverified' : 'Unavailable'}</span></div>)}
      </div><div className="panel-callout"><Icon name="shield" size={16}/><p>Checkpoint metadata does not verify model execution. Loaded models and unverified neural runtimes are distinguished above.</p></div></Panel>
    </div>
    {report && <div className="note-strip"><Icon name="alert" size={17}/><p><strong>Interpret results with care.</strong> SGD and MLP were trained on a deterministic sample; GraphSAGE used all eligible labelled training rows. This comparison does not establish GNN superiority.</p><button onClick={() => onNavigate('model')}>View evaluation limits <Icon name="arrow" size={14}/></button></div>}
  </>
}

function StatCard({ label, value, detail, icon, color, compact = false }: { label: string; value: string; detail: string; icon: string; color: string; compact?: boolean }) {
  return <div className="stat-card"><div className={`stat-icon stat-${color}`}><Icon name={icon} size={17}/></div><div className="stat-label">{label}</div><div className={`stat-value ${compact ? 'stat-compact' : ''}`}>{value}</div><div className="stat-detail">{detail}</div></div>
}

function ScoringPage({ models }: { models: Record<string, ModelMetadata> }) {
  const [selected, setSelected] = useState('sgd')
  const [file, setFile] = useState<File | null>(null)
  const [result, setResult] = useState<ScoringResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const available = Object.keys(modelNames).filter((name) => models[name]?.available)
  const metadata = models[selected]
  function selectFile(candidate: File | undefined) {
    setResult(null)
    if (!candidate) {
      setFile(null)
      setError('')
      return
    }
    if (!candidate.name.toLowerCase().endsWith('.csv')) {
      setFile(null)
      setError('Choose a CSV file to continue.')
      return
    }
    if (candidate.size > 10 * 1024 * 1024) {
      setFile(null)
      setError('CSV exceeds the 10 MiB upload limit.')
      return
    }
    if (candidate.size === 0) {
      setFile(null)
      setError('The selected CSV file is empty.')
      return
    }
    setFile(candidate)
    setError('')
  }
  async function submit() {
    if (!file) { setError('Choose a CSV file to continue.'); return }
    setBusy(true); setError(''); setResult(null)
    try { setResult(await api.score(selected, file)) } catch (reason) { setError(reason instanceof Error ? reason.message : 'Scoring failed. Check the file and try again.') }
    finally { setBusy(false) }
  }
  const displayColumns = useMemo(() => {
    const rows = result?.rows ?? []
    const preferred = ['TransactionID', 'TransactionDT', 'TransactionAmt', 'card1', 'fraud_score', 'alert']
    const present = preferred.filter((key) => rows.some((row) => key in row))
    const extra = rows.length ? Object.keys(rows[0]).filter((key) => !present.includes(key) && key !== 'isFraud').slice(0, 3) : []
    return [...present.filter((key) => key !== 'fraud_score' && key !== 'alert'), ...extra, 'fraud_score', 'alert']
  }, [result])

  return <>
    <PageHeading eyebrow="BATCH INVESTIGATION" title="Transaction scoring" text="Send a CSV to the local Python inference service. Model thresholds are loaded from saved artifacts and are never tuned here." action={<span className="offline-pill"><Icon name="lock" size={14}/> LOCAL INFERENCE</span>} />
    <div className="scoring-layout">
      <Panel className="score-form-panel"><div className="form-step"><span>01</span><div><h2>Select a model</h2><p>Saved checkpoints are listed below. Neural runtime remains unverified until a scoring request; it may be blocked by Windows Application Control.</p></div></div>
        <div className="model-picker">{available.map((key) => <button key={key} onClick={() => { setSelected(key); setResult(null); setError('') }} className={`model-choice ${selected === key ? 'choice-selected' : ''}`}><span className={`choice-icon model-${key}`}><Icon name={key === 'graphsage' ? 'nodes' : key === 'mlp' ? 'pulse' : 'chart'} size={16}/></span><span><strong>{modelNames[key]}</strong><small>{models[key]?.feature_count ?? 0} trained inputs</small></span><span className="radio-dot"/></button>)}</div>
        {!available.length && <div className="notice notice-warn"><Icon name="alert"/>No model artifacts are available for scoring.</div>}
        <div className="form-divider"/>
        <div className="form-step"><span>02</span><div><h2>Upload transactions</h2><p>CSV only · up to 10 MiB and 10,000 rows.</p></div></div>
        <label className={`upload-zone ${file ? 'upload-ready' : ''}`} onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); selectFile(event.dataTransfer.files[0]) }}>
          <input type="file" accept=".csv,text/csv" onChange={(event) => selectFile(event.target.files?.[0])}/>
          <div className="upload-icon"><Icon name={file ? 'check' : 'upload'} size={21}/></div>
          {file ? <><strong>{file.name}</strong><span>{(file.size / 1024).toFixed(1)} KB · ready for local scoring</span></> : <><strong>Drop your CSV here or <em>browse files</em></strong><span>Your file stays on this machine and is sent to the local API.</span></>}
        </label>
        {metadata?.required_columns && <details className="required-columns"><summary>Required input columns <span>{metadata.required_columns.length} fields</span></summary><p>All trained input columns must be present. Extra columns are passed through and ignored by the selected model.</p><div className="column-chips">{metadata.required_columns.map((column) => <code key={column}>{column}</code>)}</div></details>}
        {selected === 'graphsage' && <div className="graph-time-note"><Icon name="pulse" size={15}/><span>GraphSAGE only scores rows with <code>TransactionDT</code> strictly later than its saved graph context.</span></div>}
        {error && <div className="notice notice-error"><Icon name="alert"/><span>{error}</span></div>}
        <button className="button-primary score-button" disabled={busy || !file || !available.includes(selected)} onClick={submit}>{busy ? <><span className="button-spinner"/> Scoring with Python…</> : <>Score transactions <Icon name="arrow" size={16}/></>}</button>
        <p className="privacy-note"><Icon name="lock" size={13}/> Model inference runs locally. Do not upload sensitive payment data to an unapproved environment.</p>
      </Panel>
      <div className="score-side"><Panel className="threshold-card"><span className="eyebrow">SAVED OPERATING POINT</span><div className="threshold-number">{typeof metadata?.threshold === 'number' ? fmt(metadata.threshold, 5) : '—'}</div><p>Validation-selected threshold</p><div className="threshold-line"/><div className="threshold-caption"><Icon name="check" size={14}/> unchanged from saved checkpoint</div></Panel><Panel className="review-card"><div className="review-icon"><Icon name="shield" size={18}/></div><h3>Review, don’t decide.</h3><p>Risk scores help prioritize review. They are not fraud determinations and do not replace investigator judgment.</p><div className="review-bottom"><span>RESEARCH OUTPUT</span><span>NOT A DECISION</span></div></Panel><Panel className="local-card"><div><span className="status-dot dot-live"/><strong>Local model service</strong></div><p>Predictions are returned by the Python backend. The browser does not run the model.</p></Panel></div>
    </div>
    {result && <Panel className="results-panel"><div className="results-heading"><div><div className="eyebrow">SCORING COMPLETE</div><h2>Investigation queue</h2><p>{number(result.row_count)} rows scored by {modelNames[result.model]} · alert threshold {fmt(result.threshold, 5)}</p></div><button className="button-secondary" onClick={() => saveCsv(result)}><Icon name="download" size={16}/> Download CSV</button></div><div className="result-summary"><div><span>Rows scored</span><strong>{number(result.row_count)}</strong></div><div><span>Above threshold</span><strong className="text-rose-300">{number(result.alert_count)}</strong></div><div><span>Output source</span><strong>Python inference</strong></div></div><div className="table-wrap"><table><thead><tr>{displayColumns.map((column) => <th key={column}>{column === 'fraud_score' ? 'Risk score' : column === 'alert' ? 'Review alert' : column}</th>)}</tr></thead><tbody>{result.rows.slice(0, 250).map((row, index) => <tr key={index}>{displayColumns.map((column) => <td key={column}>{column === 'fraud_score' ? <span className="score-cell">{fmt(Number(row[column]), 4)}</span> : column === 'alert' ? <span className={`alert-badge ${row[column] ? 'alert-high' : 'alert-clear'}`}>{row[column] ? 'Review' : 'Below threshold'}</span> : String(row[column] ?? '—')}</td>)}</tr>)}</tbody></table></div>{result.row_count > 250 && <p className="table-note">Showing the top 250 rows; download contains all {number(result.row_count)} scored transactions.</p>}<p className="result-disclaimer">{result.note}</p></Panel>}
  </>
}

function GraphPage({ metadata }: { metadata?: ModelMetadata }) {
  const graph = metadata?.graph
  return <>
    <PageHeading eyebrow="TEMPORAL RELATIONSHIPS" title="Graph intelligence" text="A compact temporal GraphSAGE model aggregates signals from prior transactions connected by a candidate card field." action={<span className="offline-pill"><Icon name="nodes" size={14}/> SAVED GRAPH CONTEXT</span>} />
    {!metadata?.available && <div className="notice notice-warn"><Icon name="alert"/>GraphSAGE artifact or graph context is not available. Stats are not estimated.</div>}
    <div className="graph-hero panel"><div className="graph-copy"><div className="eyebrow">TWO-LAYER MEAN AGGREGATION</div><h2>Transactions are nodes.<br/><span>History is context.</span></h2><p>Each node combines its own numeric transaction features with a mean summary of selected historical neighbors. The model uses two GraphSAGE message-passing layers.</p><div className="graph-pill-row"><span><i className="tiny-dot teal-dot"/>Strictly earlier edges</span><span><i className="tiny-dot blue-dot"/>No labels in graph</span><span><i className="tiny-dot violet-dot"/>Bounded neighbor history</span></div></div><GraphIllustration/></div>
    <div className="stat-grid graph-stats"><StatCard label="Graph nodes" value={number(graph?.node_count)} detail="Transaction events represented" icon="nodes" color="teal"/><StatCard label="Directed edges" value={number(graph?.edge_count)} detail="Causal historical links" icon="arrow" color="blue"/><StatCard label="Neighbors per node" value={number(graph?.max_incoming_neighbors)} detail="Maximum prior connections" icon="grid" color="violet"/><StatCard label="Relationship key" value="card1" detail="Unverified entity proxy" icon="lock" color="amber" compact/></div>
    <div className="content-grid graph-detail-grid"><Panel><SectionTitle label="How a message is formed" aside="MODEL FLOW"/><div className="flow-list"><FlowStep index="01" title="Node features" text="Numeric transaction fields are imputed and standardized with statistics fit on the chronological training period."/><FlowStep index="02" title="Historical neighbors" text="Exact non-missing card1 matches can link a transaction to up to eight earlier events. Equal timestamps do not connect."/><FlowStep index="03" title="Mean aggregation" text="Each of two layers combines the current representation with a mean over sampled prior-neighbor representations."/><FlowStep index="04" title="Risk score" text="A sigmoid output is compared with the saved validation-selected threshold to produce a review flag."/></div></Panel><Panel><SectionTitle label="Relationship safeguards" aside="GRAPH AUDIT"/><div className="safeguard-list"><Safeguard ok title="Temporal direction" text={graph?.edge_direction ?? 'Strictly earlier transactions point to later nodes.'}/><Safeguard ok title="Same-time links" text={graph?.same_timestamp_edges === false ? 'Excluded; tied events are scored without linking to each other.' : 'Status unavailable'}/><Safeguard ok title="Labels" text={graph?.labels_in_graph === false ? 'Fraud labels are not included in node features or graph edges.' : 'Status unavailable'}/><Safeguard warning title="Entity meaning" text="card1 is a candidate relationship, not a verified customer, account, or cardholder identity."/></div></Panel></div>
    <div className="notice notice-warn graph-limit"><Icon name="alert"/><p><strong>Interpretation limit:</strong> the graph encodes repeated field values, not confirmed real-world relationships. Shared card1 values can join unrelated entities; graph connectivity is not evidence of collusion.</p></div>
  </>
}

function GraphIllustration() {
  const nodes = [{ x: 8, y: 65, t: 'past' }, { x: 31, y: 30, t: 'past' }, { x: 34, y: 77, t: 'past' }, { x: 59, y: 43, t: 'past' }, { x: 76, y: 66, t: 'focus' }, { x: 91, y: 25, t: 'future' }]
  const lines = [[0, 3], [1, 3], [2, 3], [3, 4], [1, 4], [4, 5]]
  const [selected, setSelected] = useState(4)
  return <div className="graph-illustration"><div className="graph-canvas"><span className="graph-axis axis-past">EARLIER TIME</span><span className="graph-axis axis-future">LATER</span><svg viewBox="0 0 100 100" preserveAspectRatio="none">{lines.map(([a,b], index) => { const x1=nodes[a].x, y1=nodes[a].y, x2=nodes[b].x, y2=nodes[b].y; return <line key={index} x1={`${x1}%`} y1={`${y1}%`} x2={`${x2}%`} y2={`${y2}%`} className={b === selected || a === selected ? 'edge-active' : 'edge-muted'} /> })}</svg>{nodes.map((node,index)=><button type="button" aria-label={`Conceptual graph node ${index + 1}`} onClick={() => setSelected(index)} key={index} className={`graph-node node-${node.t} ${selected === index ? 'node-selected' : ''}`} style={{left:`${node.x}%`,top:`${node.y}%`}}>{node.t==='focus'?'T':index+1}</button>)}<div className="graph-time-label"><i/> causal message flow</div></div><p className="muted-copy">Conceptual schematic; select a node to focus its candidate path. Not a transaction-level graph display.</p></div>
}

function FlowStep({ index, title, text }: { index: string; title: string; text: string }) { return <div className="flow-step"><span>{index}</span><div><strong>{title}</strong><p>{text}</p></div></div> }
function Safeguard({ ok, warning = false, title, text }: { ok?: boolean; warning?: boolean; title: string; text: string }) { return <div className="safeguard"><span className={warning ? 'safeguard-warning' : ok ? 'safeguard-ok' : ''}><Icon name={warning ? 'alert' : ok ? 'check' : 'lock'} size={14}/></span><div><strong>{title}</strong><p>{text}</p></div></div> }

function ModelLab({ reports, models }: { reports: Reports | null; models: Record<string, ModelMetadata> }) {
  const common = reports?.common_holdout ?? null
  const originals = reports?.original_evaluations ?? {}
  const chartData = Object.entries(common?.metrics ?? {}).map(([name, value]) => ({ name, AP: value.average_precision, 'ROC-AUC': value.roc_auc, F1: value.f1 }))
  return <>
    <PageHeading eyebrow="EVALUATION WORKBENCH" title="Model lab" text="Read saved offline evaluation reports with their split definitions and training regimes in view." action={<span className="offline-pill"><Icon name="lock" size={14}/> NO HOLDOUT TUNING</span>} />
    <Panel className="lab-common"><div className="lab-heading"><div><div className="eyebrow">PRIMARY COMPARISON</div><h2>Common final chronological holdout</h2><p>The same labelled rows and labels were used to score each saved checkpoint.</p></div>{common && <span className="holdout-chip">{number(common.holdout.rows)} ROWS</span>}</div>
      {common ? <><div className="common-meta"><span><Icon name="pulse" size={14}/> TransactionDT {number(common.holdout.time_min)} — {number(common.holdout.time_max)}</span><span><Icon name="alert" size={14}/> {number(common.holdout.fraud_rows)} fraud labels</span><span><Icon name="lock" size={14}/> labelled training data only</span></div><div className="lab-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} margin={{ top: 20, right: 18, bottom: 0, left: -18 }}><CartesianGrid stroke="#1b2d41" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="name" stroke="#72859a" axisLine={false} tickLine={false} tick={{ fill: '#a7b7c8', fontSize: 12 }}/><YAxis domain={[0,1]} stroke="#72859a" axisLine={false} tickLine={false} tick={{ fill: '#75899f', fontSize: 11 }}/><Tooltip contentStyle={{ background:'#0d1c2d',border:'1px solid #20364d',borderRadius:12,color:'#e9f1fa' }} formatter={(value)=>Number(value).toFixed(4)}/><Bar dataKey="AP" fill="#31d6c0" radius={[4,4,0,0]}/><Bar dataKey="ROC-AUC" fill="#5b9dff" radius={[4,4,0,0]}/><Bar dataKey="F1" fill="#a68bfa" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></div><div className="table-wrap"><table><thead><tr><th>Model</th><th>Training regime</th><th>Threshold</th><th>Avg. precision</th><th>ROC-AUC</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{Object.entries(common.metrics).map(([name, metrics])=><tr key={name}><td><span className="model-name-dot" style={{background:modelAccent[name.toLowerCase()]??'#31d6c0'}}/>{name}</td><td className="regime-cell">{common.training_regimes[name]}</td><td className="mono">{fmt(common.thresholds[name]?.value,5)}</td><td>{fmt(metrics.average_precision,4)}</td><td>{fmt(metrics.roc_auc,4)}</td><td>{fmt(metrics.precision,4)}</td><td>{fmt(metrics.recall,4)}</td><td>{fmt(metrics.f1,4)}</td></tr>)}</tbody></table></div><div className="limitations-list">{common.interpretation_limitations.map((note,index)=><div key={index}><Icon name="alert" size={14}/>{note}</div>)}</div></> : <EmptyState title="Common-holdout report unavailable" detail="The frontend does not infer or approximate evaluation metrics."/>}
    </Panel>
    <div className="original-header"><div><div className="eyebrow">HISTORICAL REPORTS</div><h2>Original per-model evaluations</h2></div><span>KEEP SEPARATE FROM COMMON HOLDOUT</span></div>
    <div className="original-grid">{Object.entries(originals).map(([key, original])=>{const split=original.splits?.test??{}; const metrics=original.test_metrics??{}; const regime=original.sample?`Deterministic sample · ${number(original.sample.rows)} rows`:key==='graphsage'?'Full eligible labelled training data':'Original evaluation'; return <Panel key={key} className="original-card"><div className="original-card-top"><span className={`model-mini-icon model-${key}`}><Icon name={key==='graphsage'?'nodes':key==='mlp'?'pulse':'chart'} size={16}/></span><span className="report-tag">ORIGINAL REPORT</span></div><h3>{modelNames[key]??key}</h3><p>{regime}</p><div className="original-range"><strong>{number(split.rows)}</strong><span>holdout rows</span><small>DT {number(split.time_min)}–{number(split.time_max)}</small></div><div className="original-metrics"><span>Average precision <strong>{fmt(metrics.average_precision,4)}</strong></span><span>ROC-AUC <strong>{fmt(metrics.roc_auc,4)}</strong></span><span>F1 <strong>{fmt(metrics.f1,4)}</strong></span></div></Panel>})}</div>
    <div className="notice notice-warn"><Icon name="alert"/><p><strong>Comparison caveat.</strong> SGD and MLP trained on deterministic samples; GraphSAGE trained on all eligible labelled rows. Thresholds came from each model’s saved validation period. This single post-hoc comparison does not establish GNN superiority.</p></div>
    <Panel className="model-availability-lab"><SectionTitle label="Loaded artifacts" aside="CURRENT BACKEND STATUS"/><div className="model-status-list compact-status">{Object.entries(modelNames).map(([key,name])=><div className="model-status-row" key={key}><div className={`model-mini-icon model-${key}`}><Icon name={key==='graphsage'?'nodes':key==='mlp'?'pulse':'chart'} size={16}/></div><div className="model-status-copy"><strong>{name}</strong><span>{models[key]?.available?'Checkpoint loaded for inference':'Artifact unavailable'}</span></div><span className={`availability ${models[key]?.available?'available':'unavailable'}`}><i/>{models[key]?.available?'Ready':'Missing'}</span></div>)}</div></Panel>
  </>
}

function ReportsAuditPage({ reports }: { reports: Reports | null }) {
  const [audit, setAudit] = useState<{ verified: boolean; events: number } | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    request<{ verified: boolean; events: number }>('/api/investigation/audit')
      .then((value) => { if (active) setAudit(value) })
      .catch((reason: Error) => { if (active) setError(reason.message) })
    return () => { active = false }
  }, [])
  const common = reports?.common_holdout
  return <>
    <PageHeading eyebrow="REPORTING + AUDIT" title="Evidence, not theatre." text="Read-only evaluation summaries and the local append-only investigation audit chain. Nothing on this page changes model thresholds or case history." action={<span className="offline-pill"><Icon name="lock" size={14}/> READ ONLY</span>} />
    {error && <div className="notice notice-error" role="alert"><Icon name="alert"/><span>{error} Connect an analyst session to verify protected audit history.</span></div>}
    <div className="report-grid">
      <Panel className="report-status-card"><div className="eyebrow">AUDIT CHAIN</div><div className={`report-status-icon ${audit?.verified ? 'report-ok' : ''}`}><Icon name={audit?.verified ? 'check' : 'lock'} size={22}/></div><h2>{audit ? (audit.verified ? 'Chain verified' : 'Verification unavailable') : 'Awaiting verification'}</h2><p>{audit ? `${audit.events} append-only events checked locally.` : 'The backend audit endpoint has not returned a result.'}</p><span className="report-footnote">Local tamper evidence · not external compliance certification</span></Panel>
      <Panel className="report-summary-card"><div className="panel-top"><SectionTitle label="Common holdout report" aside="SAVED EVIDENCE"/></div>{common ? <><div className="report-summary-metrics"><div><span>Rows</span><strong>{number(common.holdout.rows)}</strong></div><div><span>Fraud labels</span><strong>{number(common.holdout.fraud_rows)}</strong></div><div><span>Split</span><strong>Chronological</strong></div></div><p>One saved post-hoc comparison using the shared labelled holdout. It does not establish model superiority or production performance.</p></> : <EmptyState title="Report unavailable" detail="No common-holdout report was returned by the backend."/>}</Panel>
    </div>
    <Panel className="report-limits"><SectionTitle label="Evidence boundaries" aside="PUBLICATION NOTES"/><div className="report-limit-list"><div><Icon name="alert" size={15}/><span>Historical evaluation metrics are not live monitoring.</span></div><div><Icon name="alert" size={15}/><span>Analyst feedback remains unverified and is never automatic training truth.</span></div><div><Icon name="alert" size={15}/><span>Browser verification, neural inference, and production deployment remain separately scoped.</span></div></div></Panel>
  </>
}

function Methodology({ report }: { report: CommonReport | null }) {
  return <>
    <PageHeading eyebrow="RESEARCH NOTES" title="Methodology" text="The evaluation protocol, model inputs, graph semantics, and important limits behind this project." action={<span className="offline-pill"><Icon name="book" size={14}/> DOCUMENTED PROTOCOL</span>} />
    <div className="method-layout"><div className="method-main">
      <Panel className="method-card"><SectionTitle label="Dataset" aside="IEEE-CIS FRAUD DETECTION"/><p className="method-lead">FraudShift uses the labelled IEEE-CIS transaction training table. Competition test rows are not used as labelled evaluation data. Identity data is not joined for model features or graph relationships.</p><div className="method-facts"><div><span>Label</span><strong>isFraud</strong></div><div><span>Event time</span><strong>TransactionDT</strong></div><div><span>Holdout rows</span><strong>{number(report?.holdout.rows)}</strong></div><div><span>Holdout fraud</span><strong>{number(report?.holdout.fraud_rows)}</strong></div></div></Panel>
      <Panel className="method-card"><SectionTitle label="Chronological evaluation" aside="NO RANDOM SPLIT"/><div className="split-rail"><div className="split-segment split-train"><span>TRAIN</span><strong>70%</strong><small>Gradient fitting</small></div><div className="split-segment split-validation"><span>VALIDATION</span><strong>15%</strong><small>Threshold choice</small></div><div className="split-segment split-test"><span>FINAL HOLDOUT</span><strong>15%</strong><small>Final reporting</small></div></div><p className="muted-copy">Partitions are based on distinct TransactionDT values; tied timestamps remain together. The final holdout is not used to fit models or select thresholds.</p></Panel>
      <Panel className="method-card"><SectionTitle label="Feature preparation" aside="TRAIN-ONLY FIT"/><div className="method-two-col"><div className="method-point"><span className="method-icon blue-soft"><Icon name="grid"/></span><div><strong>Classical SGD</strong><p>Missing values are imputed; categorical values are normalized and one-hot encoded. Numeric fields are scaled. Transformers are fit on training data only.</p></div></div><div className="method-point"><span className="method-icon teal-soft"><Icon name="pulse"/></span><div><strong>MLP and GraphSAGE</strong><p>Numeric fields use train-period medians and standardization statistics. Identifiers and the fraud label are excluded from numeric features.</p></div></div></div></Panel>
      <Panel className="method-card"><SectionTitle label="Temporal graph construction" aside="CARD1 CANDIDATE EDGE"/><p className="method-lead">Each transaction is one node. Exact non-missing card1 values define candidate connections to up to eight most recent earlier transactions.</p><div className="method-bullet-grid"><div><Icon name="check"/><span>Strictly earlier timestamps only</span></div><div><Icon name="check"/><span>No same-time edges or self loops</span></div><div><Icon name="check"/><span>Fraud labels are not graph inputs</span></div><div><Icon name="check"/><span>Two mean-aggregating layers</span></div></div></Panel>
      <Panel className="method-card"><SectionTitle label="Leakage and interpretation" aside="GUARDRAILS"/><div className="safeguard-list"><Safeguard ok title="Validation-selected thresholds" text="Each saved decision threshold was selected on validation data and reused for holdout metrics."/><Safeguard ok title="Causal messages" text="Validation and holdout predictions may use earlier unlabeled transaction features, never future-to-past graph messages."/><Safeguard warning title="Feature provenance" text="Anonymized C*, D*, and V* field availability and semantics cannot be certified from this repository alone."/><Safeguard warning title="Entity validity" text="card1 is an unverified proxy, not confirmed customer, card, or account identity."/></div></Panel>
    </div><aside className="method-rail"><Panel className="method-rail-card"><div className="rail-icon"><Icon name="shield" size={18}/></div><div className="eyebrow">PROJECT BOUNDARY</div><h3>Research, not production.</h3><p>No live transaction feed, automatic blocking, investigator feedback, or measured fraud savings are implemented.</p></Panel><Panel className="method-rail-card"><div className="eyebrow">MODEL LIMITS</div><h3>What results mean</h3><ul><li>Single saved experimental runs</li><li>No hyperparameter search or repeated-seed confidence intervals</li><li>Calibration scores are diagnostic, not corrected probabilities</li><li>Novelty is not proven to identify new fraud schemes</li></ul></Panel><Panel className="method-rail-card"><div className="eyebrow">COMMON HOLDOUT</div><div className="rail-big">{number(report?.holdout.rows)}</div><p>Rows from the labelled training file scored using all saved models.</p></Panel></aside></div>
  </>
}

function EmptyState({ title, detail }: { title: string; detail: string }) { return <div className="empty-state"><div className="empty-icon"><Icon name="chart"/></div><strong>{title}</strong><p>{detail}</p></div> }

export default App
