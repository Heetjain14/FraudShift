import { useEffect, useState } from 'react'
import { downloadDataset, request } from './lib/api'
import { useInvestigation } from './InvestigationContext'

type Dataset = { id: string; rows: number; created: string; archived?: boolean; archived_at?: string | null; usage?: { referenced?: boolean; assigned_transactions?: number; referenced_cases?: number; audit_events?: number }; provenance: { model?: string; warnings?: string[]; filename?: string; source_name?: string; source_sha256?: string; timestamp_min?: string | number; timestamp_max?: string | number } }
type Case = { id: string; title: string; status: string; priority: string; owner: string; archived?: boolean; transaction_count?: number; updated?: string }
type Row = Record<string, string | number | boolean | null>
type CaseDetail = Case & { transactions: Array<{ dataset_id: string; transaction_id: string }>; history: Array<{ timestamp: string; actor: string; action: string; payload: Record<string, unknown> }> }
export type WorkspaceSection = 'data' | 'transaction' | 'emerging' | 'cases'
const prefix = '/api/investigation'
// Duplicate registrations are reported as a Possible duplicate only when the source hash matches exactly.
// Archive and duplicate-removal actions require a server-side reference-check endpoint; archiving is now available.

function DatasetRegistry({ datasets, onArchive, busy }: { datasets: Dataset[]; onArchive: (item: Dataset) => void; busy: boolean }) {
  const duplicateHashes = new Set(datasets.map(item => item.provenance.source_sha256).filter(Boolean).filter((hash, _, all) => all.filter(value => value === hash).length > 1))
  return <section className="dataset-registry" aria-label="Imported dataset registry">
    <div className="registry-heading"><div><span className="eyebrow">DATASET REGISTRY</span><h3>Imported datasets</h3></div><span className="registry-count">{datasets.length} registered</span></div>
    {datasets.length === 0 && <p className="muted-copy">No datasets are registered. Upload a CSV to begin; no placeholder records are shown.</p>}
    {datasets.length > 0 && <div className="dataset-list">{datasets.map(item => { const duplicate = Boolean(item.provenance.source_sha256 && duplicateHashes.has(item.provenance.source_sha256)); const name = item.provenance.filename || item.provenance.source_name || 'Uploaded CSV'; const referenced = Boolean(item.usage?.referenced); return <article className="dataset-row" key={item.id}><div className="dataset-row-main"><strong>{name}</strong><span className="mono">{item.id}</span></div><div className="dataset-row-meta"><span>{item.rows.toLocaleString()} rows</span><span>Registered {item.created.slice(0, 19)}</span><b className={duplicate ? 'dataset-status duplicate' : 'dataset-status'}>{duplicate ? 'Exact source duplicate' : 'Registered'}</b><button disabled={busy} onClick={() => onArchive(item)}>Archive registration</button></div>{duplicate && <p className="dataset-warning">This registration has the same source hash as another registration. Review the usage counts before archiving; this is not proof that the records are interchangeable.</p>}{referenced && <p className="dataset-warning">Referenced by {item.usage?.referenced_cases || 0} case(s), {item.usage?.assigned_transactions || 0} assignment(s), and {item.usage?.audit_events || 0} audit event(s). Archiving hides it from active selectors but preserves all evidence.</p>}</article>})}</div>}
    <div className="dataset-safety-note"><strong>Safe retention policy</strong><span>Archiving removes only this registration from active selectors. It never deletes the uploaded CSV, transaction rows, cases, findings or append-only audit events.</span><em>Permanent deletion is intentionally unavailable. Confirm the archive action and retain the source file separately.</em></div>
  </section>
}

export default function InvestigationWorkspace({ accessRevision, anchor, sections = ['data', 'transaction', 'emerging', 'cases'] }: { accessRevision: number; anchor?: string; sections?: WorkspaceSection[] }) {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [cases, setCases] = useState<Case[]>([])
  const { state: investigation, update } = useInvestigation()
  const dataset = investigation.datasetId
  const selected = investigation.transactionId
  const detail = investigation.detail
  const related = investigation.related
  const report = investigation.report
  const caseId = investigation.caseId
  const setDataset = (value: string) => update({ datasetId: value })
  const setSelected = (value: string) => update({ transactionId: value })
  const setDetail = (value: Record<string, unknown> | null) => update({ detail: value })
  const setRelated = (value: Record<string, unknown> | null) => update({ related: value })
  const setEntityEvidence = (value: Record<string, unknown> | null) => update({ entity: value })
  const setReport = (value: Record<string, any> | null) => update({ report: value })
  const setCaseId = (value: string) => update({ caseId: value })
  const windowLabel = (item?: Dataset) => item ? `${item.rows} rows · ${item.provenance.timestamp_min !== undefined && item.provenance.timestamp_max !== undefined ? `${item.provenance.timestamp_min} → ${item.provenance.timestamp_max}` : 'timestamp range unavailable'}` : 'Not selected'
  const [rows, setRows] = useState<Row[]>([])
  const [total, setTotal] = useState(0)
  const [query, setQuery] = useState('')
  const [minRisk, setMinRisk] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [columns, setColumns] = useState<string[]>([])
  const [quality, setQuality] = useState<Record<string, any> | null>(null)
  const [fields, setFields] = useState<string[]>([])
  const [mapping, setMapping] = useState<Record<string, string>>({})
  const [adapter, setAdapter] = useState('generic')
  const [timestampInterpretation, setTimestampInterpretation] = useState('calendar')
  const [timezone, setTimezone] = useState('UTC')
  const [unit, setUnit] = useState('')
  const [origin, setOrigin] = useState('')
  const [score, setScore] = useState(false)
  const [entity, setEntity] = useState('')
  const [caseDetail, setCaseDetail] = useState<CaseDetail | null>(null)
  const [title, setTitle] = useState('')
  const [priority, setPriority] = useState('normal')
  const [note, setNote] = useState('')
  const [reference, setReference] = useState('')
  const [anomaly, setAnomaly] = useState(false)
  const [anomalyMethod, setAnomalyMethod] = useState('mad')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function run(work: () => Promise<void>) {
    setBusy(true); setError(''); setMessage('')
    try { await work() } catch (e) { setError(e instanceof Error ? e.message : 'Request failed') }
    finally { setBusy(false) }
  }
  async function refresh() {
    const [a, b, schema] = await Promise.all([
      request<{ datasets: Dataset[] }>(prefix + '/datasets'), request<{ cases: Case[] }>(prefix + '/cases'),
      request<{ fields: string[] }>(prefix + '/schema'),
    ])
    setDatasets(a.datasets); setCases(b.cases); setFields(schema.fields)
    if (dataset && !a.datasets.some(item => item.id === dataset)) {
      update({ datasetId: '', transactionId: '', detail: null, related: null })
      setError('The previously selected dataset is no longer active. Select an active dataset before continuing.')
    } else if (dataset && selected) {
      try {
        const validated = await request<{ transaction: Record<string, unknown> }>(`${prefix}/datasets/${dataset}/transactions/${encodeURIComponent(selected)}`)
        update({ detail: validated.transaction })
      } catch {
        update({ transactionId: '', detail: null, related: null })
        setError('The previously selected transaction is no longer available in this dataset. Select another transaction.')
      }
    }
  }
  useEffect(() => { void run(refresh) }, [accessRevision])
  useEffect(() => { if (caseId) void run(async () => setCaseDetail(await request<CaseDetail>(`${prefix}/cases/${caseId}`))) }, [caseId, accessRevision])
  useEffect(() => {
    if (!anchor) return
    const target = document.getElementById(anchor)
    if (target) window.requestAnimationFrame(() => target.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  }, [anchor])
  async function loadRows() {
    const params = new URLSearchParams({ query, limit: '100' })
    if (minRisk) params.set('min_risk', minRisk)
    const data = await request<{ rows: Row[]; total: number }>(`${prefix}/datasets/${dataset}/transactions?${params}`)
    setRows(data.rows); setTotal(data.total)
  }
  async function caseAction(action: string, text?: string) {
    await request(`${prefix}/cases/${caseId}/actions`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, text, dataset_id: dataset || null, transaction_id: selected || null }) })
    setCaseDetail(await request<CaseDetail>(`${prefix}/cases/${caseId}`)); await refresh()
    if (action === 'assign') setMessage(`Transaction ${selected} assigned to case ${caseId}.`)
  }
  async function exportData() {
    const blob = await downloadDataset(`${prefix}/datasets/${dataset}/export`)
    const url = URL.createObjectURL(blob); const link = document.createElement('a')
    link.href = url; link.download = 'fraudshift_transactions.csv'; link.click(); URL.revokeObjectURL(url)
  }
  async function exportCase() {
    const blob = await downloadDataset(`${prefix}/cases/${caseId}/export`)
    const url = URL.createObjectURL(blob); const link = document.createElement('a')
    link.href = url; link.download = 'fraudshift_case_report.json'; link.click(); URL.revokeObjectURL(url)
  }

  const showAll = sections.length >= 4
  const show = (section: WorkspaceSection) => sections.includes(section)
  return <div className="investigation-workspace">
    {showAll && <><div className="page-heading"><div><div className="eyebrow">ANALYST WORKSPACE</div><h1>Investigate changes. Keep the evidence.</h1><p>Mapped transaction data, reference-window monitoring and an auditable local case history.</p></div></div>
    <nav className="workspace-index" aria-label="Investigation workspace sections">
      <a href="#data-integration">01 · Data integration</a><a href="#transaction-intelligence">02 · Transaction intelligence</a><a href="#emerging-lab">03 · Emerging fraud lab</a><a href="#case-management">04 · Case management</a>
    </nav></>}
    {error && <div className="notice notice-error" role="alert">{error}</div>}
    {message && <div className="notice" role="status">{message}</div>}
    {show('data') && <section id="data-integration" className="panel workspace-panel">
      <h2>1. Import and map columns</h2><p>Only mapped fields are stored. Generic data receives no supervised risk score unless it matches the saved SGD model input schema.</p>
      <DatasetRegistry datasets={datasets} busy={busy} onArchive={item => { if (!window.confirm(`Archive registration ${item.id}? No source file, transaction, case, or audit record will be deleted.`)) return; void run(async () => { await request(`${prefix}/datasets/${item.id}/archive`, { method: 'POST' }); await refresh(); if (dataset === item.id) setDataset(''); setMessage(`Archived ${item.id}; retained all underlying evidence.`) }) }}/>
      <div className="workspace-controls"><input aria-label="Transaction CSV" type="file" accept=".csv" onChange={e => { setFile(e.target.files?.[0] || null); setColumns([]); setMapping({}) }}/>
        <button disabled={!file || busy} onClick={() => void run(async () => {
          const form = new FormData(); form.append('file', file!)
          const data = await request<{ columns: string[]; mapping: Record<string, string>; ambiguous: Record<string, string[]> }>(prefix + '/inspect', { method: 'POST', body: form })
          setColumns(data.columns); setMapping(data.mapping); setQuality(data as any)
          setMessage(Object.keys(data.ambiguous).length ? 'Ambiguous aliases found. Choose mappings manually.' : 'Columns inspected. Review the mappings before importing.')
        })}>Inspect CSV</button></div>
      <div className="workspace-controls"><label>Existing dataset<select value={dataset} onChange={e => setDataset(e.target.value)}><option value="">Choose an imported dataset</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.created.slice(0, 19)} Â· {d.rows} rows Â· {d.provenance.model || 'unscored'}</option>)}</select></label><span>Selection is used by the investigation and monitoring modules; importing never overwrites an existing dataset.</span></div>
      {columns.length > 0 && <>
        {quality && <p>Detected {quality.columns?.length ?? columns.length} columns · {quality.rows ?? 0} rows · {Object.values(quality.missing || {}).filter((value: any) => value > 0).length} columns with missing values · {quality.duplicate_rows ?? 0} duplicate rows. Review before import.</p>}
        <div className="mapping-grid">{fields.map(field => <label key={field}>{field}{['transaction_id', 'timestamp', 'amount'].includes(field) ? ' *' : ''}
          <select value={mapping[field] || ''} onChange={e => setMapping(previous => ({ ...previous, [field]: e.target.value }))}>
            <option value="">Do not import</option>{columns.map(c => <option key={c}>{c}</option>)}
          </select></label>)}</div>
        <div className="workspace-controls"><label>Dataset adapter<select value={adapter} onChange={e => setAdapter(e.target.value)}><option value="generic">Generic transactions</option><option value="ieee_cis">IEEE-CIS (TransactionDT)</option><option value="upi_bank">UPI / bank-style</option><option value="crypto">Crypto (explicit units)</option></select></label>
          <label>Timestamp interpretation<select value={timestampInterpretation} onChange={e => { setTimestampInterpretation(e.target.value); if (e.target.value === 'relative') setOrigin('') }}><option value="calendar">Calendar timestamp</option><option value="relative">Relative elapsed time</option></select></label>
          {timestampInterpretation === 'calendar' && <label>Naive timestamp timezone<input value={timezone} onChange={e => setTimezone(e.target.value)}/></label>}
          <label>{timestampInterpretation === 'relative' ? 'Elapsed-time unit' : 'Numeric timestamp unit'}<select value={unit} onChange={e => setUnit(e.target.value)}><option value="">{timestampInterpretation === 'relative' ? 'Select unit' : 'ISO date/time'}</option>{(timestampInterpretation === 'relative' ? ['s', 'ms', 'min'] : ['s', 'ms', 'us', 'ns']).map(u => <option key={u}>{u}</option>)}</select></label>
          {timestampInterpretation === 'calendar' && <label>Numeric timestamp origin<input value={origin} onChange={e => setOrigin(e.target.value)} placeholder="unix or declared date"/></label>}
          {timestampInterpretation === 'relative' && <span className="timestamp-help">Source elapsed values stay numeric; no calendar date is created.</span>}
        </div>
        <label><input type="checkbox" checked={score} onChange={e => setScore(e.target.checked)}/> Score original columns with saved SGD model (requires compatible features)</label>
        <div><button disabled={busy} onClick={() => void run(async () => {
          const form = new FormData(); form.append('file', file!); form.append('mapping', JSON.stringify(Object.fromEntries(Object.entries(mapping).filter(([, v]) => v))))
          form.append('adapter', adapter); form.append('declared_timezone', timezone)
          form.append('timestamp_interpretation', timestampInterpretation)
          if (unit) form.append('timestamp_unit', unit)
          if (timestampInterpretation === 'calendar' && origin) form.append('timestamp_origin', origin)
          if (score) form.append('model', 'sgd')
          const data = await request<{ dataset_id: string; rows: number; warnings: string[] }>(prefix + '/datasets', { method: 'POST', body: form })
          await refresh(); setDataset(data.dataset_id); setMessage(`Imported ${data.rows} transactions. ${data.warnings.join(' ')}`)
        })}>Import mapped transactions</button></div>
      </>}
    </section>}
    {show('transaction') && <section id="transaction-intelligence" className="panel workspace-panel">
      <h2>2. Transaction and entity investigation</h2>
      <div className="workspace-controls"><label>Dataset<select value={dataset} onChange={e => setDataset(e.target.value)}><option value="">Choose dataset</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.created.slice(0, 19)} · {d.rows} rows · {d.provenance.model || 'unscored'}</option>)}</select></label>
        <input aria-label="Search transaction ID" placeholder="Search transaction ID" value={query} onChange={e => setQuery(e.target.value)}/>
        <input aria-label="Minimum model risk" type="number" min="0" max="1" step=".05" placeholder="Minimum model risk" value={minRisk} onChange={e => setMinRisk(e.target.value)}/>
        <button disabled={!dataset || busy} onClick={() => void run(loadRows)}>Search</button>
        <button disabled={!dataset || busy} onClick={() => void run(exportData)}>Export CSV</button></div>
      <p>{total} matching transactions. Showing up to 100. Unscored rows are excluded when a risk filter is active.</p>
      {rows.length > 0 && <div className="workspace-table"><table><thead><tr>{['Transaction', 'Timestamp', 'Amount', 'Model risk', 'Alert'].map(h => <th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map(row => <tr key={String(row.transaction_id)} className={selected === row.transaction_id ? 'selected-row' : ''}>
        <td><button onClick={() => void run(async () => { setSelected(String(row.transaction_id)); setRelated(null); setEntityEvidence(null); setDetail(await request(`${prefix}/datasets/${dataset}/transactions/${encodeURIComponent(String(row.transaction_id))}`)) })}>{row.transaction_id}</button></td>
        <td>{row.timestamp}</td><td>{row.amount} {row.currency}</td><td>{typeof row.fraud_score === 'number' ? row.fraud_score.toFixed(4) : 'Unscored'}</td><td>{row.alert === true ? 'Review signal' : '—'}</td>
      </tr>)}</tbody></table></div>}
      <div className="workspace-controls"><input aria-label="Entity value" placeholder="Sender entity value" value={entity} onChange={e => setEntity(e.target.value)}/><button disabled={!dataset || !entity || busy} onClick={() => void run(async () => setEntityEvidence(await request(`${prefix}/datasets/${dataset}/entities?value=${encodeURIComponent(entity)}`)))}>Inspect sender history</button><button disabled={!dataset || !selected || busy} onClick={() => void run(async () => setRelated(await request(`${prefix}/datasets/${dataset}/transactions/${encodeURIComponent(selected)}/related`)))}>Find related activity</button><button disabled={!selected || busy} onClick={() => { setSelected(''); setDetail(null); setRelated(null); setEntityEvidence(null) }}>Clear selected transaction</button></div>
      {detail && <details open><summary>Transaction / entity evidence</summary><pre>{JSON.stringify(detail, null, 2)}</pre></details>}
      {related && <details open><summary>Related transaction evidence</summary><pre>{JSON.stringify(related, null, 2)}</pre></details>}
    </section>}
    {show('emerging') && <section id="emerging-lab" className="panel workspace-panel">
      <h2>3. Emerging behaviour</h2><p>Reference must end strictly before the current dataset begins. Fraud probability, anomaly score and drift warning are separate signals; none confirms fraud or concept drift.</p>
      <div className="window-context"><strong>Comparison windows</strong><span>Reference: {windowLabel(datasets.find(item => item.id === reference))}</span><span>Current: {windowLabel(datasets.find(item => item.id === dataset))}</span>{datasets.length < 2 && <em>A separate earlier reference period is required; no comparison is fabricated.</em>}{selected && <span>Transaction context: <b>{selected}</b></span>}</div>
      <div className="workspace-controls"><label>Reference dataset<select value={reference} onChange={e => setReference(e.target.value)}><option value="">Choose reference</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.created.slice(0, 19)} · {d.rows} rows</option>)}</select></label>
        <label><input type="checkbox" checked={anomaly} onChange={e => setAnomaly(e.target.checked)}/> Include independent anomaly scores</label>
        <label>Anomaly baseline<select value={anomalyMethod} onChange={e => setAnomalyMethod(e.target.value)}><option value="mad">Reference median/MAD</option><option value="isolation_forest">Isolation Forest (if available)</option></select></label>
        <button disabled={!reference || !dataset || reference === dataset || busy} onClick={() => void run(async () => setReport(await request(prefix + '/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ reference_id: reference, current_id: dataset, anomaly, anomaly_method: anomalyMethod }) })))}>Compare to selected current dataset</button></div>
      {reference && dataset && reference === dataset && <div className="notice notice-warn" role="status">Reference and current datasets are identical. Select a separate earlier reference period; the temporal safeguard will not be bypassed.</div>}
      {report && <><div className="workspace-metrics">{Object.entries(report.distribution).map(([name, value]) => { const d = value as { psi: number | null; shift_flag: boolean; status: string }; return <div key={name}><strong>{name}</strong><span>PSI {d.psi?.toFixed(3) ?? 'unavailable'}</span><span>{d.shift_flag ? 'Distribution shift flag' : d.status}</span></div> })}</div>
        <p>Unseen entity rows: {report.novelty?.unseen_rows ?? 'field unavailable'} · New directed relationships: {report.relationships?.new_unique_relationships ?? 'fields unavailable'} · Sequential drift: {report.sequential?.amount?.drift_flag ? 'warning' : 'no warning'}</p>
        <details><summary>Monitoring diagnostics and limitations</summary><pre>{JSON.stringify(report, null, 2)}</pre></details></>}
    </section>}
    {show('cases') && <section id="case-management" className="panel workspace-panel">
      <h2>4. Cases and analyst feedback</h2><p>Review decisions remain analyst assertions. They are never automatically converted into training labels.</p>
      <div className="workspace-controls"><input aria-label="New case title" value={title} onChange={e => setTitle(e.target.value)} placeholder="New case title" maxLength={200}/>
        <label>Priority<select value={priority} onChange={e => setPriority(e.target.value)}>{['low', 'normal', 'high', 'critical'].map(value => <option key={value}>{value}</option>)}</select></label>
        <button disabled={!title.trim() || busy} onClick={() => void run(async () => { const data = await request<{ case_id: string }>(prefix + '/cases', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title, priority }) }); setCaseId(data.case_id); setCaseDetail(await request(`${prefix}/cases/${data.case_id}`)); setTitle(''); await refresh() })}>Create case</button>
        <label>Case<select value={caseId} onChange={e => { setCaseId(e.target.value); setCaseDetail(null) }}><option value="">Choose case</option>{cases.map(c => <option key={c.id} value={c.id}>{c.title} · {c.status}</option>)}</select></label>
        <button disabled={!caseId || busy} onClick={() => void run(async () => setCaseDetail(await request(`${prefix}/cases/${caseId}`)))}>Open case</button>
        <button disabled={!caseId || busy} onClick={() => void run(exportCase)}>Export case report</button></div>
      <div className="workspace-controls"><button disabled={!caseId || !selected || busy} onClick={() => void run(() => caseAction('assign'))}>Assign selected transaction {selected}</button>
        <label>Case status<select disabled={!caseId || busy} value={caseDetail?.status || ''} onChange={e => void run(() => caseAction('status', e.target.value))}><option value="">Set status</option>{['open', 'investigating', 'closed'].map(s => <option key={s}>{s}</option>)}</select></label>
        <label>Case priority<select disabled={!caseId || busy} value={caseDetail?.priority || priority} onChange={e => void run(() => caseAction('priority', e.target.value))}>{['low', 'normal', 'high', 'critical'].map(s => <option key={s}>{s}</option>)}</select></label></div>
      <div className="workspace-controls"><textarea aria-label="Analyst note" placeholder="Analyst note (minimize sensitive details)" maxLength={4000} value={note} onChange={e => setNote(e.target.value)}/><button disabled={!caseId || !note.trim() || busy} onClick={() => void run(async () => { await caseAction('note', note); setNote('') })}>Add note</button></div>
      <div className="workspace-controls">{[['confirmed_fraud', 'Analyst: confirmed fraud'], ['legitimate', 'Analyst: legitimate'], ['requires_investigation', 'Further investigation']].map(([value, label]) => <button key={value} disabled={!caseId || !selected || busy} onClick={() => void run(() => caseAction('feedback', value))}>{label}</button>)}</div>
      <div className="workspace-controls"><button disabled={!caseId || busy} onClick={() => void run(async () => { await request(`${prefix}/cases/${caseId}/archive`, { method: 'POST' }); await refresh(); setCaseDetail(await request(`${prefix}/cases/${caseId}`)); setMessage('Case archived; history and assignments were preserved.') })}>Archive case</button><button disabled={!caseId || busy} onClick={() => void run(async () => { await request(`${prefix}/cases/${caseId}/restore`, { method: 'POST' }); await refresh(); setCaseDetail(await request(`${prefix}/cases/${caseId}`)); setMessage('Case restored.') })}>Restore case</button></div>
      {caseDetail && <details open><summary>Case history · {caseDetail.title}</summary><p>{caseDetail.transactions.length} assigned transactions</p><ol>{caseDetail.history.map((h, i) => <li key={i}><strong>{h.action}</strong> · {h.actor} · {h.timestamp}<pre>{JSON.stringify(h.payload, null, 2)}</pre></li>)}</ol></details>}
      <button disabled={busy} onClick={() => void run(async () => { const result = await request<{ verified: boolean; events: number }>(prefix + '/audit'); setMessage(`Audit chain verified: ${result.events} events. This is local tamper evidence, not external authentication.`) })}>Verify audit chain</button>
    </section>}
  </div>
}
