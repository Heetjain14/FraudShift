import { useEffect, useState } from 'react'
import { downloadDataset, request, setSessionToken } from './lib/api'

type Dataset = { id: string; rows: number; created: string; provenance: { model?: string; warnings?: string[] } }
type Case = { id: string; title: string; status: string; owner: string }
type Row = Record<string, string | number | boolean | null>
type CaseDetail = Case & { transactions: Array<{ dataset_id: string; transaction_id: string }>; history: Array<{ timestamp: string; actor: string; action: string; payload: Record<string, unknown> }> }
const prefix = '/api/investigation'

export default function InvestigationWorkspace({ onAccessChanged }: { onAccessChanged: () => void }) {
  const [token, setToken] = useState('')
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [cases, setCases] = useState<Case[]>([])
  const [dataset, setDataset] = useState('')
  const [rows, setRows] = useState<Row[]>([])
  const [total, setTotal] = useState(0)
  const [query, setQuery] = useState('')
  const [minRisk, setMinRisk] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [columns, setColumns] = useState<string[]>([])
  const [fields, setFields] = useState<string[]>([])
  const [mapping, setMapping] = useState<Record<string, string>>({})
  const [adapter, setAdapter] = useState('generic')
  const [timezone, setTimezone] = useState('UTC')
  const [unit, setUnit] = useState('')
  const [origin, setOrigin] = useState('')
  const [score, setScore] = useState(false)
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [selected, setSelected] = useState('')
  const [entity, setEntity] = useState('')
  const [caseId, setCaseId] = useState('')
  const [caseDetail, setCaseDetail] = useState<CaseDetail | null>(null)
  const [title, setTitle] = useState('')
  const [note, setNote] = useState('')
  const [reference, setReference] = useState('')
  const [report, setReport] = useState<Record<string, any> | null>(null)
  const [anomaly, setAnomaly] = useState(false)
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
  }
  useEffect(() => { void run(refresh) }, [])
  useEffect(() => { setRows([]); setTotal(0); setSelected(''); setDetail(null) }, [dataset])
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
  }
  async function exportData() {
    const blob = await downloadDataset(`${prefix}/datasets/${dataset}/export`)
    const url = URL.createObjectURL(blob); const link = document.createElement('a')
    link.href = url; link.download = 'fraudshift_transactions.csv'; link.click(); URL.revokeObjectURL(url)
  }

  return <div className="investigation-workspace">
    <div className="page-heading"><div><div className="eyebrow">ANALYST WORKSPACE</div><h1>Investigate changes. Keep the evidence.</h1><p>Mapped transaction data, reference-window monitoring and an auditable local case history.</p></div></div>
    <section className="panel workspace-panel">
      <h2>Session access</h2><p>Persistent changes require a configured analyst token. The token stays in browser memory for this session.</p>
      <div className="workspace-controls"><input aria-label="Analyst token" type="password" value={token} autoComplete="off" onChange={e => setToken(e.target.value)} placeholder="Bearer token"/>
        <button disabled={busy} onClick={() => void run(async () => { setSessionToken(token); onAccessChanged(); await refresh(); setMessage('Session connected.') })}>Connect / refresh</button></div>
    </section>
    {error && <div className="notice notice-error" role="alert">{error}</div>}
    {message && <div className="notice" role="status">{message}</div>}
    <section className="panel workspace-panel">
      <h2>1. Import and map columns</h2><p>Only mapped fields are stored. Generic data receives no supervised risk score unless it matches the saved SGD model input schema.</p>
      <div className="workspace-controls"><input aria-label="Transaction CSV" type="file" accept=".csv" onChange={e => { setFile(e.target.files?.[0] || null); setColumns([]); setMapping({}) }}/>
        <button disabled={!file || busy} onClick={() => void run(async () => {
          const form = new FormData(); form.append('file', file!)
          const data = await request<{ columns: string[]; mapping: Record<string, string>; ambiguous: Record<string, string[]> }>(prefix + '/inspect', { method: 'POST', body: form })
          setColumns(data.columns); setMapping(data.mapping)
          setMessage(Object.keys(data.ambiguous).length ? 'Ambiguous aliases found. Choose mappings manually.' : 'Columns inspected. Review the mappings before importing.')
        })}>Inspect CSV</button></div>
      {columns.length > 0 && <>
        <div className="mapping-grid">{fields.map(field => <label key={field}>{field}{['transaction_id', 'timestamp', 'amount'].includes(field) ? ' *' : ''}
          <select value={mapping[field] || ''} onChange={e => setMapping(previous => ({ ...previous, [field]: e.target.value }))}>
            <option value="">Do not import</option>{columns.map(c => <option key={c}>{c}</option>)}
          </select></label>)}</div>
        <div className="workspace-controls"><label>Dataset adapter<select value={adapter} onChange={e => setAdapter(e.target.value)}><option value="generic">Generic transactions</option><option value="ieee_cis">IEEE-CIS (elapsed time)</option><option value="upi_bank">UPI / bank-style</option><option value="crypto">Crypto (explicit units)</option></select></label>
          <label>Naive timestamp timezone<input value={timezone} onChange={e => setTimezone(e.target.value)}/></label>
          <label>Numeric timestamp unit<select value={unit} onChange={e => setUnit(e.target.value)}><option value="">ISO date/time</option>{['s', 'ms', 'us', 'ns'].map(u => <option key={u}>{u}</option>)}</select></label>
          <label>Numeric timestamp origin<input value={origin} onChange={e => setOrigin(e.target.value)} placeholder="unix or declared date"/></label></div>
        <label><input type="checkbox" checked={score} onChange={e => setScore(e.target.checked)}/> Score original columns with saved SGD model (requires compatible features)</label>
        <div><button disabled={busy} onClick={() => void run(async () => {
          const form = new FormData(); form.append('file', file!); form.append('mapping', JSON.stringify(Object.fromEntries(Object.entries(mapping).filter(([, v]) => v))))
          form.append('adapter', adapter); form.append('declared_timezone', timezone)
          if (unit) { form.append('timestamp_unit', unit); form.append('timestamp_origin', origin) }
          if (score) form.append('model', 'sgd')
          const data = await request<{ dataset_id: string; rows: number; warnings: string[] }>(prefix + '/datasets', { method: 'POST', body: form })
          await refresh(); setDataset(data.dataset_id); setMessage(`Imported ${data.rows} transactions. ${data.warnings.join(' ')}`)
        })}>Import mapped transactions</button></div>
      </>}
    </section>
    <section className="panel workspace-panel">
      <h2>2. Transaction and entity investigation</h2>
      <div className="workspace-controls"><label>Dataset<select value={dataset} onChange={e => setDataset(e.target.value)}><option value="">Choose dataset</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.created.slice(0, 19)} · {d.rows} rows · {d.provenance.model || 'unscored'}</option>)}</select></label>
        <input aria-label="Search transaction ID" placeholder="Search transaction ID" value={query} onChange={e => setQuery(e.target.value)}/>
        <input aria-label="Minimum model risk" type="number" min="0" max="1" step=".05" placeholder="Minimum model risk" value={minRisk} onChange={e => setMinRisk(e.target.value)}/>
        <button disabled={!dataset || busy} onClick={() => void run(loadRows)}>Search</button>
        <button disabled={!dataset || busy} onClick={() => void run(exportData)}>Export CSV</button></div>
      <p>{total} matching transactions. Showing up to 100. Unscored rows are excluded when a risk filter is active.</p>
      {rows.length > 0 && <div className="workspace-table"><table><thead><tr>{['Transaction', 'Timestamp', 'Amount', 'Model risk', 'Alert'].map(h => <th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map(row => <tr key={String(row.transaction_id)} className={selected === row.transaction_id ? 'selected-row' : ''}>
        <td><button onClick={() => void run(async () => { setSelected(String(row.transaction_id)); setDetail(await request(`${prefix}/datasets/${dataset}/transactions/${encodeURIComponent(String(row.transaction_id))}`)) })}>{row.transaction_id}</button></td>
        <td>{row.timestamp}</td><td>{row.amount} {row.currency}</td><td>{typeof row.fraud_score === 'number' ? row.fraud_score.toFixed(4) : 'Unscored'}</td><td>{row.alert === true ? 'Review signal' : '—'}</td>
      </tr>)}</tbody></table></div>}
      <div className="workspace-controls"><input aria-label="Entity value" placeholder="Sender entity value" value={entity} onChange={e => setEntity(e.target.value)}/><button disabled={!dataset || !entity || busy} onClick={() => void run(async () => setDetail(await request(`${prefix}/datasets/${dataset}/entities?value=${encodeURIComponent(entity)}`)))}>Inspect sender history</button></div>
      {detail && <details open><summary>Transaction / entity evidence</summary><pre>{JSON.stringify(detail, null, 2)}</pre></details>}
    </section>
    <section className="panel workspace-panel">
      <h2>3. Emerging behaviour</h2><p>Reference must end strictly before the current dataset begins. Analyze one currency at a time. Shift and anomaly signals are not confirmed fraud.</p>
      <div className="workspace-controls"><label>Reference dataset<select value={reference} onChange={e => setReference(e.target.value)}><option value="">Choose reference</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.created.slice(0, 19)} · {d.rows} rows</option>)}</select></label>
        <label><input type="checkbox" checked={anomaly} onChange={e => setAnomaly(e.target.checked)}/> Include independent median/MAD anomaly scores</label>
        <button disabled={!reference || !dataset || busy} onClick={() => void run(async () => setReport(await request(prefix + '/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ reference_id: reference, current_id: dataset, anomaly }) })))}>Compare to selected current dataset</button></div>
      {report && <><div className="workspace-metrics">{Object.entries(report.distribution).map(([name, value]) => { const d = value as { psi: number | null; shift_flag: boolean; status: string }; return <div key={name}><strong>{name}</strong><span>PSI {d.psi?.toFixed(3) ?? 'unavailable'}</span><span>{d.shift_flag ? 'Distribution shift flag' : d.status}</span></div> })}</div>
        <p>Unseen entity rows: {report.novelty?.unseen_rows ?? 'field unavailable'} · New directed relationships: {report.relationships?.new_unique_relationships ?? 'fields unavailable'}</p>
        <details><summary>Monitoring diagnostics and limitations</summary><pre>{JSON.stringify(report, null, 2)}</pre></details></>}
    </section>
    <section className="panel workspace-panel">
      <h2>4. Cases and analyst feedback</h2><p>Review decisions remain analyst assertions. They are never automatically converted into training labels.</p>
      <div className="workspace-controls"><input aria-label="New case title" value={title} onChange={e => setTitle(e.target.value)} placeholder="New case title" maxLength={200}/>
        <button disabled={!title.trim() || busy} onClick={() => void run(async () => { const data = await request<{ case_id: string }>(prefix + '/cases', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title }) }); setCaseId(data.case_id); setCaseDetail(await request(`${prefix}/cases/${data.case_id}`)); setTitle(''); await refresh() })}>Create case</button>
        <label>Case<select value={caseId} onChange={e => { setCaseId(e.target.value); setCaseDetail(null) }}><option value="">Choose case</option>{cases.map(c => <option key={c.id} value={c.id}>{c.title} · {c.status}</option>)}</select></label>
        <button disabled={!caseId || busy} onClick={() => void run(async () => setCaseDetail(await request(`${prefix}/cases/${caseId}`)))}>Open case</button></div>
      <div className="workspace-controls"><button disabled={!caseId || !selected || busy} onClick={() => void run(() => caseAction('assign'))}>Assign selected transaction {selected}</button>
        <label>Case status<select disabled={!caseId || busy} value={caseDetail?.status || ''} onChange={e => void run(() => caseAction('status', e.target.value))}><option value="">Set status</option>{['open', 'investigating', 'closed'].map(s => <option key={s}>{s}</option>)}</select></label></div>
      <div className="workspace-controls"><textarea aria-label="Analyst note" placeholder="Analyst note (minimize sensitive details)" maxLength={4000} value={note} onChange={e => setNote(e.target.value)}/><button disabled={!caseId || !note.trim() || busy} onClick={() => void run(async () => { await caseAction('note', note); setNote('') })}>Add note</button></div>
      <div className="workspace-controls">{[['confirmed_fraud', 'Analyst: confirmed fraud'], ['legitimate', 'Analyst: legitimate'], ['requires_investigation', 'Further investigation']].map(([value, label]) => <button key={value} disabled={!caseId || !selected || busy} onClick={() => void run(() => caseAction('feedback', value))}>{label}</button>)}</div>
      {caseDetail && <details open><summary>Case history · {caseDetail.title}</summary><p>{caseDetail.transactions.length} assigned transactions</p><ol>{caseDetail.history.map((h, i) => <li key={i}><strong>{h.action}</strong> · {h.actor} · {h.timestamp}<pre>{JSON.stringify(h.payload, null, 2)}</pre></li>)}</ol></details>}
      <button disabled={busy} onClick={() => void run(async () => { const result = await request<{ verified: boolean; events: number }>(prefix + '/audit'); setMessage(`Audit chain verified: ${result.events} events. This is local tamper evidence, not external authentication.`) })}>Verify audit chain</button>
    </section>
  </div>
}
