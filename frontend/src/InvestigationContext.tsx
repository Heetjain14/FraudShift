import { createContext, useContext, useMemo, useState, type ReactNode } from 'react'

export type InvestigationState = {
  datasetId: string
  transactionId: string
  detail: Record<string, unknown> | null
  related: Record<string, unknown> | null
  entity: Record<string, unknown> | null
  report: Record<string, any> | null
  caseId: string
  selectionUpdatedAt: string
}

const STORAGE_KEY = 'fraudshift.investigation.selection'
const initialState: InvestigationState = { datasetId: '', transactionId: '', detail: null, related: null, entity: null, report: null, caseId: '', selectionUpdatedAt: '' }

function loadInitialState(): InvestigationState {
  if (typeof window === 'undefined') return initialState
  try {
    const saved = JSON.parse(window.sessionStorage.getItem(STORAGE_KEY) || '{}') as Partial<InvestigationState>
    return { ...initialState, datasetId: saved.datasetId || '', transactionId: saved.transactionId || '', selectionUpdatedAt: saved.selectionUpdatedAt || '' }
  } catch { return initialState }
}
const Context = createContext<{ state: InvestigationState; update: (patch: Partial<InvestigationState>) => void; clear: () => void } | null>(null)

export function InvestigationProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState(loadInitialState)
  const value = useMemo(() => ({ state, update: (patch: Partial<InvestigationState>) => setState(previous => {
    const next = { ...previous, ...patch }
    if (typeof window !== 'undefined' && (patch.datasetId !== undefined || patch.transactionId !== undefined)) {
      const selection = { datasetId: next.datasetId, transactionId: next.transactionId, selectionUpdatedAt: new Date().toISOString() }
      window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(selection))
      next.selectionUpdatedAt = selection.selectionUpdatedAt
    }
    return next
  }), clear: () => { setState(initialState); if (typeof window !== 'undefined') window.sessionStorage.removeItem(STORAGE_KEY) } }), [state])
  return <Context.Provider value={value}>{children}</Context.Provider>
}

export function useInvestigation() {
  const value = useContext(Context)
  if (!value) throw new Error('useInvestigation must be used inside InvestigationProvider')
  return value
}
