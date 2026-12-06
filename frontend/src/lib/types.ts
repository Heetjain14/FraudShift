export type MetricSet = {
  average_precision: number
  roc_auc: number
  precision: number
  recall: number
  f1: number
  brier_score?: number
  [key: string]: unknown
}

export type CommonReport = {
  report_type: 'common_holdout_comparison'
  title: string
  dataset: string
  evaluation_method: string
  holdout: {
    rows: number
    fraud_rows: number
    time_column: string
    time_min: number
    time_max: number
    split_strategy: string
  }
  training_regimes: Record<string, string>
  thresholds: Record<string, { value: number; source: string }>
  metrics: Record<string, MetricSet>
  interpretation_limitations: string[]
}

export type Reports = {
  common_holdout: CommonReport | null
  original_evaluations: Record<string, Record<string, any>>
}

export type ModelMetadata = {
  available: boolean
  runtime_state?: 'loaded' | 'unverified' | 'unavailable'
  message?: string
  threshold?: number
  feature_count?: number
  required_columns?: string[]
  graph?: {
    node_count: number
    edge_count: number
    relation: string
    max_incoming_neighbors: number
    edge_direction: string
    same_timestamp_edges: boolean
    self_loops: boolean
    labels_in_graph: boolean
    cross_period_edges: string
  }
  graph_context_available?: boolean
}

export type ModelStatus = {
  status: 'ok' | 'degraded'
  models: Record<string, { available: boolean; message: string; runtime_state?: 'loaded' | 'unverified' | 'unavailable' }>
}

export type ScoringResult = {
  model: string
  rows: Array<Record<string, string | number | boolean | null>>
  row_count: number
  alert_count: number
  threshold: number
  note: string
}
