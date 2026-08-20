PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS correction_requests (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('fact', 'behavior', 'style', 'safety', 'domain', 'unknown')),
  prompt TEXT NOT NULL,
  target_output TEXT,
  bad_output TEXT,
  chosen TEXT,
  rejected TEXT,
  scope TEXT NOT NULL DEFAULT 'single',
  evidence TEXT,
  risk_level TEXT NOT NULL DEFAULT 'low' CHECK (risk_level IN ('low', 'medium', 'high')),
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS routing_decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  correction_id TEXT NOT NULL,
  route TEXT NOT NULL,
  reason TEXT NOT NULL,
  count_signal INTEGER NOT NULL DEFAULT 1,
  kind_signal TEXT,
  conflict_signal INTEGER NOT NULL DEFAULT 0 CHECK (conflict_signal IN (0, 1)),
  requires_training INTEGER NOT NULL DEFAULT 0 CHECK (requires_training IN (0, 1)),
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (correction_id) REFERENCES correction_requests(id)
);

CREATE INDEX IF NOT EXISTS idx_routing_correction
  ON routing_decisions(correction_id, created_at DESC);

CREATE TABLE IF NOT EXISTS memory_records (
  id TEXT PRIMARY KEY,
  correction_id TEXT,
  record_type TEXT NOT NULL CHECK (record_type IN ('fact_patch', 'behavior_rule', 'domain_note', 'correction')),
  subject TEXT NOT NULL,
  subject_key TEXT NOT NULL,
  relation TEXT NOT NULL,
  target TEXT NOT NULL,
  previous TEXT,
  scope TEXT NOT NULL DEFAULT 'single',
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'retired', 'superseded', 'draft')),
  priority INTEGER NOT NULL DEFAULT 50,
  confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
  source TEXT NOT NULL DEFAULT 'correction_request',
  evidence_ref TEXT,
  evidence_excerpt TEXT,
  valid_from TEXT,
  valid_until TEXT,
  supersedes_json TEXT NOT NULL DEFAULT '[]',
  risk_level TEXT NOT NULL DEFAULT 'low' CHECK (risk_level IN ('low', 'medium', 'high')),
  tags_json TEXT NOT NULL DEFAULT '[]',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (correction_id) REFERENCES correction_requests(id)
);

CREATE INDEX IF NOT EXISTS idx_memory_active_key
  ON memory_records(status, subject_key, relation, scope);

CREATE INDEX IF NOT EXISTS idx_memory_priority
  ON memory_records(status, priority DESC, confidence DESC, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_memory_type
  ON memory_records(record_type, status);

CREATE TABLE IF NOT EXISTS memory_lifecycle_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_id TEXT NOT NULL,
  active INTEGER NOT NULL CHECK (active IN (0, 1)),
  reason TEXT NOT NULL,
  evaluated_at TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'artifact_import',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(memory_id, evaluated_at, source),
  FOREIGN KEY (memory_id) REFERENCES memory_records(id)
);

CREATE INDEX IF NOT EXISTS idx_memory_lifecycle_events_lookup
  ON memory_lifecycle_events(memory_id, evaluated_at DESC);

CREATE TABLE IF NOT EXISTS aliases (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  subject_key TEXT NOT NULL,
  alias TEXT NOT NULL,
  alias_key TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'manual',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(subject_key, alias_key)
);

CREATE INDEX IF NOT EXISTS idx_alias_lookup
  ON aliases(alias_key);

CREATE TABLE IF NOT EXISTS prompt_patterns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_id TEXT NOT NULL,
  pattern TEXT NOT NULL,
  pattern_key TEXT NOT NULL,
  pattern_type TEXT NOT NULL DEFAULT 'exact' CHECK (pattern_type IN ('exact', 'phrase', 'regex')),
  priority INTEGER NOT NULL DEFAULT 50,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (memory_id) REFERENCES memory_records(id)
);

CREATE INDEX IF NOT EXISTS idx_prompt_pattern_lookup
  ON prompt_patterns(pattern_type, pattern_key);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
  memory_id UNINDEXED,
  subject,
  relation,
  target,
  previous,
  evidence_excerpt,
  aliases,
  prompt_patterns,
  tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS eval_cases (
  id TEXT PRIMARY KEY,
  memory_id TEXT,
  prompt TEXT NOT NULL,
  expected TEXT,
  forbidden TEXT,
  kind TEXT NOT NULL CHECK (kind IN ('reliability', 'generalization', 'locality', 'behavior')),
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (memory_id) REFERENCES memory_records(id)
);

CREATE TABLE IF NOT EXISTS eval_results (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  eval_case_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  output TEXT NOT NULL,
  passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
  score REAL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (eval_case_id) REFERENCES eval_cases(id)
);

CREATE TABLE IF NOT EXISTS retrieval_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  query_hash TEXT NOT NULL,
  query_preview TEXT NOT NULL,
  normalized_query TEXT NOT NULL,
  route TEXT NOT NULL CHECK (route IN ('exact', 'alias', 'pattern', 'fts', 'none')),
  matched_memory_id TEXT,
  score REAL,
  accepted INTEGER NOT NULL CHECK (accepted IN (0, 1)),
  rejection_reason TEXT,
  expires_at TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (matched_memory_id) REFERENCES memory_records(id)
);

CREATE INDEX IF NOT EXISTS idx_retrieval_logs_expiry
  ON retrieval_logs(expires_at);

CREATE TABLE IF NOT EXISTS training_clusters (
  id TEXT PRIMARY KEY,
  cluster_type TEXT NOT NULL CHECK (cluster_type IN ('fact_sft', 'behavior_sft', 'preference_ft', 'domain_sft')),
  key TEXT NOT NULL,
  size INTEGER NOT NULL DEFAULT 0,
  ready_for_training INTEGER NOT NULL DEFAULT 0 CHECK (ready_for_training IN (0, 1)),
  selection_query_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS training_examples (
  id TEXT PRIMARY KEY,
  cluster_id TEXT,
  memory_id TEXT,
  objective TEXT NOT NULL CHECK (objective IN ('sft', 'preference', 'kto')),
  prompt TEXT NOT NULL,
  target TEXT,
  chosen TEXT,
  rejected TEXT,
  weight REAL NOT NULL DEFAULT 1.0,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (cluster_id) REFERENCES training_clusters(id),
  FOREIGN KEY (memory_id) REFERENCES memory_records(id)
);

CREATE VIEW IF NOT EXISTS training_queue AS
SELECT
  id,
  cluster_id,
  memory_id,
  objective,
  prompt,
  target AS target_output,
  chosen,
  rejected,
  weight,
  metadata_json,
  created_at
FROM training_examples;

CREATE TABLE IF NOT EXISTS training_runs (
  id TEXT PRIMARY KEY,
  cluster_id TEXT,
  algorithm TEXT NOT NULL,
  base_model TEXT,
  adapter_path TEXT,
  data_snapshot_id TEXT,
  metrics_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'running', 'complete', 'failed', 'retired')),
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (cluster_id) REFERENCES training_clusters(id)
);

CREATE VIEW IF NOT EXISTS active_memory AS
SELECT *
FROM memory_records
WHERE status = 'active'
  AND (valid_from IS NULL OR valid_from <= CURRENT_TIMESTAMP)
  AND (valid_until IS NULL OR valid_until > CURRENT_TIMESTAMP);

CREATE VIEW IF NOT EXISTS active_memory_conflicts AS
SELECT
  subject_key,
  relation,
  scope,
  COUNT(*) AS active_count,
  COUNT(DISTINCT target) AS distinct_targets,
  GROUP_CONCAT(id) AS memory_ids,
  GROUP_CONCAT(target) AS targets
FROM active_memory
GROUP BY subject_key, relation, scope
HAVING COUNT(DISTINCT target) > 1;
