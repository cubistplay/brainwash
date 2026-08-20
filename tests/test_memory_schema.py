import sqlite3
import unittest
from pathlib import Path


class MemorySchemaTests(unittest.TestCase):
    def test_schema_loads_in_sqlite(self):
        sql = Path("brainwash/memory/schema.sql").read_text(encoding="utf-8")
        conn = sqlite3.connect(":memory:")
        conn.executescript(sql)
        table_count = conn.execute(
            "SELECT COUNT(1) FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchone()[0]
        self.assertGreaterEqual(table_count, 12)
        conn.execute(
            """
            INSERT INTO memory_records (
                id, record_type, subject, subject_key, relation, target
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("mem-1", "fact_patch", "Acme", "acme", "headquarters", "Seoul"),
        )
        rows = conn.execute("SELECT id FROM active_memory").fetchall()
        self.assertEqual(rows, [("mem-1",)])

    def test_retrieval_logs_store_hash_and_preview(self):
        sql = Path("brainwash/memory/schema.sql").read_text(encoding="utf-8")
        conn = sqlite3.connect(":memory:")
        conn.executescript(sql)
        conn.execute(
            """
            INSERT INTO retrieval_logs (
                query_hash, query_preview, normalized_query, route, accepted, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("sha256:abc", "Where is Acme...", "where is acme", "none", 0, "2026-08-01T00:00:00Z"),
        )
        row = conn.execute(
            "SELECT query_hash, query_preview, expires_at FROM retrieval_logs"
        ).fetchone()
        self.assertEqual(row, ("sha256:abc", "Where is Acme...", "2026-08-01T00:00:00Z"))


if __name__ == "__main__":
    unittest.main()
