import math
import sqlite3
import unittest

import cluster_analysis
import db as archive_db
import embeddings


def _vec_norm(vec) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in vec))


def _make_memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    archive_db.init_db(conn)
    # Add pipeline columns used by embeddings.py & cluster_analysis.py
    existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(tweets)").fetchall()}
    if "embeddable" not in existing_cols:
        conn.execute("ALTER TABLE tweets ADD COLUMN embeddable INTEGER DEFAULT 1")
    if "is_link_only" not in existing_cols:
        conn.execute("ALTER TABLE tweets ADD COLUMN is_link_only INTEGER DEFAULT 0")
    conn.commit()
    return conn


class TestEmbeddingsAndClusters(unittest.TestCase):
    def setUp(self):
        self.db = _make_memory_db()

        # Insert 3 tweets:
        # t1: multi-component tweet (4 components: text, transcript, quoted, summary), all along +x
        # t2: single-component tweet (text only), along +y
        # t3: link-only tweet (should be excluded from cluster loading)
        self.db.executemany(
            "INSERT INTO tweets (id, text, embeddable, is_link_only) VALUES (?, ?, ?, ?)",
            [
                ("t1", "Multi-component tweet about agency", 1, 0),
                ("t2", "Single-component tweet about agency", 1, 0),
                ("t3", "https://example.com", 1, 1),
            ],
        )

        self.db.execute("INSERT INTO concepts (id, name) VALUES (1, 'agency')")
        self.db.executemany(
            "INSERT INTO tweet_concepts (tweet_id, concept_id) VALUES (?, ?)",
            [("t1", 1), ("t2", 1)],
        )

        # Insert 4 components for t1, 1 component for t2, 1 for t3
        self.db.executemany(
            "INSERT INTO embeddings (tweet_id, component, vector, model) VALUES (?, ?, ?, ?)",
            [
                ("t1", "text", embeddings.vector_to_blob([1.0, 0.0, 0.0]), "test-model"),
                ("t1", "transcript", embeddings.vector_to_blob([1.0, 0.0, 0.0]), "test-model"),
                ("t1", "quoted", embeddings.vector_to_blob([1.0, 0.0, 0.0]), "test-model"),
                ("t1", "summary", embeddings.vector_to_blob([1.0, 0.0, 0.0]), "test-model"),
                ("t2", "text", embeddings.vector_to_blob([0.0, 1.0, 0.0]), "test-model"),
                ("t3", "text", embeddings.vector_to_blob([0.0, 0.0, 1.0]), "test-model"),
            ],
        )
        self.db.commit()

    def tearDown(self):
        self.db.close()

    def test_load_embeddings_deduplicates_by_default_text_component(self):
        data = cluster_analysis.load_embeddings_with_concepts(self.db)
        ids = [d["id"] for d in data]
        # Each embeddable non-link-only tweet appears strictly once
        self.assertEqual(ids, ["t1", "t2"])
        self.assertEqual(len(ids), len(set(ids)))

        by_id = {d["id"]: d for d in data}
        self.assertEqual(by_id["t1"]["concepts"], ["agency"])
        self.assertAlmostEqual(_vec_norm(by_id["t1"]["vector"]), 1.0, places=5)
        self.assertAlmostEqual(float(by_id["t1"]["vector"][0]), 1.0, places=5)
        self.assertAlmostEqual(float(by_id["t2"]["vector"][1]), 1.0, places=5)

    def test_load_embeddings_pool_mode_pools_components_and_normalizes(self):
        # Change t1's quoted component to point along +z so pooled vector != text-only vector
        self.db.execute(
            "UPDATE embeddings SET vector = ? WHERE tweet_id = 't1' AND component = 'quoted'",
            (embeddings.vector_to_blob([0.0, 0.0, 1.0]),),
        )
        self.db.commit()

        data = cluster_analysis.load_embeddings_with_concepts(self.db, component="pool")
        ids = [d["id"] for d in data]
        self.assertEqual(ids, ["t1", "t2"])

        by_id = {d["id"]: d for d in data}
        v1 = [float(x) for x in by_id["t1"]["vector"]]
        # Mean of [1,0,0]*3 + [0,0,1] = [0.75, 0, 0.25], normalized -> [3/sqrt(10), 0, 1/sqrt(10)]
        self.assertAlmostEqual(_vec_norm(v1), 1.0, places=5)
        self.assertAlmostEqual(v1[0], 3.0 / math.sqrt(10.0), places=5)
        self.assertAlmostEqual(v1[1], 0.0, places=5)
        self.assertAlmostEqual(v1[2], 1.0 / math.sqrt(10.0), places=5)

    def test_store_clusters_writes_unique_rows_without_collision(self):
        data = cluster_analysis.load_embeddings_with_concepts(self.db)
        labels = [0, 0]
        cluster_analysis.store_clusters(self.db, data, labels)

        rows = self.db.execute(
            "SELECT tweet_id, cluster_id FROM tweet_clusters ORDER BY tweet_id"
        ).fetchall()
        self.assertEqual([(r["tweet_id"], r["cluster_id"]) for r in rows], [("t1", 0), ("t2", 0)])

        meta = self.db.execute(
            "SELECT cluster_id, size FROM cluster_meta WHERE cluster_id = 0"
        ).fetchone()
        self.assertEqual(meta["size"], 2)

    def test_compute_concept_centroids_pools_per_tweet_equally_and_unit_normalizes(self):
        embeddings.compute_concept_centroids(self.db)

        row = self.db.execute(
            "SELECT vector FROM concept_embeddings WHERE concept_id = 1"
        ).fetchone()
        self.assertIsNotNone(row)

        centroid = [float(x) for x in embeddings.blob_to_vector(row["vector"])]

        # Must be unit-norm (L2 == 1.0)
        self.assertAlmostEqual(_vec_norm(centroid), 1.0, places=5)

        # Equal per-tweet weighting: t1 (4 components along +x) and t2 (1 component along +y)
        # must yield [1/sqrt(2), 1/sqrt(2), 0], NOT [4/sqrt(17), 1/sqrt(17), 0]!
        expected = 1.0 / math.sqrt(2.0)
        self.assertAlmostEqual(centroid[0], expected, places=5)
        self.assertAlmostEqual(centroid[1], expected, places=5)
        self.assertAlmostEqual(centroid[2], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
