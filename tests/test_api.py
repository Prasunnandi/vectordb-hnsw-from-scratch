from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.api import app  # noqa: E402


class TestVectorDBEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build_dir = ROOT_DIR / "build"
        cls.build_dir.mkdir(parents=True, exist_ok=True)
        exe_name = "vectordb_cli.exe" if os.name == "nt" else "vectordb_cli"
        cls.bin_path = cls.build_dir / exe_name
        if not cls.bin_path.exists():
            compile_cmd = [
                "g++",
                "-O2",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                f"-I{ROOT_DIR / 'include'}",
                str(ROOT_DIR / "src" / "pq.cpp"),
                str(ROOT_DIR / "src" / "mmap_store.cpp"),
                str(ROOT_DIR / "src" / "hnsw.cpp"),
                str(ROOT_DIR / "src" / "main.cpp"),
                "-o",
                str(cls.bin_path),
            ]
            subprocess.run(compile_cmd, check=True)

        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.index_path = Path(cls.tmp_dir.name) / "corpus_test.vdb"
        os.environ["VECTORDB_BIN"] = str(cls.bin_path)
        os.environ["VECTORDB_CORPUS"] = str(ROOT_DIR / "data" / "corpus_embeddings.csv")
        os.environ["VECTORDB_INDEX"] = str(cls.index_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    def test_01_corpus_fixture_schema_and_norms(self) -> None:
        csv_path = ROOT_DIR / "data" / "corpus_embeddings.csv"
        self.assertTrue(csv_path.exists())
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 98)
        clusters = {int(r["cluster"]) for r in rows}
        self.assertEqual(clusters, set(range(8)))
        for r in rows:
            vec = np.array([float(r[f"v{i}"]) for i in range(64)], dtype=np.float64)
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=4)

    def test_02_cli_benchmark_invariants(self) -> None:
        cmd = [
            str(self.bin_path),
            "--benchmark",
            "--corpus",
            str(ROOT_DIR / "data" / "corpus_embeddings.csv"),
            "--index",
            str(self.index_path),
            "--json",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        metrics = json.loads(res.stdout.strip())
        self.assertEqual(metrics["num_vectors"], 98)
        self.assertEqual(metrics["dim"], 64)
        self.assertEqual(metrics["pq_compression_ratio"], 32.0)
        self.assertGreaterEqual(metrics["exact_recall_at_10"], 0.98)
        self.assertGreaterEqual(metrics["pq8_rerank_recall_at_10"], 0.95)
        self.assertGreater(metrics["pq_sqnr_db"], 5.0)
        self.assertLess(metrics["pq_sqnr_db"], 60.0)
        self.assertGreater(metrics["pq_mse"], 0.0)
        self.assertTrue(self.index_path.exists())

    def test_03_fastapi_endpoints_with_live_mmap_worker(self) -> None:
        csv_path = ROOT_DIR / "data" / "corpus_embeddings.csv"
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        anchor_row = rows[0]
        query_vec = [float(anchor_row[f"v{i}"]) for i in range(64)]

        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            stats = client.get("/stats")
            self.assertEqual(stats.status_code, 200)
            s_data = stats.json()
            self.assertEqual(s_data["num_vectors"], 98)
            self.assertTrue(s_data["has_pq"])

            for mode in ("pq8", "fp32", "brute_force"):
                resp = client.post(
                    "/search",
                    json={"query": query_vec, "k": 5, "ef": 64, "rerank_factor": 4, "mode": mode},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(len(body["results"]), 5)
                self.assertEqual(body["results"][0]["id"], int(anchor_row["id"]))
                self.assertEqual(body["results"][0]["category"], anchor_row["category"])
                dists = [hit["distance"] for hit in body["results"]]
                self.assertEqual(dists, sorted(dists))

            bad = client.post("/search", json={"query": [0.1, 0.2], "k": 5, "mode": "pq8"})
            self.assertEqual(bad.status_code, 400)

            bench = client.get("/benchmark")
            self.assertEqual(bench.status_code, 200)
            self.assertGreaterEqual(bench.json()["exact_recall_at_10"], 0.98)


if __name__ == "__main__":
    unittest.main(verbosity=2)
