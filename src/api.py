from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent


def _resolve_binary() -> Path:
    env_bin = os.environ.get("VECTORDB_BIN")
    if env_bin:
        return Path(env_bin)
    exe_name = "vectordb_cli.exe" if os.name == "nt" else "vectordb_cli"
    candidate = ROOT_DIR / "build" / exe_name
    return candidate


def _resolve_corpus() -> Path:
    return Path(os.environ.get("VECTORDB_CORPUS", str(ROOT_DIR / "data" / "corpus_embeddings.csv")))


def _resolve_index() -> Path:
    return Path(os.environ.get("VECTORDB_INDEX", str(ROOT_DIR / "build" / "corpus.vdb")))


class SearchRequest(BaseModel):
    query: List[float] = Field(..., min_length=1, description="Dense query embedding vector")
    k: int = Field(5, ge=1, le=100, description="Number of nearest neighbors to return")
    ef: int = Field(64, ge=1, le=1024, description="HNSW search beam width")
    rerank_factor: int = Field(4, ge=1, le=32, description="PQ8 over-fetch factor before FP32 rescore")
    mode: Literal["pq8", "fp32", "brute_force"] = Field("pq8", description="Search execution mode")


class SearchHit(BaseModel):
    id: int
    distance: float
    category: Optional[str] = None
    title: Optional[str] = None


class SearchResponse(BaseModel):
    mode: str
    latency_us: float
    results: List[SearchHit]


class CorpusMetadata(BaseModel):
    id: int
    cluster: int
    category: str
    title: str


class EngineBridge:
    """Thread-safe bridge to a persistent C++20 mmap HNSW + PQ8 worker process."""

    def __init__(self, binary_path: Path, corpus_path: Path, index_path: Path) -> None:
        self.binary_path = binary_path
        self.corpus_path = corpus_path
        self.index_path = index_path
        self.metadata: Dict[int, CorpusMetadata] = {}
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        if not self.binary_path.exists():
            raise RuntimeError(f"Compiled C++ engine binary not found at {self.binary_path}")

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._load_metadata()

        if not self.index_path.exists():
            build_cmd = [
                str(self.binary_path),
                "--build",
                "--corpus",
                str(self.corpus_path),
                "--index",
                str(self.index_path),
                "--json",
            ]
            res = subprocess.run(build_cmd, capture_output=True, text=True, check=True)
            payload = json.loads(res.stdout.strip())
            if not payload.get("ok"):
                raise RuntimeError(f"Failed to build VDB index: {res.stdout}")

        self._proc = subprocess.Popen(
            [str(self.binary_path), "--serve-stdio", "--index", str(self.index_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def stop(self) -> None:
        with self._lock:
            if self._proc is not None:
                if self._proc.poll() is None:
                    try:
                        assert self._proc.stdin is not None
                        self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                        self._proc.stdin.flush()
                        self._proc.wait(timeout=2)
                    except Exception:
                        self._proc.kill()
                        self._proc.wait(timeout=2)
                for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
            self._proc = None

    def _load_metadata(self) -> None:
        self.metadata.clear()
        with self.corpus_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                doc_id = int(row["id"])
                self.metadata[doc_id] = CorpusMetadata(
                    id=doc_id,
                    cluster=int(row["cluster"]),
                    category=row["category"],
                    title=row["title"],
                )

    def request(self, payload: dict) -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                raise RuntimeError("C++ engine worker is not running")
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"C++ worker EOF: {stderr_out}")
            return json.loads(line)


_bridge: Optional[EngineBridge] = None


def get_bridge() -> EngineBridge:
    if _bridge is None:
        raise HTTPException(status_code=503, detail="Vector engine not initialized")
    return _bridge


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _bridge
    bridge = EngineBridge(_resolve_binary(), _resolve_corpus(), _resolve_index())
    bridge.start()
    _bridge = bridge
    try:
        yield
    finally:
        bridge.stop()
        _bridge = None


app = FastAPI(
    title="VectorDB HNSW + PQ8 Engine API",
    version="1.0.0",
    description="Disk-backed C++20 SIMD HNSW + Product Quantization Vector Search API",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    bridge = get_bridge()
    stats = bridge.request({"cmd": "stats"})
    return {"status": "ok", "engine": stats}


@app.get("/stats")
def stats() -> dict:
    bridge = get_bridge()
    res = bridge.request({"cmd": "stats"})
    if not res.get("ok"):
        raise HTTPException(status_code=500, detail=res.get("error", "stats failed"))
    return res


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    bridge = get_bridge()
    res = bridge.request(
        {
            "cmd": "search",
            "mode": req.mode,
            "k": req.k,
            "ef": req.ef,
            "rerank": req.rerank_factor,
            "query": req.query,
        }
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "search failed"))

    hits: List[SearchHit] = []
    for item in res["results"]:
        doc_id = int(item["id"])
        meta = bridge.metadata.get(doc_id)
        hits.append(
            SearchHit(
                id=doc_id,
                distance=float(item["distance"]),
                category=meta.category if meta else None,
                title=meta.title if meta else None,
            )
        )
    return SearchResponse(mode=req.mode, latency_us=float(res["latency_us"]), results=hits)


@app.get("/benchmark")
def benchmark() -> dict:
    bridge = get_bridge()
    with tempfile.TemporaryDirectory() as tmpdir:
        bench_index = Path(tmpdir) / "benchmark.vdb"
        cmd = [
            str(bridge.binary_path),
            "--benchmark",
            "--corpus",
            str(bridge.corpus_path),
            "--index",
            str(bench_index),
            "--json",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(res.stdout.strip())
