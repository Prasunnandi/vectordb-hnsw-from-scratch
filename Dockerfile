FROM gcc:13-bookworm AS builder

WORKDIR /build
COPY CMakeLists.txt ./
COPY include/ ./include/
COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/

RUN mkdir -p build && \
    g++ -O3 -std=c++20 -Wall -Wextra -Iinclude \
        src/pq.cpp src/mmap_store.cpp src/hnsw.cpp src/main.cpp \
        -o build/vectordb_cli && \
    g++ -O2 -std=c++20 -Wall -Wextra -Iinclude \
        src/pq.cpp src/mmap_store.cpp src/hnsw.cpp tests/test_engine.cpp \
        -o build/test_engine && \
    ./build/test_engine

FROM python:3.13-slim-bookworm

WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.136.3 uvicorn[standard]==0.40.0 pydantic==2.13.5 numpy==2.4.6

COPY --from=builder /build/build/vectordb_cli /app/build/vectordb_cli
COPY data/ /app/data/
COPY src/api.py /app/src/api.py

ENV VECTORDB_BIN=/app/build/vectordb_cli
ENV VECTORDB_CORPUS=/app/data/corpus_embeddings.csv
ENV VECTORDB_INDEX=/tmp/corpus.vdb

EXPOSE 8080
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080"]
