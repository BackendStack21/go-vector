# go-vector

Vector similarity library for Go. Pure Go `[]float32` vectors, six distance metrics, text embedding (random projections, OpenAI-compatible APIs, or local ONNX models), disk-backed persistence, and optional HNSW / int8 packages. The core `pkg/vector` package is zero-dependency — no CGo, no BLAS, no third-party imports. Sibling packages add local neural embeddings (`pkg/onnx`), approximate search (`pkg/hnsw`), and quantization (`pkg/quantize`).

## Install

```bash
go get github.com/BackendStack21/go-vector
```

## Quick Start

```go
package main

import (
    "fmt"
    "github.com/BackendStack21/go-vector/pkg/vector"
)

func main() {
    store := vector.NewStore(vector.CosineDistance)

    store.Add("cat", vector.Vector{1.0, 0.8, 0.1})
    store.Add("dog", vector.Vector{0.9, 0.7, 0.1})
    store.Add("car", vector.Vector{0.1, 0.0, 0.9})

    query := vector.Vector{1.0, 0.9, 0.1}
    results := store.Search(query, 2)

    for _, r := range results {
        fmt.Printf("%s: %.4f\n", r.ID, r.Distance)
    }
    // cat: 0.0005
    // dog: 0.0026
}
```

## Text Embedding

```go
// Fit a random projection embedder on your corpus
rp := vector.NewRandomProjections(256)
rp.Fit([]string{
    "machine learning is fascinating",
    "deep neural networks transform AI",
    "the weather today is sunny",
})

// Embed text into a 256-dim vector
v, _ := rp.Embed("learning about machine intelligence")
// v is a normalized Vector suitable for cosine similarity search

// Use with the store
store := vector.NewStore(vector.CosineDistance)
store.Add("doc1", v)
store.Search(rp.MustEmbed("AI and learning"), 5)
```

The `Embedder` interface lets you swap backends. The built-in `RandomProjections` is zero-dependency and deterministic.

### Real Embeddings (OpenAI, Ollama, and friends)

`HTTPEmbedder` connects to any service speaking the OpenAI-compatible embeddings protocol — OpenAI, Ollama, LM Studio, Voyage AI, llama.cpp server, vLLM — using only `net/http`, so the library stays dependency-free.

```go
// OpenAI
e := vector.NewHTTPEmbedder("https://api.openai.com/v1", "text-embedding-3-small", 1536,
    vector.WithAPIKey(os.Getenv("OPENAI_API_KEY")))

// Ollama (local, free) — pass 0 to infer dims from the first response
e := vector.NewHTTPEmbedder("http://localhost:11434/v1", "nomic-embed-text", 0)

// Index a corpus in one round-trip, then search semantically
docs := []string{"cats are great pets", "the stock market rallied", "dogs are loyal companions"}
vecs, err := e.EmbedBatch(docs)
if err != nil { /* handle network/API errors */ }

store := vector.NewStore(vector.CosineDistance)
for i, doc := range docs {
    store.Add(doc, vecs[i])
}

q, _ := e.Embed("animals that live with people")
results := store.Search(q, 2) // → the cat and dog docs
```

Options: `WithAPIKey` (Bearer auth), `WithHeader` (e.g. Azure's `api-key`), `WithHTTPClient` (custom timeout/proxy; default 30s), `WithNormalize` (L2-normalize responses — useful with `DotProductSimilarity` on backends that don't normalize, such as Ollama), `WithRetry` (429/5xx only; default 0), `WithMaxBatch`, `WithUserAgent`, `WithMaxResponseBytes` (default 64 MiB), `WithEndpointPath` (Azure-style paths). Context-aware variants `EmbedContext` / `EmbedBatchContext` support cancellation and deadlines.

### Local Neural Embeddings (ONNX)

The `pkg/onnx` package runs transformer embedding models fully in-process via ONNX Runtime — no server, no API key, deterministic output. It lives in a separate package so the core `pkg/vector` stays pure Go: importing `pkg/onnx` is what pulls in the ONNX Runtime binding (CGo).

Setup: install the ONNX Runtime shared library (`brew install onnxruntime` on macOS, or download from the [onnxruntime releases](https://github.com/microsoft/onnxruntime/releases)), then download a model — e.g. [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): `onnx/model.onnx` and `vocab.txt`.

```go
import "github.com/BackendStack21/go-vector/pkg/onnx"

e, err := onnx.New("model.onnx", "vocab.txt")
if err != nil { ... }
defer e.Close()

vecs, _ := e.EmbedBatch([]string{
    "cats are wonderful pets",
    "the federal reserve raised interest rates",
}) // 384-dim, L2-normalized, real semantics

store := vector.NewStore(vector.CosineDistance)
store.Add("doc0", vecs[0])
store.Add("doc1", vecs[1])

q, _ := e.Embed("animals that people keep at home")
store.Search(q, 1) // → doc0
```

Any BERT-style export works (inputs `input_ids`/`attention_mask`/`token_type_ids`; output `last_hidden_state` mean-pooled automatically, or a pre-pooled `sentence_embedding`). Tokenization is a pure-Go BERT WordPiece implementation — no Python, no Rust tokenizer. Options: `WithLibraryPath` (ONNX Runtime location; also honors `ONNXRUNTIME_SHARED_LIBRARY_PATH`), `WithMaxLength` (default 256), `WithCasedVocab`, `WithIntraOpThreads` / `WithInterOpThreads`, `WithOutputName`, `WithMeanPoolExcludeSpecials` (opt-in), `WithCUDA` / `WithCoreML` (need the matching ONNX Runtime). `EmbedContext` / `EmbedBatchContext` take a deadline.

Try it end to end — downloads the model, embeds a corpus, and answers semantic queries (see `cmd/onnx-demo/`):

```bash
make model && make demo-onnx
```

## Persistence

### Store Persistence

```go
// Compact GVEC binary (fast, zero-reflection, 3 encoding modes)
store.SaveBinaryAtomic("/data/vectors.gvec", vector.BinaryRaw)         // lossless, ~7x faster than gob
store.SaveBinaryAtomic("/data/vectors.gvec", vector.BinaryByteShuffle) // 100% bit-exact lossless, byte-plane + flate
store.SaveBinaryAtomic("/data/vectors.gvec", vector.BinaryFloat16)     // 2 B/dim IEEE-754 float16 (~2.9x smaller than gob)

restored := vector.NewStore(vector.CosineDistance)
restored.LoadBinary("/data/vectors.gvec")

// Save to disk (gob — v1.3 compatible binary)
store.Save("/data/vectors.db")
store.SaveAtomic("/data/vectors.db") // temp + fsync + rename
store.SaveJSON("/data/vectors.json") // human-readable alternative

// Streaming (io.Writer / io.Reader)
store.WriteBinaryTo(w, vector.BinaryByteShuffle)
store.ReadBinaryFrom(r)
store.WriteTo(w)
store.ReadFrom(r)
store.WriteJSONTo(w)
store.ReadJSONFrom(r)

// Full roundtrip — metric, vectors, IDs, and optional metadata preserved
```

GVEC binary decoding uses bounded chunked reads so crafted headers cannot trigger upfront OOM allocations, validates metrics/flags/bounds, and leaves the store unchanged on error. `Load` / `ReadFrom` / `ReadJSONFrom` also reject structurally invalid files. v1.3 gob/JSON files still load.

### Embedder Persistence

```go
// Fit an embedder on your corpus
rp := vector.NewRandomProjections(256)
rp.Fit([]string{
    "machine learning is fascinating",
    "deep neural networks transform AI",
    "the weather today is sunny",
})

// Save the embedder state — vocab, projection matrix, dimensions
if err := rp.SaveEmbedder("/data/embedder.gob"); err != nil {
    log.Fatal(err)
}

// Later — load without refitting
restored, err := vector.LoadEmbedder("/data/embedder.gob")
if err != nil {
    log.Fatal(err)
}

// Embeddings are deterministic — same text, same vector
v, _ := restored.Embed("machine learning")
```

`SaveEmbedder` preserves the vocabulary, projection matrix, output dimension, and scaling factor. `LoadEmbedder` reconstructs a ready-to-use `*RandomProjections` that produces identical vectors to the original.

## API

### Vector Type

`Vector` is `[]float32` — no struct wrapper, fully compatible with any `[]float32` data.

### Core Operations

- `Dims(v Vector) int` — dimensionality
- `Dot(a, b Vector) float32` — dot product (0 if lengths differ)
- `Norm(v Vector) float32` — L2 norm
- `Normalize(v Vector) Vector` — unit vector (nil for zero vector)
- `Add(a, b Vector) Vector` — element-wise sum (nil if lengths differ)
- `Sub(a, b Vector) Vector` — element-wise difference (nil if lengths differ)
- `Scale(v Vector, s float32) Vector` — scalar multiplication
- `AddIn` / `SubIn` / `ScaleIn` / `NormalizeIn` — in-place variants that reuse `dst`
- `Equal(a, b Vector) bool` — approximate equality (ε = 1e-6)
- `EqualEps(a, b Vector, eps float32) bool` — custom epsilon
- `Clone(v Vector) Vector` — deep copy

### Distance Metrics

```go
vector.CosineDistance       // 1 − cos(θ)  → [0, 2],   lower = more similar
vector.EuclideanDistance    // L2 distance  → [0, ∞),  lower = more similar
vector.ManhattanDistance    // L1 distance  → [0, ∞),  lower = more similar
vector.DotProductSimilarity // dot product  → (−∞, ∞), higher = more similar
vector.ChebyshevDistance    // L∞ / max-norm → [0, ∞), lower = more similar
vector.HammingDistance      // differing dims → [0, d], lower = more similar
```

Direct functions: `Cosine`, `CosineDist`, `Euclidean`, `Manhattan`, `Chebyshev`, `Hamming`, `Distance`, `Hybrid`.

### Vector Store

```go
store := vector.NewStore(vector.CosineDistance)

store.Add(id, v)           // insert (clones input; duplicates allowed)
store.AddUnique(id, v)     // insert only if id is new
store.Upsert(id, v)        // replace first match, or add
store.Search(query, k)     // top-k nearest neighbors (clones vectors)
store.SearchIDs(query, k)  // top-k without cloning vectors
store.SearchOpts(q, k, opts...) // filters, threshold, parallel, skip clones
store.SearchBatch(qs, k)   // many queries
store.SearchRadius(q, r)   // all hits within radius
store.Get(id)              // lookup by id (clone, first match)
store.Has(id) / IDs() / Dims() / Metric() / Clear()
store.SetMeta(id, m) / Meta(id)
store.Remove(id)           // remove first match
store.Len()                // count
store.Save / Load / SaveJSON / LoadJSON / SaveAtomic
store.SaveBinary / SaveBinaryAtomic / LoadBinary
store.WriteTo / ReadFrom / WriteJSONTo / ReadJSONFrom / WriteBinaryTo / ReadBinaryFrom
```

Search options: `WithoutVectors()`, `WithPredicate(fn)`, `WithMetaEqual(key, value)`, `WithMaxDistance(d)`, `WithParallel(minN)`. `Rerank(query, hits, metric, k)` exact-rescores a candidate list. `Hybrid(vectorScore, lexicalScore, alpha)` blends two scores.

`NewLockedStore` is a mutex-wrapped `Store` (the core `Store` stays unlocked). Approximate search lives in `pkg/hnsw`; int8 quantization in `pkg/quantize`.

### Text Embedding

```go
type Embedder interface {
    Embed(text string) (Vector, error)
    Dims() int
}

type BatchEmbedder interface {
    Embedder
    EmbedBatch(texts []string) ([]Vector, error)
}

// MustEmbed(e, text) panics on error — used by the README one-liner.
```

**Built-in: `RandomProjections`**

Johnson-Lindenstrauss sparse random projection (Achlioptas 2003). Projects tokenized text into a fixed-size normalized vector. Deterministic (fixed seed), zero dependencies, ~10µs per embed.

- `NewRandomProjections(outputDim int)` — create embedder (seed 42, unigrams, min token length 2)
- `NewRandomProjectionsOpts(dim, opts...)` — same defaults plus `WithSeed`, `WithNGrams`, `WithHashingTrick`, `WithTFIDF`, `WithMinTokenLen`
- `Fit(corpus []string)` — build vocabulary and projection matrix
- `FitMore(corpus []string)` — add tokens without rewriting existing projection rows
- `Embed(text string) (Vector, error)` — embed text (L2-normalized output)
- `MustEmbed` / `EmbedBatch` — panic-on-error helper and batch loop
- `VocabSize() int` — number of unique tokens in vocabulary
- `Dims() int` — output dimensionality
- `SaveEmbedder` / `LoadEmbedder` / `WriteTo` / `ReadEmbedder` — persist embedder state

**Built-in: `HTTPEmbedder`**

Adapter for any OpenAI-compatible embeddings API (OpenAI, Ollama, LM Studio, Voyage AI, vLLM). stdlib `net/http` only — no SDK dependency.

- `NewHTTPEmbedder(baseURL, model string, dims int, opts ...HTTPEmbedderOption)` — create embedder; `dims = 0` infers from the first response
- `Embed(text string) (Vector, error)` / `EmbedContext(ctx, text)` — embed one text
- `EmbedBatch(texts []string) ([]Vector, error)` / `EmbedBatchContext(ctx, texts)` — embed many texts in one API call
- `Dims() int` — declared or inferred dimensionality (0 until known)
- Options: `WithAPIKey`, `WithHeader`, `WithHTTPClient`, `WithNormalize`, `WithRetry`, `WithMaxBatch`, `WithUserAgent`, `WithMaxResponseBytes`, `WithEndpointPath`

## Performance

Benchmarks on Apple M2 Pro (pure Go, zero dependencies).

```
# Vector ops & distances (1536d)
BenchmarkDot-10                             477 ns/op      0 B/op     0 allocs/op
BenchmarkNorm-10                            322 ns/op      0 B/op     0 allocs/op
BenchmarkCosine-10                          522 ns/op      0 B/op     0 allocs/op
BenchmarkEuclidean-10                       498 ns/op      0 B/op     0 allocs/op
BenchmarkManhattan-10                       594 ns/op      0 B/op     0 allocs/op
BenchmarkChebyshev-10                       794 ns/op      0 B/op     0 allocs/op

# Exact & Approximate Search
BenchmarkSearchCosine-10 (1K × 768d)        145 µs/op     31 KB/op   16 allocs/op
BenchmarkSearchEuclidean-10 (1K × 768d)     148 µs/op     31 KB/op   17 allocs/op
BenchmarkSearchIDs10000-10 (10K × 1536d)   4.22 ms/op    968 B/op     6 allocs/op
BenchmarkInt8StoreSearch1000 (1K × 1536d)   553 µs/op    488 B/op     5 allocs/op
BenchmarkRotatedStore1bit (1K × 1536d)      233 µs/op    258 KB RAM
BenchmarkRotatedStore2bit (1K × 1536d)      407 µs/op    508 KB RAM
BenchmarkRotatedStore4bit (1K × 1536d)      849 µs/op   1008 KB RAM
BenchmarkHNSWSearch1000 (1K × 128d)          55 µs/op    7.6 KB/op    8 allocs/op

# Store Encoding (1,000 × 768d)
Gob (v1.3 compat)                  4,413 KB   encode  6.53 ms   decode  8.96 ms
GVEC BinaryRaw (lossless)          3,007 KB   encode  0.91 ms   decode  1.99 ms
GVEC BinaryByteShuffle (lossless)  2,578 KB   encode 12.60 ms   decode 20.90 ms
GVEC BinaryFloat16 (2 B/dim)       1,507 KB   encode  4.97 ms   decode  3.03 ms
```

Distance functions are **zero-allocation** with 8-way unrolling and bounds-check elimination. Exact `Store` search uses 4-row register blocking and cached inverse norms.

## Security

| Property | Status |
|----------|--------|
| Attack surface | 🟢 Minimal — pure float32 math, no CGo, no syscalls, no I/O |
| Panics | 🟢 None — all edge cases return zero/nil |
| Memory safety | 🟢 All outputs cloned, no shared backing arrays |
| Persistence safety | 🟡 `Load` replaces all data; use `SaveAtomic` for temp+rename. Corrupt files are rejected |
| Float overflow | 🟡 Documented — `MaxSafeDims = 1M`; normalize large-magnitude vectors |
| Thread safety | 🟡 `Store` is read-safe but not write-safe — use `LockedStore` or an external mutex |

## Approximate search (`pkg/hnsw`)

`Store` stays exact brute-force. For larger collections, `pkg/hnsw` is a pure-Go HNSW graph over the same `vector.Vector` values (stdlib + `pkg/vector` only).

```go
import "github.com/BackendStack21/go-vector/pkg/hnsw"

idx := hnsw.New(384, vector.CosineDistance, hnsw.WithM(16), hnsw.WithEfSearch(64))
idx.Add("doc", vec)
hits := idx.Search(query, 10)
recall := idx.RecallAgainst(exactStore, queries, 10)
idx.Save("/data/graph.gob")
```

Use `Store` up to ~100K vectors; switch to `hnsw.Index` beyond that and optionally `vector.Rerank` the candidates with exact scores. Graph files are a separate gob format — they are not mixed into `storeData`. Malformed graphs are rejected on `Load`.

## Quantization (`pkg/quantize`)

Quantized stores are sibling types so float32 `Store` search never quietly loses precision.

### Hadamard-Rotated Quantization (1, 2, 3, or 4 bits)

`RotatedQuantizer` and `RotatedStore` apply a deterministic Fast Walsh-Hadamard rotation (spreading outlier coordinates into near-Gaussian N(0, ||v||²/P) coordinates with zero training) followed by optimal Gaussian Lloyd-Max quantization and L1-LUT asymmetric distance scoring:

```go
import "github.com/BackendStack21/go-vector/pkg/quantize"

// 4-bit (8x smaller on pow2 dims, ~99% recall@10); also supports 1, 2, 3 bits
rs, err := quantize.NewRotatedStore(1536, 4, vector.CosineDistance)
rs.Add("doc", vec)
hits := rs.SearchIDs(query, 10)
rs.Save("/data/rotated.gvqt")
```

### Scalar Int8 Quantization

```go
q, scale := quantize.ToInt8(vec)
vecApprox := quantize.FromInt8(q, scale)

qs := quantize.NewInt8Store(vector.CosineDistance)
qs.Add("doc", vec)
qs.SearchIDs(query, 10) // direct asymmetric int8 scoring, no store rebuild
```

## CLI

`cmd/go-vector` keeps `demo`, `embed`, and `persist`, and adds:

```bash
go-vector index -in docs.jsonl -out store.gob -dim 64
go-vector query -store store.gob -vector 1.0,0.8,0.1 -k 10
go-vector bench -n 10000 -d 1536 -k 10
```

JSONL rows are `{id,text}` (embedded with Random Projections) or `{id,vector}`. Scanner errors are reported; lines may be up to 16 MiB.

## Compatibility

Existing v1.3 callers keep compiling. The contract:

- Do not change the signature or documented semantics of existing exported APIs
- `Vector` stays `[]float32`; `pkg/vector` imports stdlib only
- `Add` still allows duplicate IDs; `Get` / `Remove` / `Has` act on the first match
- `Search` still clones vectors; `SearchIDs` / `WithoutVectors()` skip the copy
- RandomProjections default seed stays **42**; tokenizer defaults stay unigrams, min length 2
- `Embedder` does not gain methods — batching is `BatchEmbedder`
- New metrics are appended after `DotProductSimilarity`
- v1.3 gob/JSON fixtures in `pkg/vector/testdata/compat/` still load

## Design

- **Zero dependencies** — `pkg/vector` imports stdlib only; CGo and ANN live in siblings
- **Type alias** — `Vector` is `[]float32`, interoperable with any `[]float32` data
- **Packed exact search** — uniform-length stores use a row-major backing array and cached norms
- **Brute-force by default** — O(n·d) per query; `pkg/hnsw` when n outgrows exact scan
- **Clone safety** — `Get()`, `Search()`, and `Add()` all clone
- **Graceful degradation** — mismatched lengths return zero/nil, never panic
- **Deterministic embeddings** — fixed seed (42) for reproducible results

## License

MIT
