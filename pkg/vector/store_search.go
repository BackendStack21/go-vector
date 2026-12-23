package vector

import (
	"math"
	"runtime"
	"sort"
	"sync"
)

// SearchOption configures SearchOpts.
type SearchOption func(*searchConfig)

type searchConfig struct {
	noVectors  bool
	pred       func(id string) bool
	metaKey    string
	metaVal    string
	hasMeta    bool
	maxDist    float32
	hasMaxDist bool
	parallel   int
}

// WithoutVectors leaves SearchResult.Vector nil (no clone).
func WithoutVectors() SearchOption {
	return func(c *searchConfig) { c.noVectors = true }
}

// WithPredicate keeps only ids for which fn returns true.
func WithPredicate(fn func(id string) bool) SearchOption {
	return func(c *searchConfig) { c.pred = fn }
}

// WithMetaEqual keeps only ids whose first-match metadata has key=value.
func WithMetaEqual(key, value string) SearchOption {
	return func(c *searchConfig) {
		c.metaKey = key
		c.metaVal = value
		c.hasMeta = true
	}
}

// WithMaxDistance keeps scores that beat d: score <= d for distances,
// score >= d for DotProductSimilarity.
func WithMaxDistance(d float32) SearchOption {
	return func(c *searchConfig) {
		c.maxDist = d
		c.hasMaxDist = true
	}
}

// WithParallel scores in parallel when Len() >= minN. minN <= 0 disables.
// Off by default. Results are deterministic (ties break by lower index).
func WithParallel(minN int) SearchOption {
	return func(c *searchConfig) { c.parallel = minN }
}

// Search returns the k nearest neighbors to the query vector.
// If k > Len(), all vectors are returned.
// If k <= 0, returns nil.
func (s *Store) Search(query Vector, k int) []SearchResult {
	return s.SearchOpts(query, k)
}

// SearchIDs is Search without cloning vectors.
func (s *Store) SearchIDs(query Vector, k int) []SearchHit {
	hits := s.search(query, k, searchConfig{noVectors: true})
	if hits == nil {
		return nil
	}
	out := make([]SearchHit, len(hits))
	for i, h := range hits {
		out[i] = SearchHit{ID: h.ID, Distance: h.Distance}
	}
	return out
}

// SearchOpts is Search with optional filters and result-shape controls.
// Search(query, k) is equivalent to SearchOpts(query, k).
func (s *Store) SearchOpts(query Vector, k int, opts ...SearchOption) []SearchResult {
	var cfg searchConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return s.search(query, k, cfg)
}

// SearchBatch runs Search for each query. A nil query still produces a
// (possibly empty) result slice so input and output lengths match.
func (s *Store) SearchBatch(queries []Vector, k int) [][]SearchResult {
	if queries == nil {
		return nil
	}
	out := make([][]SearchResult, len(queries))
	for i, q := range queries {
		out[i] = s.Search(q, k)
	}
	return out
}

// SearchRadius returns every stored vector whose score beats radius,
// sorted best-first. Unbounded — prefer SearchOpts with WithMaxDistance
// and a k cap when n is large.
func (s *Store) SearchRadius(query Vector, radius float32) []SearchResult {
	n := len(s.vectors)
	if n == 0 {
		return nil
	}
	return s.search(query, n, searchConfig{hasMaxDist: true, maxDist: radius})
}

// Rerank recomputes distances for hits that carry a Vector and returns
// the top k under metric, sorted best-first. Hits with a nil Vector are
// dropped. If k <= 0, returns nil.
func Rerank(query Vector, hits []SearchResult, metric Metric, k int) []SearchResult {
	if k <= 0 || len(hits) == 0 {
		return nil
	}
	type item struct {
		h     SearchResult
		score float32
	}
	kept := make([]item, 0, len(hits))
	for _, h := range hits {
		if h.Vector == nil {
			continue
		}
		kept = append(kept, item{h: h, score: Distance(query, h.Vector, metric)})
	}
	if len(kept) == 0 {
		return nil
	}
	asc := metric.Ascending()
	sort.SliceStable(kept, func(i, j int) bool {
		if kept[i].score != kept[j].score {
			if asc {
				return kept[i].score < kept[j].score
			}
			return kept[i].score > kept[j].score
		}
		return i < j
	})
	if k > len(kept) {
		k = len(kept)
	}
	out := make([]SearchResult, k)
	for i := 0; i < k; i++ {
		h := kept[i].h
		h.Distance = kept[i].score
		h.Vector = Clone(h.Vector)
		out[i] = h
	}
	return out
}

type scored struct {
	idx   int
	score float32
}

type scored64 struct {
	idx   int
	score float64
}

// worseAsc reports whether a ranks worse than b for ascending (lower-is-better) metrics.
// Ties break by lower index so results are deterministic.
func worseAsc(a, b scored) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.idx > b.idx
}

// worseDesc reports whether a ranks worse than b for descending (higher-is-better) metrics.
func worseDesc(a, b scored) bool {
	if a.score != b.score {
		return a.score < b.score
	}
	return a.idx > b.idx
}

func worseAsc64(a, b scored64) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.idx > b.idx
}

func heapPushAsc(h []scored, k int, cand scored) []scored {
	if len(h) < k {
		h = append(h, cand)
		i := len(h) - 1
		for i > 0 {
			p := (i - 1) >> 1
			if !worseAsc(h[i], h[p]) {
				break
			}
			h[p], h[i] = h[i], h[p]
			i = p
		}
		return h
	}
	if !worseAsc(h[0], cand) {
		return h
	}
	h[0] = cand
	i, n := 0, len(h)
	for {
		l, r, w := 2*i+1, 2*i+2, i
		if l < n && worseAsc(h[l], h[w]) {
			w = l
		}
		if r < n && worseAsc(h[r], h[w]) {
			w = r
		}
		if w == i {
			break
		}
		h[i], h[w] = h[w], h[i]
		i = w
	}
	return h
}

func heapPushDesc(h []scored, k int, cand scored) []scored {
	if len(h) < k {
		h = append(h, cand)
		i := len(h) - 1
		for i > 0 {
			p := (i - 1) >> 1
			if !worseDesc(h[i], h[p]) {
				break
			}
			h[p], h[i] = h[i], h[p]
			i = p
		}
		return h
	}
	if !worseDesc(h[0], cand) {
		return h
	}
	h[0] = cand
	i, n := 0, len(h)
	for {
		l, r, w := 2*i+1, 2*i+2, i
		if l < n && worseDesc(h[l], h[w]) {
			w = l
		}
		if r < n && worseDesc(h[r], h[w]) {
			w = r
		}
		if w == i {
			break
		}
		h[i], h[w] = h[w], h[i]
		i = w
	}
	return h
}

func heapPushAsc64(h []scored64, k int, cand scored64) []scored64 {
	if len(h) < k {
		h = append(h, cand)
		i := len(h) - 1
		for i > 0 {
			p := (i - 1) >> 1
			if !worseAsc64(h[i], h[p]) {
				break
			}
			h[p], h[i] = h[i], h[p]
			i = p
		}
		return h
	}
	if !worseAsc64(h[0], cand) {
		return h
	}
	h[0] = cand
	i, n := 0, len(h)
	for {
		l, r, w := 2*i+1, 2*i+2, i
		if l < n && worseAsc64(h[l], h[w]) {
			w = l
		}
		if r < n && worseAsc64(h[r], h[w]) {
			w = r
		}
		if w == i {
			break
		}
		h[i], h[w] = h[w], h[i]
		i = w
	}
	return h
}

func (s *Store) search(query Vector, k int, cfg searchConfig) []SearchResult {
	n := len(s.vectors)
	if k <= 0 || n == 0 {
		return nil
	}
	if k > n {
		k = n
	}

	keep := s.keepFn(cfg)
	asc := s.metric.Ascending()

	// Precompute query inverse norm once for CosineDistance packed fast path.
	var qInvNorm float64
	if s.metric == CosineDistance && s.packedOK && s.dims > 0 && len(query) == s.dims {
		qInvNorm = invNormFromSq(dotSelf(query))
	}

	var heap []scored
	if cfg.parallel > 0 && n >= cfg.parallel {
		heap = s.searchParallel(n, k, query, qInvNorm, cfg, keep)
	} else {
		heap = s.scoreRange(0, n, k, query, qInvNorm, cfg, keep)
	}
	if len(heap) == 0 {
		return nil
	}

	if asc {
		sort.Slice(heap, func(i, j int) bool { return worseAsc(heap[j], heap[i]) })
	} else {
		sort.Slice(heap, func(i, j int) bool { return worseDesc(heap[j], heap[i]) })
	}

	results := make([]SearchResult, len(heap))
	for i, h := range heap {
		results[i] = SearchResult{
			ID:       s.ids[h.idx],
			Distance: h.score,
		}
		if !cfg.noVectors {
			results[i].Vector = Clone(s.vectors[h.idx])
		}
	}
	return results
}

func (s *Store) keepFn(cfg searchConfig) func(int) bool {
	if cfg.pred == nil && !cfg.hasMeta {
		return nil
	}
	return func(i int) bool {
		if cfg.pred != nil && !cfg.pred(s.ids[i]) {
			return false
		}
		if cfg.hasMeta {
			if s.meta == nil || s.meta[i] == nil || s.meta[i][cfg.metaKey] != cfg.metaVal {
				return false
			}
		}
		return true
	}
}

func (s *Store) scoreRange(lo, hi, k int, query Vector, qInvNorm float64, cfg searchConfig, keep func(int) bool) []scored {
	span := hi - lo
	if k > span {
		k = span
	}
	// Fast packed path: uniform dimensions matching query length, zero closure overhead.
	if s.packedOK && s.dims > 0 && len(query) == s.dims {
		return s.scoreRangePacked(lo, hi, k, query, qInvNorm, cfg, keep)
	}
	return s.scoreRangeGeneric(lo, hi, k, query, cfg, keep)
}

// dot4 computes Dot(q, r0), Dot(q, r1), Dot(q, r2), Dot(q, r3) in a single pass
// over q, loading each query element once for 4 rows (4x fewer query loads and
// higher FMA instruction-level parallelism). All slices must have length n >= unrollMin.
func dot4(q, r0, r1, r2, r3 []float32) (float32, float32, float32, float32) {
	n := len(q)
	_ = q[n-1]
	_ = r0[n-1]
	_ = r1[n-1]
	_ = r2[n-1]
	_ = r3[n-1]
	var a0, a1, b0, b1, c0, c1, d0, d1 float32
	i := 0
	for ; i+2 <= n; i += 2 {
		q0, q1 := q[i], q[i+1]
		a0 += q0 * r0[i]
		a1 += q1 * r0[i+1]
		b0 += q0 * r1[i]
		b1 += q1 * r1[i+1]
		c0 += q0 * r2[i]
		c1 += q1 * r2[i+1]
		d0 += q0 * r3[i]
		d1 += q1 * r3[i+1]
	}
	s0, s1, s2, s3 := a0+a1, b0+b1, c0+c1, d0+d1
	if i < n {
		qi := q[i]
		s0 += qi * r0[i]
		s1 += qi * r1[i]
		s2 += qi * r2[i]
		s3 += qi * r3[i]
	}
	return s0, s1, s2, s3
}

// euclideanSq4 computes squared L2 distances from q to 4 rows in a single pass
// over q, loading each query element once for 4 rows.
func euclideanSq4(q, r0, r1, r2, r3 []float32) (float64, float64, float64, float64) {
	n := len(q)
	_ = q[n-1]
	_ = r0[n-1]
	_ = r1[n-1]
	_ = r2[n-1]
	_ = r3[n-1]
	var a0, a1, b0, b1, c0, c1, d0, d1 float32
	i := 0
	for ; i+2 <= n; i += 2 {
		q0, q1 := q[i], q[i+1]
		x0 := q0 - r0[i]
		x1 := q1 - r0[i+1]
		y0 := q0 - r1[i]
		y1 := q1 - r1[i+1]
		z0 := q0 - r2[i]
		z1 := q1 - r2[i+1]
		w0 := q0 - r3[i]
		w1 := q1 - r3[i+1]
		a0 += x0 * x0
		a1 += x1 * x1
		b0 += y0 * y0
		b1 += y1 * y1
		c0 += z0 * z0
		c1 += z1 * z1
		d0 += w0 * w0
		d1 += w1 * w1
	}
	s0, s1, s2, s3 := float64(a0+a1), float64(b0+b1), float64(c0+c1), float64(d0+d1)
	if i < n {
		qi := q[i]
		x := float64(qi - r0[i])
		y := float64(qi - r1[i])
		z := float64(qi - r2[i])
		w := float64(qi - r3[i])
		s0 += x * x
		s1 += y * y
		s2 += z * z
		s3 += w * w
	}
	if math.IsInf(s0, 0) {
		s0 = euclideanSq(q, r0)
	}
	if math.IsInf(s1, 0) {
		s1 = euclideanSq(q, r1)
	}
	if math.IsInf(s2, 0) {
		s2 = euclideanSq(q, r2)
	}
	if math.IsInf(s3, 0) {
		s3 = euclideanSq(q, r3)
	}
	return s0, s1, s2, s3
}

// cosineScoreFromDot converts a raw dot product and precomputed inverse norms
// into a clamped CosineDistance in [0, 2].
func cosineScoreFromDot(dot float32, qInvNorm, rowInvNorm float64) float32 {
	if rowInvNorm == 0 {
		return 1
	}
	c := float32(float64(dot) * qInvNorm * rowInvNorm)
	if c > 1 {
		return 0
	}
	if c < -1 {
		return 2
	}
	return 1 - c
}

func (s *Store) scoreRangePacked(lo, hi, k int, query Vector, qInvNorm float64, cfg searchConfig, keep func(int) bool) []scored {
	d := s.dims
	packed := s.packed
	hasMax := cfg.hasMaxDist
	maxDist := cfg.maxDist

	switch s.metric {
	case CosineDistance:
		heap := make([]scored, 0, k)
		if qInvNorm == 0 {
			// Zero query vector: cosine similarity is 0, distance is 1 for every row.
			if hasMax && 1 > maxDist {
				return nil
			}
			for i := lo; i < hi; i++ {
				if keep != nil && !keep(i) {
					continue
				}
				heap = heapPushAsc(heap, k, scored{i, 1})
				if len(heap) == k {
					// All scores are identical (1) and indices increase monotonically.
					break
				}
			}
			return heap
		}
		invNorms := s.invNorms
		i := lo
		if keep == nil && d >= unrollMin {
			for ; i+4 <= hi; i += 4 {
				off0 := i * d
				off1 := off0 + d
				off2 := off1 + d
				off3 := off2 + d
				d0, d1, d2, d3 := dot4(
					query,
					packed[off0:off0+d],
					packed[off1:off1+d],
					packed[off2:off2+d],
					packed[off3:off3+d],
				)
				s0 := cosineScoreFromDot(d0, qInvNorm, invNorms[i])
				s1 := cosineScoreFromDot(d1, qInvNorm, invNorms[i+1])
				s2 := cosineScoreFromDot(d2, qInvNorm, invNorms[i+2])
				s3 := cosineScoreFromDot(d3, qInvNorm, invNorms[i+3])
				if !hasMax || s0 <= maxDist {
					heap = heapPushAsc(heap, k, scored{i, s0})
				}
				if !hasMax || s1 <= maxDist {
					heap = heapPushAsc(heap, k, scored{i + 1, s1})
				}
				if !hasMax || s2 <= maxDist {
					heap = heapPushAsc(heap, k, scored{i + 2, s2})
				}
				if !hasMax || s3 <= maxDist {
					heap = heapPushAsc(heap, k, scored{i + 3, s3})
				}
			}
		}
		for ; i < hi; i++ {
			if keep != nil && !keep(i) {
				continue
			}
			off := i * d
			score := cosineScoreFromDot(Dot(query, packed[off:off+d]), qInvNorm, invNorms[i])
			if hasMax && score > maxDist {
				continue
			}
			heap = heapPushAsc(heap, k, scored{i, score})
		}
		return heap

	case EuclideanDistance:
		if hasMax && maxDist < 0 {
			return nil
		}
		maxD2Lo := float64(maxDist) * float64(maxDist)
		nextMax := float64(math.Nextafter32(maxDist, float32(math.Inf(1))))
		maxD2Hi := nextMax * nextMax
		withinEuc := func(d2 float64) bool {
			if !hasMax || d2 <= maxD2Lo {
				return true
			}
			if d2 > maxD2Hi {
				return false
			}
			return float32(math.Sqrt(d2)) <= maxDist
		}
		heap64 := make([]scored64, 0, k)
		i := lo
		if keep == nil && d >= unrollMin {
			for ; i+4 <= hi; i += 4 {
				off0 := i * d
				off1 := off0 + d
				off2 := off1 + d
				off3 := off2 + d
				d0, d1, d2, d3 := euclideanSq4(
					query,
					packed[off0:off0+d],
					packed[off1:off1+d],
					packed[off2:off2+d],
					packed[off3:off3+d],
				)
				if withinEuc(d0) {
					heap64 = heapPushAsc64(heap64, k, scored64{i, d0})
				}
				if withinEuc(d1) {
					heap64 = heapPushAsc64(heap64, k, scored64{i + 1, d1})
				}
				if withinEuc(d2) {
					heap64 = heapPushAsc64(heap64, k, scored64{i + 2, d2})
				}
				if withinEuc(d3) {
					heap64 = heapPushAsc64(heap64, k, scored64{i + 3, d3})
				}
			}
		}
		for ; i < hi; i++ {
			if keep != nil && !keep(i) {
				continue
			}
			off := i * d
			d2 := euclideanSq(query, packed[off:off+d])
			if !withinEuc(d2) {
				continue
			}
			heap64 = heapPushAsc64(heap64, k, scored64{i, d2})
		}
		heap := make([]scored, len(heap64))
		for j, h := range heap64 {
			heap[j] = scored{h.idx, float32(math.Sqrt(h.score))}
		}
		return heap

	case DotProductSimilarity:
		heap := make([]scored, 0, k)
		i := lo
		if keep == nil && d >= unrollMin {
			for ; i+4 <= hi; i += 4 {
				off0 := i * d
				off1 := off0 + d
				off2 := off1 + d
				off3 := off2 + d
				d0, d1, d2, d3 := dot4(
					query,
					packed[off0:off0+d],
					packed[off1:off1+d],
					packed[off2:off2+d],
					packed[off3:off3+d],
				)
				if !hasMax || d0 >= maxDist {
					heap = heapPushDesc(heap, k, scored{i, d0})
				}
				if !hasMax || d1 >= maxDist {
					heap = heapPushDesc(heap, k, scored{i + 1, d1})
				}
				if !hasMax || d2 >= maxDist {
					heap = heapPushDesc(heap, k, scored{i + 2, d2})
				}
				if !hasMax || d3 >= maxDist {
					heap = heapPushDesc(heap, k, scored{i + 3, d3})
				}
			}
		}
		for ; i < hi; i++ {
			if keep != nil && !keep(i) {
				continue
			}
			off := i * d
			score := Dot(query, packed[off:off+d])
			if hasMax && score < maxDist {
				continue
			}
			heap = heapPushDesc(heap, k, scored{i, score})
		}
		return heap

	case ManhattanDistance:
		heap := make([]scored, 0, k)
		for i := lo; i < hi; i++ {
			if keep != nil && !keep(i) {
				continue
			}
			off := i * d
			score := Manhattan(query, packed[off:off+d])
			if hasMax && score > maxDist {
				continue
			}
			heap = heapPushAsc(heap, k, scored{i, score})
		}
		return heap

	case ChebyshevDistance:
		heap := make([]scored, 0, k)
		for i := lo; i < hi; i++ {
			if keep != nil && !keep(i) {
				continue
			}
			off := i * d
			score := Chebyshev(query, packed[off:off+d])
			if hasMax && score > maxDist {
				continue
			}
			heap = heapPushAsc(heap, k, scored{i, score})
		}
		return heap

	case HammingDistance:
		heap := make([]scored, 0, k)
		for i := lo; i < hi; i++ {
			if keep != nil && !keep(i) {
				continue
			}
			off := i * d
			score := Hamming(query, packed[off:off+d])
			if hasMax && score > maxDist {
				continue
			}
			heap = heapPushAsc(heap, k, scored{i, score})
		}
		return heap

	default:
		return s.scoreRangeGeneric(lo, hi, k, query, cfg, keep)
	}
}

func (s *Store) scoreRangeGeneric(lo, hi, k int, query Vector, cfg searchConfig, keep func(int) bool) []scored {
	heap := make([]scored, 0, k)
	m := s.metric
	asc := m.Ascending()
	hasMax := cfg.hasMaxDist
	maxDist := cfg.maxDist
	for i := lo; i < hi; i++ {
		if keep != nil && !keep(i) {
			continue
		}
		score := Distance(query, s.row(i), m)
		if hasMax {
			if asc && score > maxDist {
				continue
			}
			if !asc && score < maxDist {
				continue
			}
		}
		if asc {
			heap = heapPushAsc(heap, k, scored{i, score})
		} else {
			heap = heapPushDesc(heap, k, scored{i, score})
		}
	}
	return heap
}

func (s *Store) searchParallel(n, k int, query Vector, qInvNorm float64, cfg searchConfig, keep func(int) bool) []scored {
	workers := runtime.GOMAXPROCS(0)
	if workers < 2 {
		return s.scoreRange(0, n, k, query, qInvNorm, cfg, keep)
	}
	if workers > n {
		workers = n
	}
	var wg sync.WaitGroup
	partial := make([][]scored, workers)
	chunk := (n + workers - 1) / workers
	for w := 0; w < workers; w++ {
		lo := w * chunk
		hi := lo + chunk
		if lo >= n {
			break
		}
		if hi > n {
			hi = n
		}
		wg.Add(1)
		go func(w, lo, hi int) {
			defer wg.Done()
			partial[w] = s.scoreRange(lo, hi, k, query, qInvNorm, cfg, keep)
		}(w, lo, hi)
	}
	wg.Wait()

	asc := s.metric.Ascending()
	merged := make([]scored, 0, k)
	for _, part := range partial {
		for _, cand := range part {
			if asc {
				merged = heapPushAsc(merged, k, cand)
			} else {
				merged = heapPushDesc(merged, k, cand)
			}
		}
	}
	return merged
}
