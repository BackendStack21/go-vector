// Package quantize reduces vector memory with scalar int8 and
// Hadamard-rotated multi-bit (1/2/3/4-bit) quantization.
// It is a sibling of pkg/vector so the core store stays exact float32.
package quantize

import (
	"math"
	"sort"

	"github.com/BackendStack21/go-vector/pkg/vector"
)

// ToInt8 quantizes v to int8 with a single scale so that
// v[i] ≈ q[i] * scale. scale is max(|v|)/127, or 0 for a zero vector.
func ToInt8(v vector.Vector) (q []int8, scale float32) {
	n := len(v)
	if n == 0 {
		return []int8{}, 0
	}
	_ = v[n-1]
	var maxVal float32
	for i := 0; i < n; i++ {
		x := v[i]
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return make([]int8, n), 0
		}
		a := x
		if a < 0 {
			a = -a
		}
		if a > maxVal {
			maxVal = a
		}
	}
	if maxVal == 0 {
		return make([]int8, n), 0
	}
	scale = maxVal / 127
	q = make([]int8, n)
	inv := float32(1)
	if scale > 0 {
		inv = 1 / scale
	}
	_ = q[n-1]
	for i := 0; i < n; i++ {
		r := v[i] * inv
		if r > 127 {
			r = 127
		} else if r < -127 {
			r = -127
		}
		// Fast round-to-nearest matching math.Round for [-127, 127].
		if r >= 0 {
			q[i] = int8(r + 0.5)
		} else {
			q[i] = int8(r - 0.5)
		}
	}
	return q, scale
}

// FromInt8 reconstructs an approximate float32 vector.
func FromInt8(q []int8, scale float32) vector.Vector {
	n := len(q)
	out := make(vector.Vector, n)
	if n == 0 {
		return out
	}
	_ = q[n-1]
	_ = out[n-1]
	for i := 0; i < n; i++ {
		out[i] = float32(q[i]) * scale
	}
	return out
}

// DotInt8 is the dequantized dot product of two int8 vectors.
// Returns 0 if lengths differ.
func DotInt8(a, b []int8, scaleA, scaleB float32) float32 {
	if len(a) != len(b) {
		return 0
	}
	n := len(a)
	if n == 0 {
		return 0
	}
	_ = a[n-1]
	_ = b[n-1]
	var s0, s1, s2, s3 int32
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += int32(a[i]) * int32(b[i])
		s1 += int32(a[i+1]) * int32(b[i+1])
		s2 += int32(a[i+2]) * int32(b[i+2])
		s3 += int32(a[i+3]) * int32(b[i+3])
	}
	sum := s0 + s1 + s2 + s3
	for ; i < n; i++ {
		sum += int32(a[i]) * int32(b[i])
	}
	return float32(sum) * scaleA * scaleB
}

// dotFloatInt8 computes Σ q[i] * float32(row[i]) without allocating.
func dotFloatInt8(q vector.Vector, row []int8) float32 {
	n := len(q)
	if n == 0 {
		return 0
	}
	_ = q[n-1]
	_ = row[n-1]
	var s0, s1, s2, s3, s4, s5, s6, s7 float32
	i := 0
	for ; i+8 <= n; i += 8 {
		s0 += q[i] * float32(row[i])
		s1 += q[i+1] * float32(row[i+1])
		s2 += q[i+2] * float32(row[i+2])
		s3 += q[i+3] * float32(row[i+3])
		s4 += q[i+4] * float32(row[i+4])
		s5 += q[i+5] * float32(row[i+5])
		s6 += q[i+6] * float32(row[i+6])
		s7 += q[i+7] * float32(row[i+7])
	}
	sum := (s0 + s1 + s2 + s3) + (s4 + s5 + s6 + s7)
	for ; i < n; i++ {
		sum += q[i] * float32(row[i])
	}
	return sum
}

func l2SqFloatInt8(q vector.Vector, row []int8, scale float32) float64 {
	n := len(q)
	if n == 0 {
		return 0
	}
	_ = q[n-1]
	_ = row[n-1]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		d0 := q[i] - float32(row[i])*scale
		d1 := q[i+1] - float32(row[i+1])*scale
		d2 := q[i+2] - float32(row[i+2])*scale
		d3 := q[i+3] - float32(row[i+3])*scale
		s0 += d0 * d0
		s1 += d1 * d1
		s2 += d2 * d2
		s3 += d3 * d3
	}
	sum := float64(s0 + s1 + s2 + s3)
	for ; i < n; i++ {
		d := float64(q[i] - float32(row[i])*scale)
		sum += d * d
	}
	return sum
}

func l1FloatInt8(q vector.Vector, row []int8, scale float32) float32 {
	n := len(q)
	if n == 0 {
		return 0
	}
	_ = q[n-1]
	_ = row[n-1]
	var sum float64
	for i := 0; i < n; i++ {
		sum += math.Abs(float64(q[i] - float32(row[i])*scale))
	}
	return float32(sum)
}

func chebyshevFloatInt8(q vector.Vector, row []int8, scale float32) float32 {
	n := len(q)
	if n == 0 {
		return 0
	}
	_ = q[n-1]
	_ = row[n-1]
	var maxD float64
	for i := 0; i < n; i++ {
		d := math.Abs(float64(q[i] - float32(row[i])*scale))
		if d > maxD {
			maxD = d
		}
	}
	return float32(maxD)
}

func hammingFloatInt8(q vector.Vector, row []int8, scale float32) float32 {
	n := len(q)
	if n == 0 {
		return 0
	}
	_ = q[n-1]
	_ = row[n-1]
	var count int
	for i := 0; i < n; i++ {
		if q[i] != float32(row[i])*scale {
			count++
		}
	}
	return float32(count)
}

func int8NormSq(row []int8) int64 {
	var sum int64
	for _, x := range row {
		v := int64(x)
		sum += v * v
	}
	return sum
}

// Int8Store is a packed int8 index with direct zero-alloc quantized brute-force search.
type Int8Store struct {
	ids      []string
	data     []int8
	scales   []float32
	invNorms []float64 // cached 1 / ||FromInt8(row, scale)||_2 (0 for zero vectors)
	dims     int
	metric   vector.Metric
}

// NewInt8Store creates an empty quantized store.
func NewInt8Store(metric vector.Metric) *Int8Store {
	return &Int8Store{metric: metric}
}

// Add quantizes v and appends it. The first vector sets dims; later
// mismatched lengths are ignored.
func (s *Int8Store) Add(id string, v vector.Vector) {
	q, scale := ToInt8(v)
	if s.dims == 0 {
		s.dims = len(q)
	}
	if len(q) != s.dims {
		return
	}
	s.ids = append(s.ids, id)
	s.data = append(s.data, q...)
	s.scales = append(s.scales, scale)
	var invNorm float64
	if scale > 0 {
		if sq := int8NormSq(q); sq > 0 {
			invNorm = 1.0 / (float64(scale) * math.Sqrt(float64(sq)))
		}
	}
	s.invNorms = append(s.invNorms, invNorm)
}

// Len returns the number of stored vectors.
func (s *Int8Store) Len() int { return len(s.ids) }

// Dims returns the dimensionality of stored vectors (0 if empty).
func (s *Int8Store) Dims() int { return s.dims }

// Search scores directly against packed int8 rows without reconstructing the
// full store, dequantizing only the top-k winning vectors.
func (s *Int8Store) Search(query vector.Vector, k int) []vector.SearchResult {
	heap := s.searchRaw(query, k)
	if len(heap) == 0 {
		return nil
	}
	d := s.dims
	out := make([]vector.SearchResult, len(heap))
	for i, h := range heap {
		row := s.data[h.idx*d : (h.idx+1)*d]
		out[i] = vector.SearchResult{
			ID:       s.ids[h.idx],
			Distance: h.score,
			Vector:   FromInt8(row, s.scales[h.idx]),
		}
	}
	return out
}

// SearchIDs is Search without reconstructing the top-k float32 vectors.
func (s *Int8Store) SearchIDs(query vector.Vector, k int) []vector.SearchHit {
	heap := s.searchRaw(query, k)
	if len(heap) == 0 {
		return nil
	}
	out := make([]vector.SearchHit, len(heap))
	for i, h := range heap {
		out[i] = vector.SearchHit{ID: s.ids[h.idx], Distance: h.score}
	}
	return out
}

type scoredIdx struct {
	idx   int
	score float32
}

func worseQ(a, b scoredIdx, asc bool) bool {
	if a.score != b.score {
		if asc {
			return a.score > b.score
		}
		return a.score < b.score
	}
	return a.idx > b.idx
}

func pushHeapQ(h []scoredIdx, k int, cand scoredIdx, asc bool) []scoredIdx {
	if len(h) < k {
		h = append(h, cand)
		i := len(h) - 1
		for i > 0 {
			p := (i - 1) >> 1
			if !worseQ(h[i], h[p], asc) {
				break
			}
			h[p], h[i] = h[i], h[p]
			i = p
		}
		return h
	}
	if !worseQ(h[0], cand, asc) {
		return h
	}
	h[0] = cand
	i, n := 0, len(h)
	for {
		l, r, w := 2*i+1, 2*i+2, i
		if l < n && worseQ(h[l], h[w], asc) {
			w = l
		}
		if r < n && worseQ(h[r], h[w], asc) {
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

func (s *Int8Store) searchRaw(query vector.Vector, k int) []scoredIdx {
	n := len(s.ids)
	if k <= 0 || n == 0 || s.dims == 0 {
		return nil
	}
	if k > n {
		k = n
	}
	d := s.dims
	asc := s.metric.Ascending()

	// Mismatched query length matches pkg/vector semantics (CosineDist=1, others=0).
	if len(query) != d {
		var score float32
		if s.metric == vector.CosineDistance {
			score = 1
		}
		out := make([]scoredIdx, k)
		for i := 0; i < k; i++ {
			out[i] = scoredIdx{idx: i, score: score}
		}
		return out
	}

	heap := make([]scoredIdx, 0, k)
	switch s.metric {
	case vector.CosineDistance:
		qNorm := vector.Norm(query)
		if qNorm == 0 {
			for i := 0; i < k; i++ {
				heap = append(heap, scoredIdx{idx: i, score: 1})
			}
			return heap
		}
		qInv := 1.0 / float64(qNorm)
		for i := 0; i < n; i++ {
			inv := s.invNorms[i]
			var score float32
			if inv == 0 {
				score = 1
			} else {
				row := s.data[i*d : (i+1)*d]
				c := float32(float64(dotFloatInt8(query, row)) * float64(s.scales[i]) * qInv * inv)
				if c > 1 {
					c = 1
				} else if c < -1 {
					c = -1
				}
				score = 1 - c
			}
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, true)
		}

	case vector.EuclideanDistance:
		// Track squared distance in float64 to avoid float32 overflow before Sqrt.
		type scored64 struct {
			idx   int
			score float64
		}
		h64 := make([]scored64, 0, k)
		worse64 := func(a, b scored64) bool {
			if a.score != b.score {
				return a.score > b.score
			}
			return a.idx > b.idx
		}
		for i := 0; i < n; i++ {
			row := s.data[i*d : (i+1)*d]
			cand := scored64{i, l2SqFloatInt8(query, row, s.scales[i])}
			if len(h64) < k {
				h64 = append(h64, cand)
				pos := len(h64) - 1
				for pos > 0 {
					p := (pos - 1) >> 1
					if !worse64(h64[pos], h64[p]) {
						break
					}
					h64[p], h64[pos] = h64[pos], h64[p]
					pos = p
				}
			} else if worse64(h64[0], cand) {
				h64[0] = cand
				pos, m := 0, len(h64)
				for {
					l, r, w := 2*pos+1, 2*pos+2, pos
					if l < m && worse64(h64[l], h64[w]) {
						w = l
					}
					if r < m && worse64(h64[r], h64[w]) {
						w = r
					}
					if w == pos {
						break
					}
					h64[pos], h64[w] = h64[w], h64[pos]
					pos = w
				}
			}
		}
		sort.Slice(h64, func(i, j int) bool { return worse64(h64[j], h64[i]) })
		heap = make([]scoredIdx, len(h64))
		for i, h := range h64 {
			heap[i] = scoredIdx{idx: h.idx, score: float32(math.Sqrt(h.score))}
		}
		return heap

	case vector.DotProductSimilarity:
		for i := 0; i < n; i++ {
			row := s.data[i*d : (i+1)*d]
			score := dotFloatInt8(query, row) * s.scales[i]
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, false)
		}

	case vector.ManhattanDistance:
		for i := 0; i < n; i++ {
			row := s.data[i*d : (i+1)*d]
			score := l1FloatInt8(query, row, s.scales[i])
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, true)
		}

	case vector.ChebyshevDistance:
		for i := 0; i < n; i++ {
			row := s.data[i*d : (i+1)*d]
			score := chebyshevFloatInt8(query, row, s.scales[i])
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, true)
		}

	case vector.HammingDistance:
		for i := 0; i < n; i++ {
			row := s.data[i*d : (i+1)*d]
			score := hammingFloatInt8(query, row, s.scales[i])
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, true)
		}

	default:
		for i := 0; i < k; i++ {
			heap = append(heap, scoredIdx{idx: i, score: 0})
		}
		return heap
	}

	sort.Slice(heap, func(i, j int) bool {
		return worseQ(heap[j], heap[i], asc)
	})
	return heap
}
