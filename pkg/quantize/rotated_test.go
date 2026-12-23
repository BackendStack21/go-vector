package quantize

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/BackendStack21/go-vector/pkg/vector"
)

func randUnitVec(rng *rand.Rand, d int) vector.Vector {
	v := make(vector.Vector, d)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return vector.Normalize(v)
}

func TestRotatedOrthogonalityAndRoundtrip(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, dims := range []int{3, 8, 64, 384, 768} {
		rq, err := NewRotatedQuantizer(dims, 4)
		if err != nil {
			t.Fatal(err)
		}
		a := randUnitVec(rng, dims)
		b := randUnitVec(rng, dims)
		ra := make([]float32, rq.PaddedDims())
		rb := make([]float32, rq.PaddedDims())
		rq.rotateForward(ra, a)
		rq.rotateForward(rb, b)

		// Inner product preserved by orthogonal rotation.
		dotOrig := vector.Dot(a, b)
		dotRot := vector.Dot(vector.Vector(ra), vector.Vector(rb))
		if math.Abs(float64(dotOrig-dotRot)) > 1e-4 {
			t.Fatalf("dims=%d: dot not preserved: %v vs %v", dims, dotOrig, dotRot)
		}

		// Inverse transform recovers original vector.
		rq.rotateInverse(ra)
		if !vector.EqualEps(a, vector.Vector(ra[:dims]), 1e-4) {
			t.Fatalf("dims=%d: inverse rotation mismatch", dims)
		}
	}
}

func TestRotatedQuantizerAccuracyAndCompression(t *testing.T) {
	const dims = 512
	rng := rand.New(rand.NewSource(99))
	v := randUnitVec(rng, dims)
	q := randUnitVec(rng, dims)

	minCos := map[int]float32{
		1: 0.72,
		2: 0.90,
		3: 0.97,
		4: 0.99,
	}

	for _, bits := range []int{1, 2, 3, 4} {
		rq, err := NewRotatedQuantizer(dims, bits)
		if err != nil {
			t.Fatal(err)
		}
		if rq.Dims() != dims || rq.Bits() != bits || rq.CodeBytes() != dims*bits/8 {
			t.Fatalf("bits=%d unexpected shape: dims=%d bytes=%d", bits, rq.Dims(), rq.CodeBytes())
		}

		code, scale, norm := rq.Encode(v)
		rec := rq.Decode(code, scale)
		cos := vector.Cosine(v, rec)
		t.Logf("%d-bit: codeBytes=%d (%.1fx vs f32), self-cosine=%.5f",
			bits, len(code), float64(dims*4)/float64(len(code)), cos)
		if cos < minCos[bits] {
			t.Fatalf("%d-bit cosine %.4f < %.4f", bits, cos, minCos[bits])
		}

		pq := rq.PrepareQuery(q)
		estDot := rq.DotPrepared(pq, code, scale)
		trueDot := vector.Dot(q, v)
		estCosDist := rq.CosineDistPrepared(pq, code, scale, norm)
		trueCosDist := vector.CosineDist(q, v)
		estL2 := float32(math.Sqrt(float64(rq.EuclideanSqPrepared(pq, code, scale, norm))))
		trueL2 := vector.Euclidean(q, v)
		if bits == 4 {
			if math.Abs(float64(estDot-trueDot)) > 0.03 {
				t.Fatalf("4-bit dot err: est=%v true=%v", estDot, trueDot)
			}
			if math.Abs(float64(estCosDist-trueCosDist)) > 0.03 {
				t.Fatalf("4-bit cosDist err: est=%v true=%v", estCosDist, trueCosDist)
			}
			if math.Abs(float64(estL2-trueL2)) > 0.03 {
				t.Fatalf("4-bit L2 err: est=%v true=%v", estL2, trueL2)
			}
		}
	}
}

func TestRotatedOutlierResistanceVsNaive4Bit(t *testing.T) {
	// Transformer embeddings frequently contain outlier channels.
	// Unrotated 4-bit uniform quantization wastes its 15 levels on the outlier,
	// while Hadamard-rotated 4-bit spreads outlier energy uniformly across dims.
	const dims = 256
	rng := rand.New(rand.NewSource(7))
	v := make(vector.Vector, dims)
	for i := range v {
		v[i] = float32(rng.NormFloat64() * 0.25)
	}
	v[0] = 6.0 // realistic transformer outlier (~24x typical coordinate)
	q := make(vector.Vector, dims)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.25)
	}
	q[0] = 0.2 // query without outlier in dim 0

	// Naive unrotated symmetric 4-bit (levels -7..+7).
	scaleNaive := float32(6.0 / 7.0)
	recNaive := make(vector.Vector, dims)
	for i, x := range v {
		recNaive[i] = float32(math.Round(float64(x/scaleNaive))) * scaleNaive
	}
	cosNaive := vector.Cosine(v, recNaive)
	errNaive := vector.Euclidean(v, recNaive)

	rq4, err := NewRotatedQuantizer(dims, 4)
	if err != nil {
		t.Fatal(err)
	}
	code4, s4, _ := rq4.Encode(v)
	rec4 := rq4.Decode(code4, s4)
	cos4 := vector.Cosine(v, rec4)
	err4 := vector.Euclidean(v, rec4)
	t.Logf("outlier vector: naive 4-bit (cos=%.4f, L2=%.4f) vs rotated 4-bit (cos=%.5f, L2=%.4f)",
		cosNaive, errNaive, cos4, err4)
	if cos4 < 0.99 {
		t.Fatalf("rotated 4-bit cosine on outlier vector = %v, want >= 0.99", cos4)
	}
	if err4 >= errNaive/2 {
		t.Fatalf("expected rotated 4-bit L2 err (%.4f) << naive 4-bit L2 err (%.4f)", err4, errNaive)
	}
	_ = q
}

func TestRotatedStoreRecallAndMetrics(t *testing.T) {
	const n, dims, k = 300, 256, 10
	rng := rand.New(rand.NewSource(42))

	// Create clustered data with graded distances within each cluster.
	centers := make([]vector.Vector, 15)
	for c := range centers {
		centers[c] = randUnitVec(rng, dims)
	}

	exact := vector.NewStore(vector.CosineDistance)
	rs4, err := NewRotatedStore(dims, 4, vector.CosineDistance)
	if err != nil {
		t.Fatal(err)
	}
	rs2, err := NewRotatedStore(dims, 2, vector.CosineDistance)
	if err != nil {
		t.Fatal(err)
	}
	rs1, err := NewRotatedStore(dims, 1, vector.CosineDistance)
	if err != nil {
		t.Fatal(err)
	}

	vecs := make([]vector.Vector, n)
	for i := 0; i < n; i++ {
		c := centers[i%len(centers)]
		noise := randUnitVec(rng, dims)
		spread := float32(0.15 + 0.04*float64(i/len(centers)))
		v := make(vector.Vector, dims)
		for j := range v {
			v[j] = c[j] + spread*noise[j]
		}
		v = vector.Normalize(v)
		vecs[i] = v
		id := fmt.Sprintf("doc-%d", i)
		exact.Add(id, v)
		rs4.Add(id, v)
		rs2.Add(id, v)
		rs1.Add(id, v)
	}

	// Verify mismatched vector ignored and metadata getters.
	rs4.Add("bad", vector.Vector{1, 2})
	if rs4.Len() != n || rs4.Dims() != dims || rs4.Bits() != 4 || rs4.Metric() != vector.CosineDistance {
		t.Fatalf("unexpected store properties")
	}
	floatBytes := n * dims * 4
	if rs4.MemoryBytes() >= floatBytes/4 {
		t.Fatalf("4-bit memory %d not compressed enough vs float32 %d", rs4.MemoryBytes(), floatBytes)
	}

	// Measure recall@10 on 20 queries.
	evalRecall := func(rs *RotatedStore) float64 {
		var hitTotal int
		const nq = 20
		for qi := 0; qi < nq; qi++ {
			q := vecs[qi*11]
			want := exact.SearchIDs(q, k)
			got := rs.SearchIDs(q, k)
			set := make(map[string]struct{}, len(got))
			for _, g := range got {
				set[g.ID] = struct{}{}
			}
			for _, w := range want {
				if _, ok := set[w.ID]; ok {
					hitTotal++
				}
			}
		}
		return float64(hitTotal) / float64(nq*k)
	}

	r4 := evalRecall(rs4)
	r2 := evalRecall(rs2)
	r1 := evalRecall(rs1)
	t.Logf("Recall@%d (n=%d, d=%d): 4-bit=%.2f%%, 2-bit=%.2f%%, 1-bit=%.2f%%",
		k, n, dims, r4*100, r2*100, r1*100)
	if r4 < 0.90 {
		t.Fatalf("4-bit recall %.2f < 0.90", r4)
	}
	if r2 < 0.70 {
		t.Fatalf("2-bit recall %.2f < 0.70", r2)
	}
	if r1 < 0.45 {
		t.Fatalf("1-bit recall %.2f < 0.45", r1)
	}

	// Verify Search() returns reconstructed vectors matching SearchIDs() ordering.
	res := rs4.Search(vecs[0], 5)
	hits := rs4.SearchIDs(vecs[0], 5)
	if len(res) != 5 || len(hits) != 5 || res[0].ID != "doc-0" || res[0].ID != hits[0].ID {
		t.Fatalf("Search vs SearchIDs mismatch: %+v vs %+v", res[0], hits[0])
	}
	if len(res[0].Vector) != dims {
		t.Fatalf("reconstructed vector len=%d want %d", len(res[0].Vector), dims)
	}

	// Test Euclidean, DotProduct, and fallback Manhattan metrics.
	for _, m := range []vector.Metric{vector.EuclideanDistance, vector.DotProductSimilarity, vector.ManhattanDistance} {
		ms, err := NewRotatedStore(dims, 4, m)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 30; i++ {
			ms.Add(fmt.Sprintf("v-%d", i), vecs[i])
		}
		top := ms.SearchIDs(vecs[3], 3)
		if len(top) != 3 || top[0].ID != "v-3" {
			t.Fatalf("metric %s: top=%+v, want v-3 first", m, top)
		}
	}
}

func TestRotatedEdgeCasesAndPersistence(t *testing.T) {
	if _, err := NewRotatedQuantizer(0, 4); err == nil {
		t.Fatal("expected dims error")
	}
	if _, err := NewRotatedQuantizer(16, 5); err == nil {
		t.Fatal("expected bits error")
	}
	if _, err := NewRotatedStore(0, 4, vector.CosineDistance); err == nil {
		t.Fatal("expected store dims error")
	}

	rq, err := NewRotatedQuantizer(16, 3, WithSeed(123))
	if err != nil {
		t.Fatal(err)
	}
	// Mismatched / zero encode & decode
	code, sc, nm := rq.Encode(vector.Vector{1, 2})
	if sc != 0 || nm != 0 || len(code) != rq.CodeBytes() {
		t.Fatal("mismatched encode")
	}
	code, sc, nm = rq.Encode(make(vector.Vector, 16))
	if sc != 0 || nm != 0 {
		t.Fatal("zero encode")
	}
	if vector.Norm(rq.Decode(code, 0)) != 0 {
		t.Fatal("zero decode")
	}
	pqBad := rq.PrepareQuery(vector.Vector{1})
	if rq.DotPrepared(pqBad, code, 1) != 0 || rq.CosineDistPrepared(pqBad, code, 1, 1) != 1 || rq.EuclideanSqPrepared(pqBad, code, 1, 1) != 0 {
		t.Fatal("mismatched prepared query")
	}

	// Persistence roundtrip
	rs, err := NewRotatedStore(16, 3, vector.CosineDistance, WithSeed(123))
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(5))
	for i := 0; i < 20; i++ {
		rs.Add(fmt.Sprintf("id-%d", i), randUnitVec(rng, 16))
	}
	// Zero vector & mismatched query & k<=0
	rs.Add("zero", make(vector.Vector, 16))
	if rs.Search(randUnitVec(rng, 16), 0) != nil {
		t.Fatal("k<=0")
	}
	if len(rs.SearchIDs(make(vector.Vector, 16), 3)) != 3 {
		t.Fatal("zero query")
	}
	if len(rs.SearchIDs(vector.Vector{1}, 3)) != 3 {
		t.Fatal("mismatched query")
	}

	path := filepath.Join(t.TempDir(), "rot.gvqt")
	if err := rs.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, _ := NewRotatedStore(8, 1, vector.EuclideanDistance)
	if err := loaded.Load(path); err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.Len() != rs.Len() || loaded.Dims() != 16 || loaded.Bits() != 3 || loaded.Metric() != vector.CosineDistance {
		t.Fatalf("loaded metadata mismatch")
	}
	q := randUnitVec(rng, 16)
	h1 := rs.SearchIDs(q, 5)
	h2 := loaded.SearchIDs(q, 5)
	for i := range h1 {
		if h1[i].ID != h2[i].ID || math.Abs(float64(h1[i].Distance-h2[i].Distance)) > 1e-6 {
			t.Fatalf("loaded search mismatch at %d: %+v vs %+v", i, h1[i], h2[i])
		}
	}

	// Corrupt persistence rejection leaves store intact.
	var badHdr [gvqtHeaderSize]byte
	copy(badHdr[:4], "NOPE")
	if _, err := loaded.ReadFrom(bytes.NewReader(badHdr[:])); err == nil {
		t.Fatal("expected bad magic error")
	}
	copy(badHdr[:4], "GVQT")
	badHdr[4] = 99
	if _, err := loaded.ReadFrom(bytes.NewReader(badHdr[:])); err == nil {
		t.Fatal("expected bad version error")
	}
	badHdr[4] = gvqtVersion
	badHdr[5] = 4
	binary.LittleEndian.PutUint32(badHdr[8:12], 16)
	binary.LittleEndian.PutUint64(badHdr[20:28], maxRotatedVecs+1)
	if _, err := loaded.ReadFrom(bytes.NewReader(badHdr[:])); err == nil {
		t.Fatal("expected count limit error")
	}
	if loaded.Len() != rs.Len() {
		t.Fatal("corrupt load mutated existing store")
	}

	// Adversarial: mismatched PreparedQuery from different quantizer must not panic.
	rqOther, err := NewRotatedQuantizer(64, 1)
	if err != nil {
		t.Fatal(err)
	}
	pqOther := rqOther.PrepareQuery(randUnitVec(rng, 64))
	code16, sc16, nm16 := rq.Encode(randUnitVec(rng, 16))
	if rq.DotPrepared(pqOther, code16, sc16) != 0 ||
		rq.CosineDistPrepared(pqOther, code16, sc16, nm16) != 1 ||
		rq.EuclideanSqPrepared(pqOther, code16, sc16, nm16) != 0 {
		t.Fatal("mismatched PreparedQuery should safely return neutral score")
	}

	// Adversarial: NaN / Inf inputs to ToInt8, Encode, PrepareQuery must not panic or leak NaN.
	nanVec := vector.Vector{float32(math.NaN()), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	infVec := vector.Vector{float32(math.Inf(1)), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	if _, sc := ToInt8(nanVec); sc != 0 {
		t.Fatalf("ToInt8(NaN) scale=%v, want 0", sc)
	}
	if _, sc := ToInt8(infVec); sc != 0 {
		t.Fatalf("ToInt8(Inf) scale=%v, want 0", sc)
	}
	if _, sc, nm := rq.Encode(nanVec); sc != 0 || nm != 0 {
		t.Fatalf("Encode(NaN) sc=%v nm=%v, want 0", sc, nm)
	}
	if _, sc, nm := rq.Encode(infVec); sc != 0 || nm != 0 {
		t.Fatalf("Encode(Inf) sc=%v nm=%v, want 0", sc, nm)
	}
	pqNan := rq.PrepareQuery(nanVec)
	if rq.CosineDistPrepared(pqNan, code16, sc16, nm16) != 1 {
		t.Fatal("PrepareQuery(NaN) should yield cosine distance 1")
	}

	// Adversarial: excessive dims rejected.
	if _, err := NewRotatedQuantizer(maxRotatedDims+1, 4); err == nil {
		t.Fatal("expected excessive dims error")
	}

	// Adversarial: header-amplification OOM test on GVQT (32 bytes claiming 10M vectors).
	var oomHdr [gvqtHeaderSize]byte
	copy(oomHdr[:4], "GVQT")
	oomHdr[4] = gvqtVersion
	oomHdr[5] = 4
	oomHdr[6] = uint8(vector.CosineDistance)
	binary.LittleEndian.PutUint32(oomHdr[8:12], 16)
	binary.LittleEndian.PutUint64(oomHdr[20:28], 10_000_000)
	if _, err := loaded.ReadFrom(bytes.NewReader(oomHdr[:])); err == nil {
		t.Fatal("expected EOF on OOM-amplification GVQT header")
	}
	// Invalid metric in GVQT header
	oomHdr[6] = 99
	binary.LittleEndian.PutUint64(oomHdr[20:28], 0)
	if _, err := loaded.ReadFrom(bytes.NewReader(oomHdr[:])); err == nil {
		t.Fatal("expected invalid metric error")
	}
	if loaded.Len() != rs.Len() {
		t.Fatal("adversarial loads mutated existing store")
	}
}

func TestInt8StoreAllMetrics(t *testing.T) {
	metrics := []vector.Metric{
		vector.CosineDistance,
		vector.EuclideanDistance,
		vector.DotProductSimilarity,
		vector.ManhattanDistance,
		vector.ChebyshevDistance,
		vector.HammingDistance,
	}
	vecs := []vector.Vector{
		{1, 0, 0, 0},
		{0.9, 0.2, 0, 0},
		{0, 1, 0, 0},
		{0, 0, 0, 0},
	}
	q := vector.Vector{1, 0, 0, 0}

	for _, m := range metrics {
		s := NewInt8Store(m)
		exact := vector.NewStore(m)
		for i, v := range vecs {
			id := fmt.Sprintf("v%d", i)
			s.Add(id, v)
			qv, sc := ToInt8(v)
			exact.Add(id, FromInt8(qv, sc))
		}
		if s.Dims() != 4 {
			t.Fatalf("Dims=%d", s.Dims())
		}
		got := s.Search(q, 4)
		want := exact.Search(q, 4)
		ids := s.SearchIDs(q, 4)
		if len(got) != 4 || len(ids) != 4 {
			t.Fatalf("metric %s len mismatch", m)
		}
		for i := range want {
			if got[i].ID != want[i].ID || ids[i].ID != want[i].ID {
				t.Fatalf("metric %s rank %d: got %s/%s want %s", m, i, got[i].ID, ids[i].ID, want[i].ID)
			}
			if math.Abs(float64(got[i].Distance-want[i].Distance)) > 1e-4 {
				t.Fatalf("metric %s dist %d: got %v want %v", m, i, got[i].Distance, want[i].Distance)
			}
		}
		// Mismatched query length and zero query
		if len(s.SearchIDs(vector.Vector{1}, 2)) != 2 {
			t.Fatalf("metric %s mismatch query", m)
		}
		if len(s.SearchIDs(vector.Vector{0, 0, 0, 0}, 2)) != 2 {
			t.Fatalf("metric %s zero query", m)
		}
	}
}

func BenchmarkInt8StoreSearch1000(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	s := NewInt8Store(vector.CosineDistance)
	for i := 0; i < 1000; i++ {
		s.Add("v", randUnitVec(rng, 1536))
	}
	q := randUnitVec(rng, 1536)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		s.SearchIDs(q, 10)
	}
}

func BenchmarkRotatedStoreSearch1000_4bit(b *testing.B) {
	benchRotatedSearch(b, 1000, 1536, 4)
}

func BenchmarkRotatedStoreSearch1000_2bit(b *testing.B) {
	benchRotatedSearch(b, 1000, 1536, 2)
}

func BenchmarkRotatedStoreSearch1000_1bit(b *testing.B) {
	benchRotatedSearch(b, 1000, 1536, 1)
}

func benchRotatedSearch(b *testing.B, n, dims, bits int) {
	rng := rand.New(rand.NewSource(1))
	s, err := NewRotatedStore(dims, bits, vector.CosineDistance)
	if err != nil {
		b.Fatal(err)
	}
	for i := 0; i < n; i++ {
		s.Add("v", randUnitVec(rng, dims))
	}
	q := randUnitVec(rng, dims)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		s.SearchIDs(q, 10)
	}
	b.ReportMetric(float64(s.MemoryBytes())/1024.0, "KB_mem")
}

func BenchmarkRotatedEncode1536_4bit(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	rq, _ := NewRotatedQuantizer(1536, 4)
	v := randUnitVec(rng, 1536)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rq.Encode(v)
	}
}
