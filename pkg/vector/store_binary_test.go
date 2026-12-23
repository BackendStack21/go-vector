package vector

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"path/filepath"
	"testing"
)

func TestFloat16Roundtrip(t *testing.T) {
	cases := []float32{
		0, float32(math.Copysign(0, -1)),
		1, -1, 0.5, -0.25, 0.125, 3.140625,
		65504, -65504, // max finite float16
		6.1035156e-5,  // min normal float16 (2^-14)
		5.9604645e-8,  // min subnormal float16 (2^-24)
		3.0517578e-5,  // subnormal (2^-15)
		1e-10, -1e-10, // underflow to signed zero
		float32(math.Inf(1)), float32(math.Inf(-1)),
	}
	for _, x := range cases {
		h := Float32ToFloat16(x)
		y := Float16ToFloat32(h)
		if math.IsInf(float64(x), 0) {
			if !math.IsInf(float64(y), 1) && x > 0 {
				t.Fatalf("Inf(+1) -> %v", y)
			}
			if !math.IsInf(float64(y), -1) && x < 0 {
				t.Fatalf("Inf(-1) -> %v", y)
			}
			continue
		}
		if x == 0 || math.Abs(float64(x)) < 1e-8 {
			if y != 0 || math.Signbit(float64(y)) != math.Signbit(float64(x)) {
				t.Fatalf("zero/underflow %v -> %v (sign %v vs %v)", x, y, math.Signbit(float64(y)), math.Signbit(float64(x)))
			}
			continue
		}
		rel := math.Abs(float64(y-x)) / math.Abs(float64(x))
		if rel > 1e-3 {
			t.Fatalf("float16(%v) = %v (rel err %v)", x, y, rel)
		}
	}
	// Overflow -> Inf
	if !math.IsInf(float64(Float16ToFloat32(Float32ToFloat16(100000))), 1) {
		t.Fatal("overflow should produce +Inf")
	}
	if !math.IsInf(float64(Float16ToFloat32(Float32ToFloat16(-100000))), -1) {
		t.Fatal("negative overflow should produce -Inf")
	}
	// NaN -> NaN
	if !math.IsNaN(float64(Float16ToFloat32(Float32ToFloat16(float32(math.NaN()))))) {
		t.Fatal("NaN should roundtrip as NaN")
	}
	// Rounding carry into exponent & overflow at 65520
	if !math.IsInf(float64(Float16ToFloat32(Float32ToFloat16(65520))), 1) {
		t.Fatal("65520 should round to +Inf")
	}
}

func TestBinaryEncodingString(t *testing.T) {
	if BinaryRaw.String() != "raw" || BinaryByteShuffle.String() != "byte-shuffle" ||
		BinaryFloat16.String() != "float16" || BinaryEncoding(99).String() != "unknown" {
		t.Fatal("unexpected encoding names")
	}
}

func TestStoreBinaryRoundtripAllEncodings(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	orig := NewStore(CosineDistance)
	for i := 0; i < 64; i++ {
		v := make(Vector, 128)
		for j := range v {
			v[j] = float32(rng.NormFloat64() * 0.1)
		}
		v = Normalize(v)
		id := itoaExt(i)
		orig.Add(id, v)
		if i%3 == 0 {
			orig.SetMeta(id, map[string]string{"bucket": itoaExt(i % 4), "tag": "doc"})
		}
	}
	query := orig.Get("5")

	for _, enc := range []BinaryEncoding{BinaryRaw, BinaryByteShuffle, BinaryFloat16} {
		t.Run(enc.String(), func(t *testing.T) {
			var buf bytes.Buffer
			nw, err := orig.WriteBinaryTo(&buf, enc)
			if err != nil {
				t.Fatalf("WriteBinaryTo: %v", err)
			}
			if nw != int64(buf.Len()) {
				t.Fatalf("written=%d buf=%d", nw, buf.Len())
			}

			got := NewStore(EuclideanDistance)
			nr, err := got.ReadBinaryFrom(&buf)
			if err != nil {
				t.Fatalf("ReadBinaryFrom: %v", err)
			}
			if nr != nw {
				t.Fatalf("read=%d wrote=%d", nr, nw)
			}
			if got.Len() != orig.Len() || got.Dims() != orig.Dims() || got.Metric() != orig.Metric() {
				t.Fatalf("shape mismatch: %d/%d/%s", got.Len(), got.Dims(), got.Metric())
			}
			if !got.packedOK {
				t.Fatal("uniform store should restore packed")
			}

			for i := 0; i < orig.Len(); i++ {
				id := itoaExt(i)
				ov := orig.Get(id)
				gv := got.Get(id)
				if enc == BinaryFloat16 {
					if Cosine(ov, gv) < 0.9999 {
						t.Fatalf("float16 cosine drop on %s: %v", id, Cosine(ov, gv))
					}
				} else {
					for j := range ov {
						if math.Float32bits(ov[j]) != math.Float32bits(gv[j]) {
							t.Fatalf("%s not bit-exact at [%d][%d]", enc, i, j)
						}
					}
				}
				if i%3 == 0 && got.Meta(id)["tag"] != "doc" {
					t.Fatalf("meta lost for %s", id)
				}
			}

			// Search results agree.
			oh := orig.Search(query, 5)
			gh := got.Search(query, 5)
			if len(gh) != 5 || gh[0].ID != oh[0].ID {
				t.Fatalf("top hit mismatch: %+v vs %+v", gh[0], oh[0])
			}
		})
	}
}

func TestStoreBinaryFilesAndLockedStore(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "store.gvec")

	ls := NewLockedStore(EuclideanDistance)
	ls.Add("a", Vector{1, 2, 3})
	ls.Add("b", Vector{4, 5, 6})

	if err := ls.SaveBinaryAtomic(path, BinaryByteShuffle); err != nil {
		t.Fatalf("SaveBinaryAtomic: %v", err)
	}
	ls2 := NewLockedStore(CosineDistance)
	if err := ls2.LoadBinary(path); err != nil {
		t.Fatalf("LoadBinary: %v", err)
	}
	if ls2.Len() != 2 || ls2.Metric() != EuclideanDistance || !Equal(ls2.Get("b"), Vector{4, 5, 6}) {
		t.Fatalf("LockedStore load mismatch")
	}

	path2 := filepath.Join(dir, "store2.gvec")
	if err := ls.SaveBinary(path2, BinaryFloat16); err != nil {
		t.Fatalf("SaveBinary: %v", err)
	}
	var buf bytes.Buffer
	if _, err := ls.WriteBinaryTo(&buf, BinaryRaw); err != nil {
		t.Fatal(err)
	}
	if _, err := ls2.ReadBinaryFrom(&buf); err != nil {
		t.Fatal(err)
	}
}

func TestStoreBinaryJaggedAndEmpty(t *testing.T) {
	// Empty store
	empty := NewStore(ManhattanDistance)
	var buf bytes.Buffer
	if _, err := empty.WriteBinaryTo(&buf, BinaryByteShuffle); err != nil {
		t.Fatal(err)
	}
	got := NewStore(CosineDistance)
	got.Add("old", Vector{1})
	if _, err := got.ReadBinaryFrom(&buf); err != nil {
		t.Fatal(err)
	}
	if got.Len() != 0 || got.Metric() != ManhattanDistance {
		t.Fatalf("empty restore: len=%d metric=%s", got.Len(), got.Metric())
	}

	// Jagged store (mixed lengths including zero-length vector)
	jagged := NewStore(CosineDistance)
	jagged.Add("zero", Vector{})
	jagged.Add("two", Vector{1, 2})
	jagged.Add("four", Vector{3, 4, 5, 6})
	for _, enc := range []BinaryEncoding{BinaryRaw, BinaryByteShuffle, BinaryFloat16} {
		buf.Reset()
		if _, err := jagged.WriteBinaryTo(&buf, enc); err != nil {
			t.Fatalf("jagged write %s: %v", enc, err)
		}
		out := NewStore(EuclideanDistance)
		if _, err := out.ReadBinaryFrom(&buf); err != nil {
			t.Fatalf("jagged read %s: %v", enc, err)
		}
		if out.Len() != 3 || len(out.Get("zero")) != 0 || !EqualEps(out.Get("four"), Vector{3, 4, 5, 6}, 1e-2) {
			t.Fatalf("jagged restore %s failed", enc)
		}
	}
}

func TestStoreBinaryRejectsCorrupt(t *testing.T) {
	s := NewStore(CosineDistance)
	s.Add("keep", Vector{1, 2, 3})

	// Unsupported write encoding
	var buf bytes.Buffer
	if _, err := s.WriteBinaryTo(&buf, BinaryEncoding(99)); err == nil {
		t.Fatal("expected unsupported write encoding error")
	}

	badInputs := [][]byte{
		{},
		[]byte("BAD!"),
		func() []byte {
			var h [gvecHeaderSize]byte
			copy(h[:4], "GVEC")
			h[4] = 99 // bad version
			return h[:]
		}(),
		func() []byte {
			var h [gvecHeaderSize]byte
			copy(h[:4], "GVEC")
			h[4] = 1
			h[5] = 99 // bad encoding
			return h[:]
		}(),
		func() []byte {
			var h [gvecHeaderSize]byte
			copy(h[:4], "GVEC")
			h[4] = 1
			h[6] = 0x80 // unknown flag
			return h[:]
		}(),
		func() []byte {
			var h [gvecHeaderSize]byte
			copy(h[:4], "GVEC")
			h[4] = 1
			h[6] = gvecFlagUniform
			binary.LittleEndian.PutUint64(h[8:16], maxBinaryVectors+1)
			return h[:]
		}(),
		func() []byte {
			var h [gvecHeaderSize]byte
			copy(h[:4], "GVEC")
			h[4] = 1
			h[6] = gvecFlagUniform
			binary.LittleEndian.PutUint64(h[8:16], 1000000)
			binary.LittleEndian.PutUint64(h[16:24], 1000000) // N*D overflow
			return h[:]
		}(),
	}

	for i, raw := range badInputs {
		if _, err := s.ReadBinaryFrom(bytes.NewReader(raw)); err == nil {
			t.Fatalf("case %d: expected error", i)
		}
		if s.Len() != 1 || !Equal(s.Get("keep"), Vector{1, 2, 3}) {
			t.Fatalf("case %d: failed read mutated store", i)
		}
	}

	// Truncated valid stream
	buf.Reset()
	if _, err := s.WriteBinaryTo(&buf, BinaryByteShuffle); err != nil {
		t.Fatal(err)
	}
	trunc := buf.Bytes()[:len(buf.Bytes())-3]
	if _, err := s.ReadBinaryFrom(bytes.NewReader(trunc)); err == nil {
		t.Fatal("expected truncated stream error")
	}
	if s.Len() != 1 || !Equal(s.Get("keep"), Vector{1, 2, 3}) {
		t.Fatal("truncated read mutated store")
	}

	// Adversarial header-amplification OOM test: 24-byte header claiming 100M vectors
	// with zero payload must fail immediately on EOF without allocating GBs.
	var oomHdr [gvecHeaderSize]byte
	copy(oomHdr[:4], "GVEC")
	oomHdr[4] = gvecVersion
	oomHdr[5] = uint8(BinaryRaw)
	oomHdr[6] = gvecFlagUniform
	oomHdr[7] = uint8(CosineDistance)
	binary.LittleEndian.PutUint64(oomHdr[8:16], 100_000_000)
	binary.LittleEndian.PutUint64(oomHdr[16:24], 4)
	if _, err := s.ReadBinaryFrom(bytes.NewReader(oomHdr[:])); err == nil {
		t.Fatal("expected EOF error on OOM-amplification header")
	}

	// Invalid metric & non-uniform nonzero dims
	oomHdr[7] = 99
	binary.LittleEndian.PutUint64(oomHdr[8:16], 0)
	binary.LittleEndian.PutUint64(oomHdr[16:24], 0)
	if _, err := s.ReadBinaryFrom(bytes.NewReader(oomHdr[:])); err == nil {
		t.Fatal("expected invalid metric error")
	}
	oomHdr[7] = uint8(CosineDistance)
	oomHdr[6] = 0 // non-uniform
	binary.LittleEndian.PutUint64(oomHdr[16:24], 4)
	if _, err := s.ReadBinaryFrom(bytes.NewReader(oomHdr[:])); err == nil {
		t.Fatal("expected non-uniform nonzero dims error")
	}

	// NaN/Inf resilience in Store and RandomProjections
	ns := NewStore(CosineDistance)
	ns.Add("nan", Vector{float32(math.NaN()), 1, 0})
	ns.Add("inf", Vector{float32(math.Inf(1)), 1, 0})
	ns.Add("ok", Vector{1, 0, 0})
	if len(ns.Search(Vector{1, 0, 0}, 3)) != 3 {
		t.Fatal("search with NaN/Inf stored vectors failed")
	}
	rpNeg := NewRandomProjections(-5)
	if rpNeg.Dims() != 0 {
		t.Fatalf("negative RP dims=%d, want 0", rpNeg.Dims())
	}
}

func TestOptimizedKernelsAndUnicodeTokenizer(t *testing.T) {
	// Exercise >= unrollMin (16) paths for Chebyshev, Hamming, Manhattan, Dot, Euclidean,
	// plus odd lengths (25) to cover tail loops in dot4 and euclideanSq4.
	const d = 25
	a := make(Vector, d)
	b := make(Vector, d)
	for i := 0; i < d; i++ {
		a[i] = float32(i) * 0.25
		b[i] = float32(i)*0.25 + float32(i%3)
	}
	if Chebyshev(a, b) != 2 {
		t.Fatalf("Chebyshev(25d) = %v, want 2", Chebyshev(a, b))
	}
	if Hamming(a, b) != 16 {
		t.Fatalf("Hamming(25d) = %v, want 16", Hamming(a, b))
	}
	if Manhattan(a, b) <= 0 || Euclidean(a, b) <= 0 || Dot(a, b) <= 0 {
		t.Fatal("25d kernel mismatch")
	}

	// Exercise packed search across all 6 metrics with n > k, odd dims, WithMaxDistance, and WithParallel.
	rng := rand.New(rand.NewSource(17))
	vecs := make([]Vector, 25)
	for i := range vecs {
		v := make(Vector, d)
		for j := range v {
			v[j] = float32(rng.NormFloat64())
		}
		vecs[i] = v
	}
	q := vecs[3]
	for _, m := range []Metric{
		CosineDistance,
		EuclideanDistance,
		DotProductSimilarity,
		ManhattanDistance,
		ChebyshevDistance,
		HammingDistance,
	} {
		s := NewStore(m)
		for i, v := range vecs {
			s.Add(itoaExt(i), v)
		}
		s.Add("zero", make(Vector, d))
		serial := s.Search(q, 5)
		par := s.SearchOpts(q, 5, WithParallel(4))
		if len(serial) != 5 || len(par) != 5 || serial[0].ID != "3" || par[0].ID != "3" {
			t.Fatalf("metric %s: serial=%+v par=%+v", m, serial, par)
		}
		// WithMaxDistance filter
		thr := serial[2].Distance
		filt := s.SearchOpts(q, 10, WithMaxDistance(thr))
		if len(filt) < 3 {
			t.Fatalf("metric %s WithMaxDistance: got %d", m, len(filt))
		}
	}
	// Zero query on CosineDistance packed store & negative maxDist on EuclideanDistance
	sc := NewStore(CosineDistance)
	sc.Add("a", vecs[0])
	sc.Add("b", vecs[1])
	if len(sc.Search(make(Vector, d), 2)) != 2 {
		t.Fatal("zero query cosine")
	}
	if sc.SearchOpts(make(Vector, d), 2, WithMaxDistance(0.5)) != nil {
		t.Fatal("zero query cosine maxDist<1")
	}
	se := NewStore(EuclideanDistance)
	se.Add("a", vecs[0])
	if se.SearchOpts(q, 1, WithMaxDistance(-1)) != nil {
		t.Fatal("negative euclidean maxDist")
	}

	// Exercise Unicode fallback path in tokenizeMin.
	toks := tokenize("Café naïve résumé 123")
	if len(toks) != 4 || toks[0] != "café" {
		t.Fatalf("unicode tokenize = %v", toks)
	}
}

func BenchmarkStoreEncodeGob(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf.Reset()
		_, _ = s.WriteTo(&buf)
	}
	b.ReportMetric(float64(buf.Len())/1024.0, "KB")
}

func BenchmarkStoreEncodeBinaryRaw(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf.Reset()
		_, _ = s.WriteBinaryTo(&buf, BinaryRaw)
	}
	b.ReportMetric(float64(buf.Len())/1024.0, "KB")
}

func BenchmarkStoreEncodeBinaryByteShuffle(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf.Reset()
		_, _ = s.WriteBinaryTo(&buf, BinaryByteShuffle)
	}
	b.ReportMetric(float64(buf.Len())/1024.0, "KB")
}

func BenchmarkStoreEncodeBinaryFloat16(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf.Reset()
		_, _ = s.WriteBinaryTo(&buf, BinaryFloat16)
	}
	b.ReportMetric(float64(buf.Len())/1024.0, "KB")
}

func BenchmarkStoreDecodeGob(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	_, _ = s.WriteTo(&buf)
	raw := buf.Bytes()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		dst := NewStore(CosineDistance)
		_, _ = dst.ReadFrom(bytes.NewReader(raw))
	}
}

func BenchmarkStoreDecodeBinaryRaw(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	_, _ = s.WriteBinaryTo(&buf, BinaryRaw)
	raw := buf.Bytes()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		dst := NewStore(CosineDistance)
		_, _ = dst.ReadBinaryFrom(bytes.NewReader(raw))
	}
}

func BenchmarkStoreDecodeBinaryByteShuffle(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	_, _ = s.WriteBinaryTo(&buf, BinaryByteShuffle)
	raw := buf.Bytes()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		dst := NewStore(CosineDistance)
		_, _ = dst.ReadBinaryFrom(bytes.NewReader(raw))
	}
}

func BenchmarkStoreDecodeBinaryFloat16(b *testing.B) {
	s := randStore(1000, 768)
	var buf bytes.Buffer
	_, _ = s.WriteBinaryTo(&buf, BinaryFloat16)
	raw := buf.Bytes()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		dst := NewStore(CosineDistance)
		_, _ = dst.ReadBinaryFrom(bytes.NewReader(raw))
	}
}
