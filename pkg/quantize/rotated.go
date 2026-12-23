package quantize

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"

	"github.com/BackendStack21/go-vector/pkg/vector"
)

// Optimal Lloyd-Max quantization centroids and decision thresholds for N(0, 1)
// (Max 1960, "Quantizing for Minimum Distortion", IEEE Trans. Info. Theory).
var (
	lloydCentroids1 = [2]float32{
		-0.79788456, 0.79788456,
	}

	lloydCentroids2 = [4]float32{
		-1.5104176, -0.4527800, 0.4527800, 1.5104176,
	}
	lloydThresh2 = [3]float32{
		-0.9815988, 0.0, 0.9815988,
	}

	lloydCentroids3 = [8]float32{
		-2.1519457, -1.3439093, -0.7560053, -0.2450942,
		0.2450942, 0.7560053, 1.3439093, 2.1519457,
	}
	lloydThresh3 = [7]float32{
		-1.7479275, -1.0499573, -0.5005497, 0.0,
		0.5005497, 1.0499573, 1.7479275,
	}

	lloydCentroids4 = [16]float32{
		-2.7326, -2.0690, -1.6180, -1.2562,
		-0.9423, -0.6568, -0.3880, -0.1284,
		0.1284, 0.3880, 0.6568, 0.9423,
		1.2562, 1.6180, 2.0690, 2.7326,
	}
	lloydThresh4 = [15]float32{
		-2.4008, -1.8435, -1.4371, -1.0993,
		-0.7996, -0.5224, -0.2582, 0.0,
		0.2582, 0.5224, 0.7996, 1.0993,
		1.4371, 1.8435, 2.4008,
	}
)

// RotatedOption configures a RotatedQuantizer or RotatedStore.
type RotatedOption func(*rotatedConfig)

type rotatedConfig struct {
	seed int64
}

// WithSeed sets the deterministic RNG seed for the random Hadamard sign flips.
// Default is 42.
func WithSeed(seed int64) RotatedOption {
	return func(c *rotatedConfig) { c.seed = seed }
}

// RotatedQuantizer implements Hadamard-Rotated Lloyd-Max Quantization
// (TurboQuant-style orthogonal preconditioning + optimal Gaussian quantization).
//
// Each vector is zero-padded to the next power of two P and rotated via two
// rounds of a randomized Fast Walsh-Hadamard Transform R(x) = H S2 H S1 x
// in O(P log P) time and O(P) memory (no training required). Because R is
// strictly orthogonal (R^T R = I), inner products and L2 distances are preserved
// exactly in rotated space while coordinate outliers are spread uniformly into
// near-Gaussian N(0, ||x||^2 / P) coordinates.
//
// Supported bit widths:
//   - 1 bit/dim: 32x compression vs float32 (bit-packed + L1 nibble LUT)
//   - 2 bits/dim: 16x compression vs float32 (2-bit packed + L1 pair LUT)
//   - 3 bits/dim: 10.7x compression vs float32 (3-bit packed)
//   - 4 bits/dim: 8x compression vs float32 (nibble-packed, ~0.996+ cosine)
type RotatedQuantizer struct {
	dims      int
	padDims   int
	bits      int
	seed      int64
	codeBytes int
	invSqrtP  float32
	sqrtP     float32
	signs1    []float32 // ±1 length padDims
	signs2    []float32 // ±1 length padDims
}

// NewRotatedQuantizer creates a deterministic Hadamard-rotated quantizer for
// vectors of length dims using bits in {1, 2, 3, 4} per padded dimension.
func NewRotatedQuantizer(dims, bits int, opts ...RotatedOption) (*RotatedQuantizer, error) {
	if dims <= 0 || dims > maxRotatedDims {
		return nil, fmt.Errorf("quantize: dims must be in [1,%d], got %d", maxRotatedDims, dims)
	}
	if bits < 1 || bits > 4 {
		return nil, fmt.Errorf("quantize: bits must be 1, 2, 3, or 4, got %d", bits)
	}
	cfg := rotatedConfig{seed: 42}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	pad := nextPow2(dims)
	if pad < 8 {
		// Minimum padded width 8 keeps byte packing uniform across 1/2/3/4 bits.
		pad = 8
	}
	rq := &RotatedQuantizer{
		dims:      dims,
		padDims:   pad,
		bits:      bits,
		seed:      cfg.seed,
		codeBytes: (pad*bits + 7) / 8,
		invSqrtP:  float32(1.0 / math.Sqrt(float64(pad))),
		sqrtP:     float32(math.Sqrt(float64(pad))),
		signs1:    makeSigns(pad, uint64(cfg.seed)^0x9e3779b97f4a7c15),
		signs2:    makeSigns(pad, uint64(cfg.seed)^0xbf58476d1ce4e5b9),
	}
	return rq, nil
}

// Dims returns the input vector dimensionality.
func (rq *RotatedQuantizer) Dims() int { return rq.dims }

// PaddedDims returns the internal power-of-two Hadamard width (>= Dims).
func (rq *RotatedQuantizer) PaddedDims() int { return rq.padDims }

// Bits returns the configured bits per dimension (1, 2, 3, or 4).
func (rq *RotatedQuantizer) Bits() int { return rq.bits }

// CodeBytes returns the packed byte size of one encoded vector.
func (rq *RotatedQuantizer) CodeBytes() int { return rq.codeBytes }

// Encode compresses v into a bit-packed code along with its optimal
// reconstruction scale and original L2 norm.
// Returns a zeroed code and zero scale/norm for mismatched or zero vectors.
func (rq *RotatedQuantizer) Encode(v vector.Vector) (code []byte, scale float32, norm float32) {
	code = make([]byte, rq.codeBytes)
	if len(v) != rq.dims {
		return code, 0, 0
	}
	norm = vector.Norm(v)
	if norm <= 0 || math.IsNaN(float64(norm)) || math.IsInf(float64(norm), 0) {
		return code, 0, 0
	}

	rot := make([]float32, rq.padDims)
	rq.rotateForward(rot, v)

	// Normalize rotated coordinates to unit variance N(0, 1).
	normFactor := rq.sqrtP / norm

	var dotZW, dotWW float64
	switch rq.bits {
	case 1:
		for i := 0; i < rq.padDims; i += 8 {
			var b byte
			for bit := 0; bit < 8; bit++ {
				z := rot[i+bit]
				var idx byte
				if z >= 0 {
					idx = 1
					b |= 1 << uint(bit)
				}
				c := float64(lloydCentroids1[idx])
				dotZW += float64(z) * c
				dotWW += c * c
			}
			code[i>>3] = b
		}
	case 2:
		for i := 0; i < rq.padDims; i += 4 {
			var b byte
			for j := 0; j < 4; j++ {
				z := rot[i+j]
				idx := quantize2(z * normFactor)
				b |= idx << uint(2*j)
				c := float64(lloydCentroids2[idx])
				dotZW += float64(z) * c
				dotWW += c * c
			}
			code[i>>2] = b
		}
	case 3:
		// Pack 8 x 3-bit codes into 3 bytes (24 bits).
		outPos := 0
		for i := 0; i < rq.padDims; i += 8 {
			var acc uint32
			for j := 0; j < 8; j++ {
				z := rot[i+j]
				idx := quantize3(z * normFactor)
				acc |= uint32(idx) << uint(3*j)
				c := float64(lloydCentroids3[idx])
				dotZW += float64(z) * c
				dotWW += c * c
			}
			code[outPos] = byte(acc)
			code[outPos+1] = byte(acc >> 8)
			code[outPos+2] = byte(acc >> 16)
			outPos += 3
		}
	case 4:
		for i := 0; i < rq.padDims; i += 2 {
			z0, z1 := rot[i], rot[i+1]
			i0 := quantize4(z0 * normFactor)
			i1 := quantize4(z1 * normFactor)
			code[i>>1] = i0 | (i1 << 4)
			c0 := float64(lloydCentroids4[i0])
			c1 := float64(lloydCentroids4[i1])
			dotZW += float64(z0)*c0 + float64(z1)*c1
			dotWW += c0*c0 + c1*c1
		}
	}

	// Optimal OLS scale minimizing ||rot - scale * centroids(code)||_2^2.
	if dotWW > 0 {
		scale = float32(dotZW / dotWW)
	}
	return code, scale, norm
}

// Decode reconstructs an approximate float32 vector of length Dims().
func (rq *RotatedQuantizer) Decode(code []byte, scale float32) vector.Vector {
	out := make(vector.Vector, rq.dims)
	if len(code) != rq.codeBytes || scale == 0 {
		return out
	}
	rot := make([]float32, rq.padDims)
	switch rq.bits {
	case 1:
		for i := 0; i < rq.padDims; i += 8 {
			b := code[i>>3]
			for bit := 0; bit < 8; bit++ {
				rot[i+bit] = lloydCentroids1[(b>>uint(bit))&1] * scale
			}
		}
	case 2:
		for i := 0; i < rq.padDims; i += 4 {
			b := code[i>>2]
			rot[i] = lloydCentroids2[b&3] * scale
			rot[i+1] = lloydCentroids2[(b>>2)&3] * scale
			rot[i+2] = lloydCentroids2[(b>>4)&3] * scale
			rot[i+3] = lloydCentroids2[(b>>6)&3] * scale
		}
	case 3:
		inPos := 0
		for i := 0; i < rq.padDims; i += 8 {
			acc := uint32(code[inPos]) | uint32(code[inPos+1])<<8 | uint32(code[inPos+2])<<16
			inPos += 3
			for j := 0; j < 8; j++ {
				rot[i+j] = lloydCentroids3[(acc>>uint(3*j))&7] * scale
			}
		}
	case 4:
		for i := 0; i < rq.padDims; i += 2 {
			b := code[i>>1]
			rot[i] = lloydCentroids4[b&0x0F] * scale
			rot[i+1] = lloydCentroids4[b>>4] * scale
		}
	}
	rq.rotateInverse(rot)
	copy(out, rot[:rq.dims])
	return out
}

// PreparedQuery holds a rotated query vector and precomputed L1-cache lookup
// tables for fast asymmetric distance computation against many encoded vectors.
type PreparedQuery struct {
	dims      int
	padDims   int
	bits      int
	codeBytes int
	qNorm     float32
	qNormSq   float32
	qInvNorm  float64
	rot       []float32
	// lut holds precomputed 4-bit nibble sums for 1-bit (4 dims/nibble) and
	// 2-bit (2 dims/nibble) codes so inner products need only 2 table lookups per byte.
	lut []float32
}

// PrepareQuery rotates query once and builds compact L1 lookup tables for
// repeated scoring against packed codes.
func (rq *RotatedQuantizer) PrepareQuery(query vector.Vector) *PreparedQuery {
	pq := &PreparedQuery{
		dims:      rq.dims,
		padDims:   rq.padDims,
		bits:      rq.bits,
		codeBytes: rq.codeBytes,
	}
	if len(query) != rq.dims {
		return pq
	}
	pq.qNorm = vector.Norm(query)
	if pq.qNorm <= 0 || math.IsNaN(float64(pq.qNorm)) || math.IsInf(float64(pq.qNorm), 0) {
		pq.qNorm = 0
		return pq
	}
	pq.qNormSq = pq.qNorm * pq.qNorm
	pq.qInvNorm = 1.0 / float64(pq.qNorm)
	pq.rot = make([]float32, rq.padDims)
	rq.rotateForward(pq.rot, query)

	switch rq.bits {
	case 1:
		// 4 dims per 4-bit nibble -> 2 nibbles per byte, 16 entries per nibble.
		nNibbles := rq.padDims / 4
		lut := make([]float32, nNibbles*16)
		c0, c1 := lloydCentroids1[0], lloydCentroids1[1]
		for g := 0; g < nNibbles; g++ {
			q0, q1, q2, q3 := pq.rot[4*g], pq.rot[4*g+1], pq.rot[4*g+2], pq.rot[4*g+3]
			base := g * 16
			for pat := 0; pat < 16; pat++ {
				var sum float32
				if pat&1 != 0 {
					sum += q0 * c1
				} else {
					sum += q0 * c0
				}
				if pat&2 != 0 {
					sum += q1 * c1
				} else {
					sum += q1 * c0
				}
				if pat&4 != 0 {
					sum += q2 * c1
				} else {
					sum += q2 * c0
				}
				if pat&8 != 0 {
					sum += q3 * c1
				} else {
					sum += q3 * c0
				}
				lut[base+pat] = sum
			}
		}
		pq.lut = lut

	case 2:
		// 2 dims per 4-bit nibble -> 2 nibbles per byte, 16 entries per nibble.
		nNibbles := rq.padDims / 2
		lut := make([]float32, nNibbles*16)
		for g := 0; g < nNibbles; g++ {
			q0, q1 := pq.rot[2*g], pq.rot[2*g+1]
			base := g * 16
			for pat := 0; pat < 16; pat++ {
				lut[base+pat] = q0*lloydCentroids2[pat&3] + q1*lloydCentroids2[pat>>2]
			}
		}
		pq.lut = lut
	}
	return pq
}

func (rq *RotatedQuantizer) preparedCompatible(pq *PreparedQuery, code []byte) bool {
	return pq != nil &&
		len(pq.rot) == rq.padDims &&
		pq.dims == rq.dims &&
		pq.bits == rq.bits &&
		pq.codeBytes == rq.codeBytes &&
		len(code) == rq.codeBytes
}

// DotPrepared estimates Dot(query, x) directly from a prepared query and a
// packed code without reconstructing x.
func (rq *RotatedQuantizer) DotPrepared(pq *PreparedQuery, code []byte, scale float32) float32 {
	if !rq.preparedCompatible(pq, code) || scale == 0 {
		return 0
	}
	return pq.rawDot(code) * scale
}

// CosineDistPrepared estimates CosineDist(query, x) directly in rotated space.
func (rq *RotatedQuantizer) CosineDistPrepared(pq *PreparedQuery, code []byte, scale, norm float32) float32 {
	if !rq.preparedCompatible(pq, code) || pq.qInvNorm == 0 || norm <= 0 || scale == 0 {
		return 1
	}
	dot := float64(pq.rawDot(code)) * float64(scale)
	c := float32(dot * pq.qInvNorm / float64(norm))
	if c > 1 {
		return 0
	}
	if c < -1 {
		return 2
	}
	return 1 - c
}

// EuclideanSqPrepared estimates squared L2 distance ||query - x||^2 in rotated space.
func (rq *RotatedQuantizer) EuclideanSqPrepared(pq *PreparedQuery, code []byte, scale, norm float32) float32 {
	if !rq.preparedCompatible(pq, code) {
		return 0
	}
	dot := pq.rawDot(code) * scale
	d2 := pq.qNormSq + norm*norm - 2*dot
	if d2 < 0 {
		return 0
	}
	return d2
}

// rawDot computes Σ pq.rot[j] * centroid(code[j]) using fast bit-packed loops.
func (pq *PreparedQuery) rawDot(code []byte) float32 {
	switch pq.bits {
	case 1, 2:
		// Both 1-bit and 2-bit use 2 nibbles per byte with a 16-entry LUT per nibble.
		nBytes := len(code)
		lut := pq.lut
		_ = code[nBytes-1]
		_ = lut[nBytes*32-1]
		var s0, s1, s2, s3 float32
		j := 0
		base := 0
		for ; j+4 <= nBytes; j += 4 {
			b0, b1, b2, b3 := code[j], code[j+1], code[j+2], code[j+3]
			s0 += lut[base+int(b0&0x0F)] + lut[base+16+int(b0>>4)]
			s1 += lut[base+32+int(b1&0x0F)] + lut[base+48+int(b1>>4)]
			s2 += lut[base+64+int(b2&0x0F)] + lut[base+80+int(b2>>4)]
			s3 += lut[base+96+int(b3&0x0F)] + lut[base+112+int(b3>>4)]
			base += 128
		}
		sum := (s0 + s1) + (s2 + s3)
		for ; j < nBytes; j++ {
			b := code[j]
			sum += lut[base+int(b&0x0F)] + lut[base+16+int(b>>4)]
			base += 32
		}
		return sum

	case 3:
		q := pq.rot
		c := &lloydCentroids3
		n := pq.padDims
		_ = q[n-1]
		_ = code[len(code)-1]
		var s0, s1, s2, s3 float32
		inPos := 0
		for i := 0; i < n; i += 8 {
			acc := uint32(code[inPos]) | uint32(code[inPos+1])<<8 | uint32(code[inPos+2])<<16
			inPos += 3
			s0 += q[i]*c[acc&7] + q[i+1]*c[(acc>>3)&7]
			s1 += q[i+2]*c[(acc>>6)&7] + q[i+3]*c[(acc>>9)&7]
			s2 += q[i+4]*c[(acc>>12)&7] + q[i+5]*c[(acc>>15)&7]
			s3 += q[i+6]*c[(acc>>18)&7] + q[i+7]*c[(acc>>21)&7]
		}
		return (s0 + s1) + (s2 + s3)

	case 4:
		q := pq.rot
		c := &lloydCentroids4
		nBytes := len(code)
		_ = q[nBytes*2-1]
		_ = code[nBytes-1]
		var s0, s1, s2, s3 float32
		j := 0
		k := 0
		for ; j+4 <= nBytes; j += 4 {
			b0, b1, b2, b3 := code[j], code[j+1], code[j+2], code[j+3]
			s0 += q[k]*c[b0&0x0F] + q[k+1]*c[b0>>4]
			s1 += q[k+2]*c[b1&0x0F] + q[k+3]*c[b1>>4]
			s2 += q[k+4]*c[b2&0x0F] + q[k+5]*c[b2>>4]
			s3 += q[k+6]*c[b3&0x0F] + q[k+7]*c[b3>>4]
			k += 8
		}
		sum := (s0 + s1) + (s2 + s3)
		for ; j < nBytes; j++ {
			b := code[j]
			sum += q[k]*c[b&0x0F] + q[k+1]*c[b>>4]
			k += 2
		}
		return sum
	}
	return 0
}

// rotateForward computes dst = H * diag(signs2) * H * diag(signs1) * pad(src).
func (rq *RotatedQuantizer) rotateForward(dst []float32, src vector.Vector) {
	p := rq.padDims
	s1 := rq.signs1
	s2 := rq.signs2
	_ = dst[p-1]
	_ = s1[p-1]
	_ = s2[p-1]
	for i := 0; i < rq.dims; i++ {
		dst[i] = src[i] * s1[i]
	}
	for i := rq.dims; i < p; i++ {
		dst[i] = 0
	}
	fwht(dst)
	inv := rq.invSqrtP
	for i := 0; i < p; i++ {
		dst[i] = dst[i] * inv * s2[i]
	}
	fwht(dst)
	for i := 0; i < p; i++ {
		dst[i] *= inv
	}
}

// rotateInverse computes the exact inverse of rotateForward in-place:
// x = diag(signs1) * H * diag(signs2) * H * x.
func (rq *RotatedQuantizer) rotateInverse(buf []float32) {
	p := rq.padDims
	s1 := rq.signs1
	s2 := rq.signs2
	inv := rq.invSqrtP
	_ = buf[p-1]
	_ = s1[p-1]
	_ = s2[p-1]
	fwht(buf)
	for i := 0; i < p; i++ {
		buf[i] = buf[i] * inv * s2[i]
	}
	fwht(buf)
	for i := 0; i < p; i++ {
		buf[i] = buf[i] * inv * s1[i]
	}
}

// fwht performs an unnormalized in-place Fast Walsh-Hadamard Transform.
// len(a) must be a power of 2 >= 8.
func fwht(a []float32) {
	n := len(a)
	_ = a[n-1]
	// Unrolled stages h=1, h=2, h=4 in a single pass per 8-element block for L1 locality.
	for i := 0; i < n; i += 8 {
		x0, x1, x2, x3 := a[i], a[i+1], a[i+2], a[i+3]
		x4, x5, x6, x7 := a[i+4], a[i+5], a[i+6], a[i+7]
		// h = 1
		t0, t1 := x0+x1, x0-x1
		t2, t3 := x2+x3, x2-x3
		t4, t5 := x4+x5, x4-x5
		t6, t7 := x6+x7, x6-x7
		// h = 2
		u0, u2 := t0+t2, t0-t2
		u1, u3 := t1+t3, t1-t3
		u4, u6 := t4+t6, t4-t6
		u5, u7 := t5+t7, t5-t7
		// h = 4
		a[i], a[i+4] = u0+u4, u0-u4
		a[i+1], a[i+5] = u1+u5, u1-u5
		a[i+2], a[i+6] = u2+u6, u2-u6
		a[i+3], a[i+7] = u3+u7, u3-u7
	}
	for h := 8; h < n; h <<= 1 {
		step := h << 1
		for i := 0; i < n; i += step {
			for j := i; j < i+h; j++ {
				x, y := a[j], a[j+h]
				a[j] = x + y
				a[j+h] = x - y
			}
		}
	}
}

func quantize2(x float32) byte {
	if x < lloydThresh2[1] {
		if x < lloydThresh2[0] {
			return 0
		}
		return 1
	}
	if x < lloydThresh2[2] {
		return 2
	}
	return 3
}

func quantize3(x float32) byte {
	// Binary decision tree (3 comparisons).
	if x < lloydThresh3[3] {
		if x < lloydThresh3[1] {
			if x < lloydThresh3[0] {
				return 0
			}
			return 1
		}
		if x < lloydThresh3[2] {
			return 2
		}
		return 3
	}
	if x < lloydThresh3[5] {
		if x < lloydThresh3[4] {
			return 4
		}
		return 5
	}
	if x < lloydThresh3[6] {
		return 6
	}
	return 7
}

func quantize4(x float32) byte {
	// Balanced binary decision tree (exactly 4 comparisons).
	if x < lloydThresh4[7] {
		if x < lloydThresh4[3] {
			if x < lloydThresh4[1] {
				if x < lloydThresh4[0] {
					return 0
				}
				return 1
			}
			if x < lloydThresh4[2] {
				return 2
			}
			return 3
		}
		if x < lloydThresh4[5] {
			if x < lloydThresh4[4] {
				return 4
			}
			return 5
		}
		if x < lloydThresh4[6] {
			return 6
		}
		return 7
	}
	if x < lloydThresh4[11] {
		if x < lloydThresh4[9] {
			if x < lloydThresh4[8] {
				return 8
			}
			return 9
		}
		if x < lloydThresh4[10] {
			return 10
		}
		return 11
	}
	if x < lloydThresh4[13] {
		if x < lloydThresh4[12] {
			return 12
		}
		return 13
	}
	if x < lloydThresh4[14] {
		return 14
	}
	return 15
}

func nextPow2(n int) int {
	p := 1
	for p < n {
		p <<= 1
	}
	return p
}

// makeSigns generates deterministic ±1 floats using SplitMix64.
func makeSigns(n int, seed uint64) []float32 {
	out := make([]float32, n)
	state := seed
	for i := 0; i < n; i++ {
		state += 0x9e3779b97f4a7c15
		z := state
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		z = z ^ (z >> 31)
		if z&1 == 0 {
			out[i] = 1
		} else {
			out[i] = -1
		}
	}
	return out
}

// RotatedStore is a high-compression packed vector store powered by
// Hadamard-Rotated Lloyd-Max Quantization (1, 2, 3, or 4 bits per dimension).
//
// Search scores directly against bit-packed codes in rotated space without
// reconstructing stored vectors, achieving 8x–32x memory reduction over float32
// while preserving strong top-k recall.
type RotatedStore struct {
	q      *RotatedQuantizer
	metric vector.Metric
	ids    []string
	codes  []byte    // packed row-major: len(ids) * q.codeBytes
	scales []float32 // per-vector OLS reconstruction scale
	norms  []float32 // per-vector original L2 norm
}

// NewRotatedStore creates an empty Hadamard-rotated quantized store.
// Supported metrics for direct rotated-space scoring are CosineDistance,
// DotProductSimilarity, and EuclideanDistance (other metrics fall back to
// reconstructing candidates).
func NewRotatedStore(dims, bits int, metric vector.Metric, opts ...RotatedOption) (*RotatedStore, error) {
	q, err := NewRotatedQuantizer(dims, bits, opts...)
	if err != nil {
		return nil, err
	}
	return &RotatedStore{q: q, metric: metric}, nil
}

// Add encodes v and appends it to the store. Mismatched lengths are ignored.
func (s *RotatedStore) Add(id string, v vector.Vector) {
	if len(v) != s.q.dims {
		return
	}
	code, scale, norm := s.q.Encode(v)
	s.ids = append(s.ids, id)
	s.codes = append(s.codes, code...)
	s.scales = append(s.scales, scale)
	s.norms = append(s.norms, norm)
}

// Len returns the number of stored vectors.
func (s *RotatedStore) Len() int { return len(s.ids) }

// Dims returns the vector dimensionality.
func (s *RotatedStore) Dims() int { return s.q.dims }

// Bits returns the quantization bit width (1, 2, 3, or 4).
func (s *RotatedStore) Bits() int { return s.q.bits }

// Metric returns the store's distance metric.
func (s *RotatedStore) Metric() vector.Metric { return s.metric }

// MemoryBytes returns the approximate byte footprint of the quantized vector
// payload (packed codes + per-vector scale & norm metadata).
func (s *RotatedStore) MemoryBytes() int {
	return len(s.codes) + len(s.scales)*4 + len(s.norms)*4
}

// Search returns the top-k approximate nearest neighbors with reconstructed
// vectors. For even faster search without reconstruction, use SearchIDs.
func (s *RotatedStore) Search(query vector.Vector, k int) []vector.SearchResult {
	hits := s.searchRaw(query, k)
	if len(hits) == 0 {
		return nil
	}
	cb := s.q.codeBytes
	out := make([]vector.SearchResult, len(hits))
	for i, h := range hits {
		code := s.codes[h.idx*cb : (h.idx+1)*cb]
		out[i] = vector.SearchResult{
			ID:       s.ids[h.idx],
			Distance: h.score,
			Vector:   s.q.Decode(code, s.scales[h.idx]),
		}
	}
	return out
}

// SearchIDs returns the top-k approximate nearest neighbor IDs and distances
// without reconstructing any vectors.
func (s *RotatedStore) SearchIDs(query vector.Vector, k int) []vector.SearchHit {
	hits := s.searchRaw(query, k)
	if len(hits) == 0 {
		return nil
	}
	out := make([]vector.SearchHit, len(hits))
	for i, h := range hits {
		out[i] = vector.SearchHit{ID: s.ids[h.idx], Distance: h.score}
	}
	return out
}

func (s *RotatedStore) searchRaw(query vector.Vector, k int) []scoredIdx {
	n := len(s.ids)
	if k <= 0 || n == 0 {
		return nil
	}
	if k > n {
		k = n
	}
	if len(query) != s.q.dims {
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

	asc := s.metric.Ascending()
	cb := s.q.codeBytes
	codes := s.codes
	scales := s.scales
	norms := s.norms
	heap := make([]scoredIdx, 0, k)

	switch s.metric {
	case vector.CosineDistance:
		pq := s.q.PrepareQuery(query)
		if pq.qInvNorm == 0 {
			for i := 0; i < k; i++ {
				heap = append(heap, scoredIdx{idx: i, score: 1})
			}
			return heap
		}
		for i := 0; i < n; i++ {
			norm := norms[i]
			scale := scales[i]
			var score float32
			if norm == 0 || scale == 0 {
				score = 1
			} else {
				dot := float64(pq.rawDot(codes[i*cb:(i+1)*cb])) * float64(scale)
				c := float32(dot * pq.qInvNorm / float64(norm))
				if c > 1 {
					c = 1
				} else if c < -1 {
					c = -1
				}
				score = 1 - c
			}
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, true)
		}

	case vector.DotProductSimilarity:
		pq := s.q.PrepareQuery(query)
		for i := 0; i < n; i++ {
			scale := scales[i]
			var score float32
			if scale != 0 {
				score = pq.rawDot(codes[i*cb:(i+1)*cb]) * scale
			}
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, false)
		}

	case vector.EuclideanDistance:
		pq := s.q.PrepareQuery(query)
		qNormSq := pq.qNormSq
		for i := 0; i < n; i++ {
			norm := norms[i]
			scale := scales[i]
			var dot float32
			if scale != 0 {
				dot = pq.rawDot(codes[i*cb:(i+1)*cb]) * scale
			}
			d2 := qNormSq + norm*norm - 2*dot
			if d2 < 0 {
				d2 = 0
			}
			heap = pushHeapQ(heap, k, scoredIdx{i, d2}, true)
		}
		for i := range heap {
			heap[i].score = float32(math.Sqrt(float64(heap[i].score)))
		}

	default:
		// Non-inner-product metrics (Manhattan, Chebyshev, Hamming): decode per row.
		for i := 0; i < n; i++ {
			rec := s.q.Decode(codes[i*cb:(i+1)*cb], scales[i])
			score := vector.Distance(query, rec, s.metric)
			heap = pushHeapQ(heap, k, scoredIdx{i, score}, asc)
		}
	}

	sort.Slice(heap, func(i, j int) bool {
		return worseQ(heap[j], heap[i], asc)
	})
	return heap
}

// Compact binary persistence for RotatedStore (magic "GVQT" v1).
const (
	gvqtHeaderSize  = 32
	gvqtVersion     = uint8(1)
	maxRotatedVecs  = 1 << 28
	maxRotatedDims  = 1 << 20
	maxRotatedIDLen = 16 << 20
	maxRotatedBytes = 1 << 32
)

// WriteTo encodes the RotatedStore into a compact binary stream onto w.
func (s *RotatedStore) WriteTo(w io.Writer) (int64, error) {
	cw := &countingWriterQ{w: w}
	bw := bufio.NewWriterSize(cw, 64*1024)

	var hdr [gvqtHeaderSize]byte
	hdr[0], hdr[1], hdr[2], hdr[3] = 'G', 'V', 'Q', 'T'
	hdr[4] = gvqtVersion
	hdr[5] = uint8(s.q.bits)
	hdr[6] = uint8(s.metric)
	binary.LittleEndian.PutUint32(hdr[8:12], uint32(s.q.dims))
	binary.LittleEndian.PutUint64(hdr[12:20], uint64(s.q.seed))
	binary.LittleEndian.PutUint64(hdr[20:28], uint64(len(s.ids)))
	if _, err := bw.Write(hdr[:]); err != nil {
		return cw.n, err
	}

	var u32 [4]byte
	for _, id := range s.ids {
		binary.LittleEndian.PutUint32(u32[:], uint32(len(id)))
		if _, err := bw.Write(u32[:]); err != nil {
			return cw.n, err
		}
		if _, err := bw.WriteString(id); err != nil {
			return cw.n, err
		}
	}
	for i := range s.ids {
		binary.LittleEndian.PutUint32(u32[:], math.Float32bits(s.scales[i]))
		if _, err := bw.Write(u32[:]); err != nil {
			return cw.n, err
		}
		binary.LittleEndian.PutUint32(u32[:], math.Float32bits(s.norms[i]))
		if _, err := bw.Write(u32[:]); err != nil {
			return cw.n, err
		}
	}
	if len(s.codes) > 0 {
		if _, err := bw.Write(s.codes); err != nil {
			return cw.n, err
		}
	}
	if err := bw.Flush(); err != nil {
		return cw.n, err
	}
	return cw.n, nil
}

// ReadFrom decodes a RotatedStore from r, replacing existing data only on success.
func (s *RotatedStore) ReadFrom(r io.Reader) (int64, error) {
	cr := &countingReaderQ{r: r}
	br := bufio.NewReaderSize(cr, 64*1024)

	var hdr [gvqtHeaderSize]byte
	if _, err := io.ReadFull(br, hdr[:]); err != nil {
		return cr.n, fmt.Errorf("quantize: header: %w", err)
	}
	if hdr[0] != 'G' || hdr[1] != 'V' || hdr[2] != 'Q' || hdr[3] != 'T' {
		return cr.n, errors.New("quantize: corrupt rotated store: invalid magic")
	}
	if hdr[4] != gvqtVersion {
		return cr.n, fmt.Errorf("quantize: unsupported rotated store version %d", hdr[4])
	}
	bits := int(hdr[5])
	metric := vector.Metric(hdr[6])
	if metric < vector.CosineDistance || metric > vector.HammingDistance {
		return cr.n, fmt.Errorf("quantize: corrupt rotated store: unknown metric %d", metric)
	}
	dims := int(binary.LittleEndian.Uint32(hdr[8:12]))
	seed := int64(binary.LittleEndian.Uint64(hdr[12:20]))
	countU64 := binary.LittleEndian.Uint64(hdr[20:28])
	if dims <= 0 || dims > maxRotatedDims {
		return cr.n, fmt.Errorf("quantize: corrupt rotated store: invalid dims %d", dims)
	}
	if countU64 > maxRotatedVecs {
		return cr.n, fmt.Errorf("quantize: corrupt rotated store: count %d exceeds limit", countU64)
	}
	q, err := NewRotatedQuantizer(dims, bits, WithSeed(seed))
	if err != nil {
		return cr.n, err
	}
	n := int(countU64)
	if n > 0 && uint64(n) > maxRotatedBytes/uint64(q.codeBytes) {
		return cr.n, errors.New("quantize: corrupt rotated store: code size overflow")
	}

	// Cap initial preallocation so crafted headers cannot OOM before hitting EOF.
	initCap := n
	if initCap > 4096 {
		initCap = 4096
	}
	ids := make([]string, 0, initCap)
	var u32 [4]byte
	var idBuf []byte
	for i := 0; i < n; i++ {
		if _, err := io.ReadFull(br, u32[:]); err != nil {
			return cr.n, fmt.Errorf("quantize: id[%d] len: %w", i, err)
		}
		slen := binary.LittleEndian.Uint32(u32[:])
		if slen > maxRotatedIDLen {
			return cr.n, fmt.Errorf("quantize: id[%d] len %d exceeds limit", i, slen)
		}
		if slen == 0 {
			ids = append(ids, "")
			continue
		}
		if slen <= 65536 {
			if cap(idBuf) < int(slen) {
				idBuf = make([]byte, slen)
			} else {
				idBuf = idBuf[:slen]
			}
			if _, err := io.ReadFull(br, idBuf); err != nil {
				return cr.n, fmt.Errorf("quantize: id[%d]: %w", i, err)
			}
			ids = append(ids, string(idBuf))
		} else {
			b, err := io.ReadAll(io.LimitReader(br, int64(slen)))
			if err != nil {
				return cr.n, fmt.Errorf("quantize: id[%d]: %w", i, err)
			}
			if len(b) != int(slen) {
				return cr.n, fmt.Errorf("quantize: id[%d]: %w", i, io.ErrUnexpectedEOF)
			}
			ids = append(ids, string(b))
		}
	}

	scales := make([]float32, 0, initCap)
	norms := make([]float32, 0, initCap)
	for i := 0; i < n; i++ {
		if _, err := io.ReadFull(br, u32[:]); err != nil {
			return cr.n, fmt.Errorf("quantize: scale[%d]: %w", i, err)
		}
		sc := math.Float32frombits(binary.LittleEndian.Uint32(u32[:]))
		if math.IsNaN(float64(sc)) || math.IsInf(float64(sc), 0) {
			return cr.n, fmt.Errorf("quantize: corrupt scale[%d]: non-finite", i)
		}
		if _, err := io.ReadFull(br, u32[:]); err != nil {
			return cr.n, fmt.Errorf("quantize: norm[%d]: %w", i, err)
		}
		nm := math.Float32frombits(binary.LittleEndian.Uint32(u32[:]))
		if nm < 0 || math.IsNaN(float64(nm)) || math.IsInf(float64(nm), 0) {
			return cr.n, fmt.Errorf("quantize: corrupt norm[%d]: invalid value", i)
		}
		scales = append(scales, sc)
		norms = append(norms, nm)
	}

	totalCodeBytes := n * q.codeBytes
	initCodeCap := totalCodeBytes
	if initCodeCap > 65536 {
		initCodeCap = 65536
	}
	codes := make([]byte, 0, initCodeCap)
	var chunk [65536]byte
	for rem := totalCodeBytes; rem > 0; {
		m := rem
		if m > len(chunk) {
			m = len(chunk)
		}
		if _, err := io.ReadFull(br, chunk[:m]); err != nil {
			return cr.n, fmt.Errorf("quantize: codes: %w", err)
		}
		codes = append(codes, chunk[:m]...)
		rem -= m
	}

	s.q = q
	s.metric = metric
	s.ids = ids
	s.scales = scales
	s.norms = norms
	s.codes = codes
	return cr.n, nil
}

// Save writes the RotatedStore to path in compact binary format.
func (s *RotatedStore) Save(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	_, err = s.WriteTo(f)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

// Load restores the RotatedStore from a file written by Save.
func (s *RotatedStore) Load(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	_, err = s.ReadFrom(f)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

type countingWriterQ struct {
	w io.Writer
	n int64
}

func (c *countingWriterQ) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += int64(n)
	return n, err
}

type countingReaderQ struct {
	r io.Reader
	n int64
}

func (c *countingReaderQ) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}
