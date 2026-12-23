package vector

import (
	"bufio"
	"bytes"
	"compress/flate"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
)

// BinaryEncoding selects the vector payload encoding for the compact GVEC binary format.
type BinaryEncoding uint8

const (
	// BinaryRaw stores packed little-endian IEEE-754 float32 values (4 bytes/dim).
	// Lossless and ~7x faster to encode/decode than gob with zero reflection.
	BinaryRaw BinaryEncoding = iota

	// BinaryByteShuffle transposes float32 values into 4 byte planes (grouping
	// sign/exponent bytes separately from mantissa bytes) and compresses each
	// block with flate. 100% bit-exact lossless with smaller files than raw or gob.
	BinaryByteShuffle

	// BinaryFloat16 encodes each float32 as IEEE-754 binary16 half-precision
	// (2 bytes/dim, 2x smaller than raw / ~2.9x smaller than gob).
	// Preserves cosine similarity to >0.99999 for standard embeddings.
	BinaryFloat16
)

// String returns the canonical lowercase name of the binary encoding.
func (e BinaryEncoding) String() string {
	switch e {
	case BinaryRaw:
		return "raw"
	case BinaryByteShuffle:
		return "byte-shuffle"
	case BinaryFloat16:
		return "float16"
	default:
		return "unknown"
	}
}

const (
	gvecMagic0 = 'G'
	gvecMagic1 = 'V'
	gvecMagic2 = 'E'
	gvecMagic3 = 'C'

	gvecVersion    uint8 = 1
	gvecHeaderSize       = 24

	gvecFlagUniform uint8 = 1 << 0
	gvecFlagHasMeta uint8 = 1 << 1
	gvecFlagMask          = gvecFlagUniform | gvecFlagHasMeta

	// Streaming block size (in float32 elements) for BinaryByteShuffle & chunked reads.
	shuffleBlockFloats = 16384 // 64 KiB raw per block

	// Defensive bounds against corrupt/crafted streams causing OOM.
	maxBinaryVectors    = 1 << 28 // 268M vectors
	maxBinaryFloats     = 1 << 31 // 8 GiB float32 payload
	maxBinaryStringLen  = 16 << 20
	maxBinaryMetaFields = 1 << 16
	maxBinaryBlockBytes = shuffleBlockFloats*4 + 4096

	// Cap initial preallocation from untrusted header counts so a tiny crafted
	// header claiming millions of vectors fails at EOF without allocating GBs.
	maxInitCapVecs   = 4096
	maxInitCapFloats = 65536
	maxInitCapStr    = 65536
)

func validMetric(m Metric) bool {
	return m >= CosineDistance && m <= HammingDistance
}

// Float32ToFloat16 converts a float32 to IEEE-754 binary16 (half-precision)
// using round-to-nearest-even.
func Float32ToFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF)
	mant := bits & 0x007FFFFF

	if exp == 0xFF {
		if mant != 0 {
			// Quiet NaN, preserving sign and payload bits.
			return sign | 0x7E00 | uint16(mant>>13)
		}
		return sign | 0x7C00
	}

	e := exp - 127
	if e > 15 {
		return sign | 0x7C00
	}
	if e >= -14 {
		// Normal half-precision.
		m10 := mant >> 13
		rem := mant & 0x1FFF
		if rem > 0x1000 || (rem == 0x1000 && (m10&1) != 0) {
			m10++
			if m10 == 0x0400 {
				m10 = 0
				e++
				if e > 15 {
					return sign | 0x7C00
				}
			}
		}
		return sign | uint16(e+15)<<10 | uint16(m10)
	}
	if e >= -25 {
		// Subnormal half-precision (or rounds up to smallest normal).
		full := uint32(0x00800000) | mant
		shift := uint(-14-e) + 13
		m10 := full >> shift
		halfBit := uint32(1) << (shift - 1)
		rem := full & ((uint32(1) << shift) - 1)
		if rem > halfBit || (rem == halfBit && (m10&1) != 0) {
			m10++
		}
		return sign | uint16(m10)
	}
	return sign
}

// Float16ToFloat32 converts an IEEE-754 binary16 half-precision value to float32.
func Float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x03FF)

	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal: normalize mantissa.
		e := uint32(127 - 14)
		for (mant & 0x0400) == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x03FF
		return math.Float32frombits(sign | (e << 23) | (mant << 13))
	case 0x1F:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}
		return math.Float32frombits(sign | 0x7FC00000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

// WriteBinaryTo encodes the store in the compact GVEC binary format onto w.
func (s *Store) WriteBinaryTo(w io.Writer, enc BinaryEncoding) (int64, error) {
	if enc > BinaryFloat16 {
		return 0, fmt.Errorf("vector: unsupported binary encoding %d", enc)
	}
	if !validMetric(s.metric) {
		return 0, fmt.Errorf("vector: unsupported metric %d", s.metric)
	}
	cw := &countingWriter{w: w}
	bw := bufio.NewWriterSize(cw, 64*1024)

	n := len(s.vectors)
	uniform := n == 0 || (s.packedOK && len(s.packed) == n*s.dims)
	dims := 0
	if uniform && n > 0 {
		dims = s.dims
	}
	hasMeta := hasAnyMeta(s.meta)

	var flags uint8
	if uniform {
		flags |= gvecFlagUniform
	}
	if hasMeta {
		flags |= gvecFlagHasMeta
	}

	var hdr [gvecHeaderSize]byte
	hdr[0], hdr[1], hdr[2], hdr[3] = gvecMagic0, gvecMagic1, gvecMagic2, gvecMagic3
	hdr[4] = gvecVersion
	hdr[5] = uint8(enc)
	hdr[6] = flags
	hdr[7] = uint8(s.metric)
	binary.LittleEndian.PutUint64(hdr[8:16], uint64(n))
	binary.LittleEndian.PutUint64(hdr[16:24], uint64(dims))
	if _, err := bw.Write(hdr[:]); err != nil {
		return cw.n, err
	}

	var u32 [4]byte
	for i, id := range s.ids {
		if len(id) > maxBinaryStringLen {
			return cw.n, fmt.Errorf("vector: id[%d] length %d exceeds limit", i, len(id))
		}
		binary.LittleEndian.PutUint32(u32[:], uint32(len(id)))
		if _, err := bw.Write(u32[:]); err != nil {
			return cw.n, err
		}
		if _, err := bw.WriteString(id); err != nil {
			return cw.n, err
		}
	}

	if hasMeta {
		for i := 0; i < n; i++ {
			var m map[string]string
			if i < len(s.meta) {
				m = s.meta[i]
			}
			if len(m) > maxBinaryMetaFields {
				return cw.n, fmt.Errorf("vector: meta[%d] has %d keys (exceeds limit)", i, len(m))
			}
			binary.LittleEndian.PutUint32(u32[:], uint32(len(m)))
			if _, err := bw.Write(u32[:]); err != nil {
				return cw.n, err
			}
			if len(m) == 0 {
				continue
			}
			keys := make([]string, 0, len(m))
			for k := range m {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				v := m[k]
				if len(k) > maxBinaryStringLen || len(v) > maxBinaryStringLen {
					return cw.n, fmt.Errorf("vector: meta[%d] entry exceeds string length limit", i)
				}
				binary.LittleEndian.PutUint32(u32[:], uint32(len(k)))
				if _, err := bw.Write(u32[:]); err != nil {
					return cw.n, err
				}
				if _, err := bw.WriteString(k); err != nil {
					return cw.n, err
				}
				binary.LittleEndian.PutUint32(u32[:], uint32(len(v)))
				if _, err := bw.Write(u32[:]); err != nil {
					return cw.n, err
				}
				if _, err := bw.WriteString(v); err != nil {
					return cw.n, err
				}
			}
		}
	}

	if uniform {
		if n > 0 && dims > 0 {
			if err := writeFloatSlice(bw, s.packed, enc); err != nil {
				return cw.n, err
			}
		}
	} else {
		for i, v := range s.vectors {
			if uint64(len(v)) > maxBinaryFloats {
				return cw.n, fmt.Errorf("vector: vec[%d] length %d exceeds limit", i, len(v))
			}
			binary.LittleEndian.PutUint32(u32[:], uint32(len(v)))
			if _, err := bw.Write(u32[:]); err != nil {
				return cw.n, err
			}
			if len(v) > 0 {
				if err := writeFloatSlice(bw, v, enc); err != nil {
					return cw.n, err
				}
			}
		}
	}

	if err := bw.Flush(); err != nil {
		return cw.n, err
	}
	return cw.n, nil
}

// ReadBinaryFrom decodes a GVEC binary store from r, replacing existing data.
// On any error (corrupt header, truncated stream, invalid bounds), existing
// store contents are left unchanged. Memory is grown incrementally as data is
// read so crafted headers cannot trigger upfront OOM allocations.
func (s *Store) ReadBinaryFrom(r io.Reader) (int64, error) {
	cr := &countingReader{r: r}
	br := bufio.NewReaderSize(cr, 64*1024)

	var hdr [gvecHeaderSize]byte
	if _, err := io.ReadFull(br, hdr[:]); err != nil {
		return cr.n, fmt.Errorf("vector: binary header: %w", err)
	}
	if hdr[0] != gvecMagic0 || hdr[1] != gvecMagic1 || hdr[2] != gvecMagic2 || hdr[3] != gvecMagic3 {
		return cr.n, errors.New("vector: corrupt binary store: invalid magic")
	}
	if hdr[4] != gvecVersion {
		return cr.n, fmt.Errorf("vector: unsupported binary store version %d", hdr[4])
	}
	enc := BinaryEncoding(hdr[5])
	if enc > BinaryFloat16 {
		return cr.n, fmt.Errorf("vector: unsupported binary encoding %d", enc)
	}
	flags := hdr[6]
	if flags&^gvecFlagMask != 0 {
		return cr.n, fmt.Errorf("vector: corrupt binary store: unknown flags 0x%x", flags)
	}
	metric := Metric(hdr[7])
	if !validMetric(metric) {
		return cr.n, fmt.Errorf("vector: corrupt binary store: unknown metric %d", metric)
	}
	countU64 := binary.LittleEndian.Uint64(hdr[8:16])
	dimsU64 := binary.LittleEndian.Uint64(hdr[16:24])
	if countU64 > maxBinaryVectors {
		return cr.n, fmt.Errorf("vector: corrupt binary store: vector count %d exceeds limit", countU64)
	}
	n := int(countU64)
	uniform := flags&gvecFlagUniform != 0
	hasMeta := flags&gvecFlagHasMeta != 0

	var dims int
	if uniform {
		if dimsU64 > maxBinaryFloats {
			return cr.n, fmt.Errorf("vector: corrupt binary store: dims %d exceeds limit", dimsU64)
		}
		dims = int(dimsU64)
		if n > 0 && dims > 0 && uint64(n) > maxBinaryFloats/uint64(dims) {
			return cr.n, errors.New("vector: corrupt binary store: total float count overflows limit")
		}
	} else if dimsU64 != 0 {
		return cr.n, fmt.Errorf("vector: corrupt binary store: non-uniform store has nonzero dims %d", dimsU64)
	}

	initCap := n
	if initCap > maxInitCapVecs {
		initCap = maxInitCapVecs
	}

	var strScratch []byte
	ids := make([]string, 0, initCap)
	for i := 0; i < n; i++ {
		id, err := readLenString(br, &strScratch)
		if err != nil {
			return cr.n, fmt.Errorf("vector: binary id[%d]: %w", i, err)
		}
		ids = append(ids, id)
	}

	var meta []map[string]string
	if hasMeta {
		meta = make([]map[string]string, 0, initCap)
		for i := 0; i < n; i++ {
			kcount, err := readUint32(br)
			if err != nil {
				return cr.n, fmt.Errorf("vector: binary meta[%d]: %w", i, err)
			}
			if kcount > maxBinaryMetaFields {
				return cr.n, fmt.Errorf("vector: corrupt binary store: meta[%d] has %d keys", i, kcount)
			}
			if kcount == 0 {
				meta = append(meta, nil)
				continue
			}
			mcap := int(kcount)
			if mcap > 64 {
				mcap = 64
			}
			m := make(map[string]string, mcap)
			for j := uint32(0); j < kcount; j++ {
				k, err := readLenString(br, &strScratch)
				if err != nil {
					return cr.n, fmt.Errorf("vector: binary meta[%d] key: %w", i, err)
				}
				v, err := readLenString(br, &strScratch)
				if err != nil {
					return cr.n, fmt.Errorf("vector: binary meta[%d] val: %w", i, err)
				}
				m[k] = v
			}
			meta = append(meta, m)
		}
	}

	vectors := make([]Vector, 0, initCap)
	var packed []float32
	if uniform {
		total := n * dims
		if total > 0 {
			var err error
			packed, err = readFloatSliceChunked(br, total, enc)
			if err != nil {
				return cr.n, fmt.Errorf("vector: binary payload: %w", err)
			}
			vectors = make([]Vector, n)
			for i := 0; i < n; i++ {
				vectors[i] = Vector(packed[i*dims : (i+1)*dims : (i+1)*dims])
			}
		} else {
			vectors = make([]Vector, n)
			for i := 0; i < n; i++ {
				vectors[i] = Vector{}
			}
		}
	} else {
		var totalRead uint64
		for i := 0; i < n; i++ {
			vlen, err := readUint32(br)
			if err != nil {
				return cr.n, fmt.Errorf("vector: binary vec[%d] len: %w", i, err)
			}
			totalRead += uint64(vlen)
			if totalRead > maxBinaryFloats {
				return cr.n, errors.New("vector: corrupt binary store: total float count exceeds limit")
			}
			var v Vector
			if vlen > 0 {
				raw, err := readFloatSliceChunked(br, int(vlen), enc)
				if err != nil {
					return cr.n, fmt.Errorf("vector: binary vec[%d]: %w", i, err)
				}
				v = Vector(raw)
			} else {
				v = Vector{}
			}
			vectors = append(vectors, v)
		}
	}

	// Build auxiliary structures before mutating s so restore is all-or-nothing.
	byID := make(map[string]int, n)
	norms2 := make([]float32, n)
	invNorms := make([]float64, n)
	for i := 0; i < n; i++ {
		if _, exists := byID[ids[i]]; !exists {
			byID[ids[i]] = i
		}
		n2 := dotSelf(vectors[i])
		norms2[i] = n2
		invNorms[i] = invNormFromSq(n2)
	}

	s.vectors = vectors
	s.ids = ids
	s.metric = metric
	s.meta = meta
	s.byID = byID
	s.norms2 = norms2
	s.invNorms = invNorms
	if uniform {
		s.packed = packed
		s.dims = dims
		s.packedOK = true
	} else {
		s.packed = nil
		s.dims = 0
		s.packedOK = false
		s.repackIfUniform()
	}
	return cr.n, nil
}

// SaveBinary writes the store to path in the compact GVEC binary format.
func (s *Store) SaveBinary(path string, enc BinaryEncoding) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	_, err = s.WriteBinaryTo(f, enc)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

// SaveBinaryAtomic writes the store in GVEC binary format to a unique temp
// file in the same directory, fsyncs, and atomically renames onto path.
func (s *Store) SaveBinaryAtomic(path string, enc BinaryEncoding) error {
	dir := filepath.Dir(path)
	f, err := os.CreateTemp(dir, ".gvec-*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	_, err = s.WriteBinaryTo(f, enc)
	if err == nil {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// LoadBinary restores the store from a GVEC binary file written by SaveBinary.
// Existing data is replaced only if decoding succeeds.
func (s *Store) LoadBinary(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	_, err = s.ReadBinaryFrom(f)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

func writeFloatSlice(w *bufio.Writer, vals []float32, enc BinaryEncoding) error {
	switch enc {
	case BinaryRaw:
		const chunk = 4096
		var buf [chunk * 4]byte
		for off := 0; off < len(vals); off += chunk {
			end := off + chunk
			if end > len(vals) {
				end = len(vals)
			}
			slice := vals[off:end]
			for i, v := range slice {
				binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
			}
			if _, err := w.Write(buf[:len(slice)*4]); err != nil {
				return err
			}
		}
		return nil

	case BinaryFloat16:
		const chunk = 4096
		var buf [chunk * 2]byte
		for off := 0; off < len(vals); off += chunk {
			end := off + chunk
			if end > len(vals) {
				end = len(vals)
			}
			slice := vals[off:end]
			for i, v := range slice {
				binary.LittleEndian.PutUint16(buf[i*2:], Float32ToFloat16(v))
			}
			if _, err := w.Write(buf[:len(slice)*2]); err != nil {
				return err
			}
		}
		return nil

	case BinaryByteShuffle:
		return writeByteShuffledFloats(w, vals)

	default:
		return fmt.Errorf("vector: unsupported binary encoding %d", enc)
	}
}

// writeByteShuffledFloats transposes each block of float32s into 4 byte planes
// (MSB/sign+exponent first, LSB mantissa last) and flate-compresses each block.
func writeByteShuffledFloats(w *bufio.Writer, vals []float32) error {
	planeBuf := make([]byte, shuffleBlockFloats*4)
	var compBuf bytes.Buffer
	compBuf.Grow(shuffleBlockFloats * 4)
	fw, err := flate.NewWriter(&compBuf, flate.BestSpeed)
	if err != nil {
		return err
	}
	var u32 [4]byte

	for off := 0; off < len(vals); off += shuffleBlockFloats {
		end := off + shuffleBlockFloats
		if end > len(vals) {
			end = len(vals)
		}
		blk := vals[off:end]
		m := len(blk)
		p0 := planeBuf[0:m]
		p1 := planeBuf[m : 2*m]
		p2 := planeBuf[2*m : 3*m]
		p3 := planeBuf[3*m : 4*m]
		_ = p3[m-1]
		for i, v := range blk {
			b := math.Float32bits(v)
			p0[i] = byte(b >> 24)
			p1[i] = byte(b >> 16)
			p2[i] = byte(b >> 8)
			p3[i] = byte(b)
		}

		compBuf.Reset()
		fw.Reset(&compBuf)
		if _, err := fw.Write(planeBuf[:4*m]); err != nil {
			return err
		}
		if err := fw.Close(); err != nil {
			return err
		}
		compressed := compBuf.Bytes()
		binary.LittleEndian.PutUint32(u32[:], uint32(len(compressed)))
		if _, err := w.Write(u32[:]); err != nil {
			return err
		}
		if _, err := w.Write(compressed); err != nil {
			return err
		}
	}
	return nil
}

// readFloatSliceChunked reads total float32 values in bounded chunks so a
// truncated stream with a huge header count never allocates gigabytes upfront.
func readFloatSliceChunked(r *bufio.Reader, total int, enc BinaryEncoding) ([]float32, error) {
	initCap := total
	if initCap > maxInitCapFloats {
		initCap = maxInitCapFloats
	}
	out := make([]float32, 0, initCap)

	switch enc {
	case BinaryRaw:
		const chunk = 4096
		var rawBuf [chunk * 4]byte
		var tmp [chunk]float32
		for rem := total; rem > 0; {
			m := rem
			if m > chunk {
				m = chunk
			}
			raw := rawBuf[:m*4]
			if _, err := io.ReadFull(r, raw); err != nil {
				return nil, err
			}
			for i := 0; i < m; i++ {
				tmp[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			}
			out = append(out, tmp[:m]...)
			rem -= m
		}
		return out, nil

	case BinaryFloat16:
		const chunk = 4096
		var rawBuf [chunk * 2]byte
		var tmp [chunk]float32
		for rem := total; rem > 0; {
			m := rem
			if m > chunk {
				m = chunk
			}
			raw := rawBuf[:m*2]
			if _, err := io.ReadFull(r, raw); err != nil {
				return nil, err
			}
			for i := 0; i < m; i++ {
				tmp[i] = Float16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
			}
			out = append(out, tmp[:m]...)
			rem -= m
		}
		return out, nil

	case BinaryByteShuffle:
		planeBuf := make([]byte, shuffleBlockFloats*4)
		tmp := make([]float32, shuffleBlockFloats)
		var compBuf []byte
		var extra [1]byte
		for rem := total; rem > 0; {
			m := rem
			if m > shuffleBlockFloats {
				m = shuffleBlockFloats
			}
			compLen, err := readUint32(r)
			if err != nil {
				return nil, err
			}
			if compLen == 0 || int(compLen) > maxBinaryBlockBytes {
				return nil, fmt.Errorf("corrupt byte-shuffle block length %d", compLen)
			}
			if cap(compBuf) < int(compLen) {
				compBuf = make([]byte, compLen)
			} else {
				compBuf = compBuf[:compLen]
			}
			if _, err := io.ReadFull(r, compBuf); err != nil {
				return nil, err
			}
			fr := flate.NewReader(bytes.NewReader(compBuf))
			planes := planeBuf[:4*m]
			_, err = io.ReadFull(fr, planes)
			if err == nil {
				if nExtra, _ := fr.Read(extra[:]); nExtra > 0 {
					err = errors.New("corrupt byte-shuffle block: trailing decompressed data")
				}
			}
			cerr := fr.Close()
			if err != nil {
				return nil, err
			}
			if cerr != nil {
				return nil, cerr
			}

			p0 := planes[0:m]
			p1 := planes[m : 2*m]
			p2 := planes[2*m : 3*m]
			p3 := planes[3*m : 4*m]
			_ = p3[m-1]
			for i := 0; i < m; i++ {
				bits := uint32(p0[i])<<24 | uint32(p1[i])<<16 | uint32(p2[i])<<8 | uint32(p3[i])
				tmp[i] = math.Float32frombits(bits)
			}
			out = append(out, tmp[:m]...)
			rem -= m
		}
		return out, nil

	default:
		return nil, fmt.Errorf("vector: unsupported binary encoding %d", enc)
	}
}

func readUint32(r *bufio.Reader) (uint32, error) {
	var b [4]byte
	if _, err := io.ReadFull(r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func readLenString(r *bufio.Reader, scratch *[]byte) (string, error) {
	n, err := readUint32(r)
	if err != nil {
		return "", err
	}
	if n > maxBinaryStringLen {
		return "", fmt.Errorf("string length %d exceeds limit", n)
	}
	if n == 0 {
		return "", nil
	}
	if n <= maxInitCapStr {
		if cap(*scratch) < int(n) {
			*scratch = make([]byte, n)
		} else {
			*scratch = (*scratch)[:n]
		}
		if _, err := io.ReadFull(r, *scratch); err != nil {
			return "", err
		}
		return string(*scratch), nil
	}
	// Large string (>64 KiB): read via LimitReader so truncated input doesn't preallocate 16 MiB.
	b, err := io.ReadAll(io.LimitReader(r, int64(n)))
	if err != nil {
		return "", err
	}
	if len(b) != int(n) {
		return "", io.ErrUnexpectedEOF
	}
	return string(b), nil
}
