// Package hnsw is a pure-Go Hierarchical Navigable Small World index
// for approximate nearest-neighbor search. It depends only on pkg/vector
// and the standard library.
package hnsw

import (
	"encoding/gob"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"

	"github.com/BackendStack21/go-vector/pkg/vector"
)

// Option configures an Index.
type Option func(*Index)

// WithM sets the max number of neighbors per node on layers > 0 (default 16).
func WithM(m int) Option {
	return func(idx *Index) {
		if m > 0 {
			idx.m = m
			idx.mMax0 = 2 * m
		}
	}
}

// WithEfConstruction sets the candidate list size during insert (default 64).
func WithEfConstruction(ef int) Option {
	return func(idx *Index) {
		if ef > 0 {
			idx.efC = ef
		}
	}
}

// WithEfSearch sets the candidate list size during search (default 64).
func WithEfSearch(ef int) Option {
	return func(idx *Index) {
		if ef > 0 {
			idx.efS = ef
		}
	}
}

// WithSeed sets the RNG seed used for random levels (default 42).
func WithSeed(seed int64) Option {
	return func(idx *Index) { idx.rng = rand.New(rand.NewSource(seed)) }
}

type node struct {
	id      string
	v       vector.Vector
	invNorm float64 // cached 1/||v||_2 for fast CosineDistance
	neigh   [][]int
}

type candItem struct {
	i int
	d float32
}

// Index is an HNSW graph over vector.Vector values.
type Index struct {
	dims   int
	metric vector.Metric
	m      int
	mMax0  int
	efC    int
	efS    int
	ml     float64
	nodes  []node
	byID   map[string]int
	entry  int
	maxL   int
	rng    *rand.Rand
}

// New creates an empty HNSW index. dims is recorded for documentation;
// mismatched inserts are skipped (they would score as zero under pkg/vector).
func New(dims int, metric vector.Metric, opts ...Option) *Index {
	idx := &Index{
		dims:   dims,
		metric: metric,
		m:      16,
		mMax0:  32,
		efC:    64,
		efS:    64,
		entry:  -1,
		byID:   make(map[string]int),
		rng:    rand.New(rand.NewSource(42)),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(idx)
		}
	}
	idx.ml = 1.0 / math.Log(math.Max(2, float64(idx.m)))
	return idx
}

// Len returns the number of indexed vectors.
func (idx *Index) Len() int { return len(idx.nodes) }

func calcInvNorm(v vector.Vector) float64 {
	n := vector.Norm(v)
	if n <= 0 || math.IsNaN(float64(n)) || math.IsInf(float64(n), 0) {
		return 0
	}
	return 1.0 / float64(n)
}

// Add inserts id with vector v using hierarchical navigable small-world graph
// search (greedy descent on upper layers, beam search with efConstruction on
// layers <= level). Re-adding an existing id is ignored. Empty or nil vectors
// are ignored.
func (idx *Index) Add(id string, v vector.Vector) {
	if len(v) == 0 {
		return
	}
	if _, exists := idx.byID[id]; exists {
		return
	}
	v = vector.Clone(v)
	vInv := calcInvNorm(v)
	level := idx.randomLevel()
	n := node{id: id, v: v, invNorm: vInv, neigh: make([][]int, level+1)}
	cur := len(idx.nodes)
	idx.nodes = append(idx.nodes, n)
	idx.byID[id] = cur

	if idx.entry < 0 {
		idx.entry = cur
		idx.maxL = level
		return
	}

	ep := idx.entry
	// Greedy descent from maxL down to level+1.
	for l := idx.maxL; l > level; l-- {
		ep = idx.greedy(v, vInv, ep, l)
	}

	// Beam search + heuristic neighbor selection from min(level, maxL) down to 0.
	topL := min(level, idx.maxL)
	for l := topL; l >= 0; l-- {
		ef := idx.efC
		maxN := idx.m
		if l == 0 {
			maxN = idx.mMax0
		}
		if ef < maxN {
			ef = maxN
		}
		found := idx.searchLayer(v, vInv, ep, ef, l, cur)
		if len(found) > 0 {
			ep = found[0].i
		}
		selected := idx.selectNeighborsHeuristic(v, vInv, found, maxN)
		idx.nodes[cur].neigh[l] = selected
		for _, nb := range selected {
			idx.nodes[nb].neigh = growLevels(idx.nodes[nb].neigh, l)
			idx.nodes[nb].neigh[l] = append(idx.nodes[nb].neigh[l], cur)
			if len(idx.nodes[nb].neigh[l]) > maxN {
				// Reverse edges: keep closest so a node's true neighbors are not evicted.
				idx.nodes[nb].neigh[l] = idx.selectClosest(nb, idx.nodes[nb].neigh[l], maxN)
			}
		}
	}
	if level > idx.maxL {
		idx.maxL = level
		idx.entry = cur
	}
}

// Search returns up to k approximate nearest neighbors with cloned vectors.
func (idx *Index) Search(query vector.Vector, k int) []vector.SearchResult {
	hits := idx.searchItems(query, k)
	if len(hits) == 0 {
		return nil
	}
	out := make([]vector.SearchResult, len(hits))
	for i, h := range hits {
		n := &idx.nodes[h.i]
		out[i] = vector.SearchResult{
			ID:       n.id,
			Distance: h.d,
			Vector:   vector.Clone(n.v),
		}
	}
	return out
}

// SearchIDs returns up to k approximate nearest neighbor IDs and distances
// without cloning vectors.
func (idx *Index) SearchIDs(query vector.Vector, k int) []vector.SearchHit {
	hits := idx.searchItems(query, k)
	if len(hits) == 0 {
		return nil
	}
	out := make([]vector.SearchHit, len(hits))
	for i, h := range hits {
		out[i] = vector.SearchHit{
			ID:       idx.nodes[h.i].id,
			Distance: h.d,
		}
	}
	return out
}

func (idx *Index) searchItems(query vector.Vector, k int) []candItem {
	if k <= 0 || len(idx.nodes) == 0 || idx.entry < 0 || idx.entry >= len(idx.nodes) {
		return nil
	}
	qInv := calcInvNorm(query)
	start := idx.entry
	for l := idx.maxL; l > 0; l-- {
		start = idx.greedy(query, qInv, start, l)
	}
	ef := idx.efS
	if ef < k {
		ef = k
	}
	hits := idx.searchLayer(query, qInv, start, ef, 0, -1)
	if k > len(hits) {
		k = len(hits)
	}
	return hits[:k]
}

// RecallAgainst reports the mean fraction of exact top-k IDs recovered
// by this index over the given queries.
func (idx *Index) RecallAgainst(exact *vector.Store, queries []vector.Vector, k int) float64 {
	if exact == nil || k <= 0 || len(queries) == 0 {
		return 0
	}
	var sum float64
	for _, q := range queries {
		want := exact.SearchIDs(q, k)
		got := idx.SearchIDs(q, k)
		set := make(map[string]struct{}, len(got))
		for _, h := range got {
			set[h.ID] = struct{}{}
		}
		var hit int
		for _, h := range want {
			if _, ok := set[h.ID]; ok {
				hit++
			}
		}
		if len(want) > 0 {
			sum += float64(hit) / float64(len(want))
		}
	}
	return sum / float64(len(queries))
}

// Save gob-encodes the index to path.
func (idx *Index) Save(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return gob.NewEncoder(f).Encode(idx.snapshot())
}

// Load replaces the index from a gob file written by Save.
func (idx *Index) Load(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var data indexData
	if err := gob.NewDecoder(f).Decode(&data); err != nil {
		return err
	}
	return idx.restore(data)
}

type indexData struct {
	Dims   int
	Metric vector.Metric
	M      int
	MMax0  int
	EfC    int
	EfS    int
	Entry  int
	MaxL   int
	IDs    []string
	Vecs   []vector.Vector
	Neigh  [][][]int
}

func (idx *Index) snapshot() indexData {
	data := indexData{
		Dims: idx.dims, Metric: idx.metric, M: idx.m, MMax0: idx.mMax0,
		EfC: idx.efC, EfS: idx.efS, Entry: idx.entry, MaxL: idx.maxL,
		IDs: make([]string, len(idx.nodes)), Vecs: make([]vector.Vector, len(idx.nodes)),
		Neigh: make([][][]int, len(idx.nodes)),
	}
	for i, n := range idx.nodes {
		data.IDs[i] = n.id
		data.Vecs[i] = n.v
		data.Neigh[i] = n.neigh
	}
	return data
}

func validateIndexData(data indexData) error {
	n := len(data.IDs)
	if len(data.Vecs) != n || len(data.Neigh) != n {
		return fmt.Errorf("hnsw: corrupt index: %d IDs, %d vectors, %d neighbor lists", n, len(data.Vecs), len(data.Neigh))
	}
	if n == 0 {
		if data.Entry != -1 && data.Entry != 0 {
			return fmt.Errorf("hnsw: corrupt index: empty graph has entry %d", data.Entry)
		}
		return nil
	}
	if data.Entry < 0 || data.Entry >= n {
		return fmt.Errorf("hnsw: corrupt index: entry %d out of range [0,%d)", data.Entry, n)
	}
	seen := make(map[string]struct{}, n)
	for i := 0; i < n; i++ {
		if _, dup := seen[data.IDs[i]]; dup {
			return fmt.Errorf("hnsw: corrupt index: duplicate id %q", data.IDs[i])
		}
		seen[data.IDs[i]] = struct{}{}
		for _, layer := range data.Neigh[i] {
			for _, nb := range layer {
				if nb < 0 || nb >= n {
					return fmt.Errorf("hnsw: corrupt index: neighbor %d out of range [0,%d)", nb, n)
				}
			}
		}
	}
	return nil
}

func (idx *Index) restore(data indexData) error {
	if err := validateIndexData(data); err != nil {
		return err
	}
	n := len(data.IDs)
	idx.dims = data.Dims
	idx.metric = data.Metric
	idx.m = data.M
	idx.mMax0 = data.MMax0
	idx.efC = data.EfC
	idx.efS = data.EfS
	if idx.m <= 0 {
		idx.m = 16
	}
	if idx.mMax0 <= 0 {
		idx.mMax0 = 2 * idx.m
	}
	if idx.efC <= 0 {
		idx.efC = 64
	}
	if idx.efS <= 0 {
		idx.efS = 64
	}
	idx.ml = 1.0 / math.Log(math.Max(2, float64(idx.m)))
	idx.nodes = make([]node, n)
	idx.byID = make(map[string]int, n)
	maxL := 0
	for i := 0; i < n; i++ {
		idx.nodes[i] = node{
			id:      data.IDs[i],
			v:       data.Vecs[i],
			invNorm: calcInvNorm(data.Vecs[i]),
			neigh:   data.Neigh[i],
		}
		idx.byID[data.IDs[i]] = i
		if l := len(data.Neigh[i]) - 1; l > maxL {
			maxL = l
		}
	}
	if n == 0 {
		idx.entry = -1
		idx.maxL = 0
	} else {
		idx.entry = data.Entry
		idx.maxL = maxL
	}
	if idx.rng == nil {
		idx.rng = rand.New(rand.NewSource(42))
	}
	return nil
}

func (idx *Index) randomLevel() int {
	// floor(-ln(U) * ml) with U in (0,1]
	u := idx.rng.Float64()
	if u <= 0 {
		u = 1e-9
	}
	return int(math.Floor(-math.Log(u) * idx.ml))
}

func (idx *Index) distFast(q vector.Vector, qInv float64, nodeIdx int) float32 {
	nd := &idx.nodes[nodeIdx]
	if idx.metric == vector.CosineDistance {
		if len(q) != len(nd.v) || qInv == 0 || nd.invNorm == 0 {
			return 1
		}
		c := float32(float64(vector.Dot(q, nd.v)) * qInv * nd.invNorm)
		if c > 1 {
			return 0
		}
		if c < -1 {
			return 2
		}
		return 1 - c
	}
	return vector.Distance(q, nd.v, idx.metric)
}

func (idx *Index) distNodes(a, b int) float32 {
	na := &idx.nodes[a]
	return idx.distFast(na.v, na.invNorm, b)
}

func (idx *Index) better(a, b float32) bool {
	if idx.metric.Ascending() {
		return a < b
	}
	return a > b
}

func (idx *Index) greedy(q vector.Vector, qInv float64, start, layer int) int {
	nNodes := len(idx.nodes)
	if start < 0 || start >= nNodes {
		return start
	}
	cur := start
	curD := idx.distFast(q, qInv, cur)
	for {
		best, bestD := cur, curD
		var neigh []int
		if layer < len(idx.nodes[cur].neigh) {
			neigh = idx.nodes[cur].neigh[layer]
		}
		for _, nb := range neigh {
			if nb < 0 || nb >= nNodes {
				continue
			}
			d := idx.distFast(q, qInv, nb)
			if idx.better(d, bestD) {
				best, bestD = nb, d
			}
		}
		if best == cur {
			return cur
		}
		cur, curD = best, bestD
	}
}

// searchLayer runs best-first beam search on layer using a bitset for visited
// tracking, a binary best-first heap for the candidate frontier, and a bounded
// binary worst-first heap of size ef for the top results.
// Returns results sorted best-first. skipIdx (if >= 0) is excluded from results.
func (idx *Index) searchLayer(q vector.Vector, qInv float64, start, ef, layer, skipIdx int) []candItem {
	nNodes := len(idx.nodes)
	if ef < 1 {
		ef = 1
	}
	if start < 0 || start >= nNodes {
		return nil
	}
	asc := idx.metric.Ascending()
	visited := make([]uint64, (nNodes+63)>>6)
	visited[start>>6] |= 1 << uint(start&63)
	if skipIdx >= 0 && skipIdx < nNodes {
		visited[skipIdx>>6] |= 1 << uint(skipIdx&63)
	}

	startD := idx.distFast(q, qInv, start)
	// frontier: binary heap with BEST candidate at root (index 0).
	frontier := make([]candItem, 1, ef*2)
	frontier[0] = candItem{i: start, d: startD}
	// results: bounded binary heap of size <= ef with WORST kept candidate at root.
	results := make([]candItem, 0, ef)
	if start != skipIdx {
		results = append(results, candItem{i: start, d: startD})
	}

	for len(frontier) > 0 {
		// Pop best from frontier.
		c := frontier[0]
		last := len(frontier) - 1
		if last == 0 {
			frontier = frontier[:0]
		} else {
			frontier[0] = frontier[last]
			frontier = frontier[:last]
			siftDownBest(frontier, asc)
		}

		// Early stop when best frontier candidate cannot improve worst kept result.
		if len(results) >= ef && !betterItem(c.d, results[0].d, asc) {
			break
		}

		var neigh []int
		if layer < len(idx.nodes[c.i].neigh) {
			neigh = idx.nodes[c.i].neigh[layer]
		}
		for _, nb := range neigh {
			if nb < 0 || nb >= nNodes {
				continue
			}
			word := nb >> 6
			mask := uint64(1) << uint(nb&63)
			if visited[word]&mask != 0 {
				continue
			}
			visited[word] |= mask

			d := idx.distFast(q, qInv, nb)
			if len(results) < ef || betterItem(d, results[0].d, asc) {
				it := candItem{i: nb, d: d}
				frontier = pushBest(frontier, it, asc)
				results = pushWorstBounded(results, ef, it, asc)
			}
		}
	}

	sort.Slice(results, func(i, j int) bool {
		if results[i].d != results[j].d {
			return betterItem(results[i].d, results[j].d, asc)
		}
		return results[i].i < results[j].i
	})
	return results
}

func betterItem(a, b float32, asc bool) bool {
	if asc {
		return a < b
	}
	return a > b
}

func pushBest(h []candItem, it candItem, asc bool) []candItem {
	h = append(h, it)
	i := len(h) - 1
	for i > 0 {
		p := (i - 1) >> 1
		if !betterItem(h[i].d, h[p].d, asc) {
			break
		}
		h[p], h[i] = h[i], h[p]
		i = p
	}
	return h
}

func siftDownBest(h []candItem, asc bool) {
	i, n := 0, len(h)
	for {
		l, r, b := 2*i+1, 2*i+2, i
		if l < n && betterItem(h[l].d, h[b].d, asc) {
			b = l
		}
		if r < n && betterItem(h[r].d, h[b].d, asc) {
			b = r
		}
		if b == i {
			break
		}
		h[i], h[b] = h[b], h[i]
		i = b
	}
}

func pushWorstBounded(h []candItem, limit int, it candItem, asc bool) []candItem {
	if len(h) < limit {
		h = append(h, it)
		i := len(h) - 1
		for i > 0 {
			p := (i - 1) >> 1
			// Root is WORST: parent should be worse than child (i.e. child is better).
			if !betterItem(h[p].d, h[i].d, asc) {
				break
			}
			h[p], h[i] = h[i], h[p]
			i = p
		}
		return h
	}
	if !betterItem(it.d, h[0].d, asc) {
		return h
	}
	h[0] = it
	i, n := 0, len(h)
	for {
		l, r, w := 2*i+1, 2*i+2, i
		if l < n && betterItem(h[w].d, h[l].d, asc) {
			w = l
		}
		if r < n && betterItem(h[w].d, h[r].d, asc) {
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

func (idx *Index) selectClosest(nodeIdx int, candidates []int, m int) []int {
	nNodes := len(idx.nodes)
	items := make([]candItem, 0, len(candidates))
	for _, i := range candidates {
		if i < 0 || i >= nNodes || i == nodeIdx {
			continue
		}
		dup := false
		for j := range items {
			if items[j].i == i {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		items = append(items, candItem{i, idx.distNodes(nodeIdx, i)})
	}
	asc := idx.metric.Ascending()
	sort.Slice(items, func(i, j int) bool { return betterItem(items[i].d, items[j].d, asc) })
	if m > len(items) {
		m = len(items)
	}
	out := make([]int, m)
	for i := 0; i < m; i++ {
		out[i] = items[i].i
	}
	return out
}

// selectNeighborsHeuristic keeps spatially diverse neighbors (HNSW paper),
// so the graph retains long-range edges instead of collapsing to a local k-NN.
// items must already be sorted best-first.
func (idx *Index) selectNeighborsHeuristic(v vector.Vector, vInv float64, items []candItem, m int) []int {
	if m > len(items) {
		m = len(items)
	}
	asc := idx.metric.Ascending()
	picked := make([]int, 0, m)
	pickedFlag := make([]bool, len(items))
	for idxPos, it := range items {
		if len(picked) >= m {
			break
		}
		ok := true
		for _, p := range picked {
			// Skip if this candidate is closer to an already-picked
			// neighbor than to v — it doesn't add a new direction.
			if betterItem(idx.distNodes(it.i, p), it.d, asc) {
				ok = false
				break
			}
		}
		if ok {
			picked = append(picked, it.i)
			pickedFlag[idxPos] = true
		}
	}
	// Fill remaining slots with closest leftovers so degree stays high.
	if len(picked) < m {
		for idxPos, it := range items {
			if len(picked) >= m {
				break
			}
			if pickedFlag[idxPos] {
				continue
			}
			picked = append(picked, it.i)
		}
	}
	_ = v
	_ = vInv
	return picked
}

func growLevels(neigh [][]int, layer int) [][]int {
	for len(neigh) <= layer {
		neigh = append(neigh, nil)
	}
	return neigh
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
