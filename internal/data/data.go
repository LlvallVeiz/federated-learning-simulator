// Package data generates the synthetic dataset and partitions it
// across federated clients (IID and label-skewed non-IID).
//
// The data is synthetic on purpose: two Gaussian classes in R^dim.
// That makes the Bayes-optimal boundary linear (so logistic regression
// is the right model), keeps every run reproducible from a seed, and
// lets heterogeneity come only from the partitioning, which is the
// variable this simulator exists to study. It is not a benchmark.
package data

import (
	"math"
	"math/rand"
	"sort"

	"github.com/LlvallVeiz/federated-learning-simulator/internal/model"
)

// Generate draws n balanced samples: half class 0, half class 1,
// shuffled. Class means are mirror images: mu1[j] = +a_j,
// mu0[j] = -a_j with a_j decaying over j, so early features carry
// more signal than later ones. Noise is isotropic Gaussian, sigma.
func Generate(rng *rand.Rand, n, dim int, sigma float64) []model.Sample {
	means := make([]float64, dim)
	for j := range means {
		means[j] = 0.85 * math.Pow(0.82, float64(j))
	}
	out := make([]model.Sample, n)
	for i := range out {
		y := i % 2 // exactly balanced before shuffling
		sign := -1.0
		if y == 1 {
			sign = 1
		}
		x := make([]float64, dim)
		for j := range x {
			x[j] = sign*means[j] + sigma*rng.NormFloat64()
		}
		out[i] = model.Sample{X: x, Y: y}
	}
	rng.Shuffle(n, func(a, b int) { out[a], out[b] = out[b], out[a] })
	return out
}

// PartitionIID shuffles the data and splits it into clients
// near-equal contiguous shards. Every client sees roughly the global
// label balance.
func PartitionIID(rng *rand.Rand, data []model.Sample, clients int) [][]model.Sample {
	idx := rng.Perm(len(data))
	shards := make([][]model.Sample, clients)
	for pos, i := range idx {
		c := pos * clients / len(data) // near-equal shard sizes
		shards[c] = append(shards[c], data[i])
	}
	return shards
}

// PartitionNonIID splits by label skew: for each class separately,
// client proportions are drawn from a symmetric Dirichlet(alpha)
// (implemented from scratch below) and that class's samples are
// allocated accordingly. Small alpha (e.g. 0.3) concentrates each
// class on a few clients, so most clients hold mostly one label —
// the classic pathological non-IID setup from the FedAvg literature.
// Large alpha approaches IID. Client sizes also become unequal.
func PartitionNonIID(rng *rand.Rand, data []model.Sample, clients int, alpha float64) [][]model.Sample {
	byClass := [2][]model.Sample{}
	for _, s := range data {
		byClass[s.Y] = append(byClass[s.Y], s)
	}
	shards := make([][]model.Sample, clients)
	for class := 0; class < 2; class++ {
		samples := byClass[class]
		rng.Shuffle(len(samples), func(a, b int) { samples[a], samples[b] = samples[b], samples[a] })
		counts := allocate(dirichlet(rng, clients, alpha), len(samples))
		pos := 0
		for c := 0; c < clients; c++ {
			shards[c] = append(shards[c], samples[pos:pos+counts[c]]...)
			pos += counts[c]
		}
	}
	// Shuffle within each shard so class order does not leak into training.
	for c := range shards {
		s := shards[c]
		rng.Shuffle(len(s), func(a, b int) { s[a], s[b] = s[b], s[a] })
	}
	return shards
}

// dirichlet draws a probability vector from Dirichlet(alpha,...,alpha)
// by normalising independent Gamma(alpha, 1) draws.
func dirichlet(rng *rand.Rand, k int, alpha float64) []float64 {
	out := make([]float64, k)
	sum := 0.0
	for i := range out {
		out[i] = gammaSample(rng, alpha)
		sum += out[i]
	}
	if sum == 0 { // astronomically unlikely; fall back to uniform
		for i := range out {
			out[i] = 1 / float64(k)
		}
		return out
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

// gammaSample draws from Gamma(shape, 1) with the Marsaglia–Tsang
// method, using the standard boost Gamma(a) = Gamma(a+1) * U^(1/a)
// for shape < 1 (which is exactly the small-alpha regime we need).
func gammaSample(rng *rand.Rand, shape float64) float64 {
	if shape < 1 {
		u := rng.Float64()
		for u == 0 {
			u = rng.Float64()
		}
		return gammaSample(rng, shape+1) * math.Pow(u, 1/shape)
	}
	d := shape - 1.0/3.0
	c := 1 / math.Sqrt(9*d)
	for {
		x := rng.NormFloat64()
		v := 1 + c*x
		if v <= 0 {
			continue
		}
		v = v * v * v
		u := rng.Float64()
		if u < 1-0.0331*x*x*x*x {
			return d * v
		}
		if math.Log(u) < 0.5*x*x+d*(1-v+math.Log(v)) {
			return d * v
		}
	}
}

// allocate converts proportions into integer counts summing to total,
// by largest remainder, so no sample is lost or duplicated.
func allocate(props []float64, total int) []int {
	counts := make([]int, len(props))
	remainders := make([]struct {
		idx  int
		frac float64
	}, len(props))
	assigned := 0
	for i, p := range props {
		exact := p * float64(total)
		counts[i] = int(math.Floor(exact))
		assigned += counts[i]
		remainders[i] = struct {
			idx  int
			frac float64
		}{i, exact - math.Floor(exact)}
	}
	sort.Slice(remainders, func(a, b int) bool { return remainders[a].frac > remainders[b].frac })
	for i := 0; assigned < total; i++ {
		counts[remainders[i%len(remainders)].idx]++
		assigned++
	}
	return counts
}

// LabelFraction returns the fraction of class-1 samples in a shard
// (0 for an empty shard).
func LabelFraction(shard []model.Sample) float64 {
	if len(shard) == 0 {
		return 0
	}
	ones := 0
	for _, s := range shard {
		ones += s.Y
	}
	return float64(ones) / float64(len(shard))
}
