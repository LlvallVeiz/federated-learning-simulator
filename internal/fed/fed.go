// Package fed implements the FedAvg round mechanics: client sampling,
// dropout, local training, and sample-weighted averaging
// (McMahan et al., 2017 — see docs/RESEARCH.md).
package fed

import (
	"math/rand"

	"github.com/LlvallVeiz/federated-learning-simulator/internal/model"
)

// Update is one client's returned model plus how many local samples
// produced it (the FedAvg aggregation weight).
type Update struct {
	Model   model.Model
	Samples int
}

// Aggregate is the FedAvg server step: the sample-weighted average
// sum_k (n_k / n) * w_k over participating clients. Weighting by
// n_k matters under non-IID partitioning, where shard sizes differ.
// With no updates it returns the zero model of the given dimension;
// callers that must keep the previous global model check len first.
func Aggregate(updates []Update, dim int) model.Model {
	out := model.New(dim)
	total := 0
	for _, u := range updates {
		total += u.Samples
	}
	if total == 0 {
		return out
	}
	for _, u := range updates {
		weight := float64(u.Samples) / float64(total)
		for j := range out.W {
			out.W[j] += weight * u.Model.W[j]
		}
		out.B += weight * u.Model.B
	}
	return out
}

// SampleClients picks k distinct client indices uniformly without
// replacement. k is clamped to [0, clients].
func SampleClients(rng *rand.Rand, clients, k int) []int {
	if k > clients {
		k = clients
	}
	if k <= 0 {
		return nil
	}
	return rng.Perm(clients)[:k]
}

// ApplyDropout filters selected clients: each independently fails to
// return its update with probability p (seeded via rng). It returns
// the survivors; dropped = len(selected) - len(survivors).
func ApplyDropout(rng *rand.Rand, selected []int, p float64) []int {
	survivors := make([]int, 0, len(selected))
	for _, c := range selected {
		if rng.Float64() >= p {
			survivors = append(survivors, c)
		}
	}
	return survivors
}

// LocalTrain is the client step: start from the broadcast global
// model, run local epochs of gradient descent on the local shard
// only. The global model is not mutated.
func LocalTrain(global model.Model, shard []model.Sample, epochs int, lr, lambda float64) Update {
	local := global.Clone()
	local.Train(shard, epochs, lr, lambda)
	return Update{Model: local, Samples: len(shard)}
}
