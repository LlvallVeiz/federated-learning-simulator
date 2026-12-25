package data

import (
	"math"
	"math/rand"
	"testing"

	"github.com/LlvallVeiz/federated-learning-simulator/internal/model"
)

func totalSamples(shards [][]model.Sample) int {
	n := 0
	for _, s := range shards {
		n += len(s)
	}
	return n
}

// meanLabelDeviation is the mean |client label fraction - 0.5|:
// ~0 for balanced shards, near 0.5 for single-label shards.
func meanLabelDeviation(shards [][]model.Sample) float64 {
	sum, counted := 0.0, 0
	for _, s := range shards {
		if len(s) == 0 {
			continue
		}
		sum += math.Abs(LabelFraction(s) - 0.5)
		counted++
	}
	return sum / float64(counted)
}

func TestGenerateBalancedAndDeterministic(t *testing.T) {
	a := Generate(rand.New(rand.NewSource(42)), 1000, 8, 1.15)
	b := Generate(rand.New(rand.NewSource(42)), 1000, 8, 1.15)
	ones := 0
	for i := range a {
		ones += a[i].Y
		if a[i].Y != b[i].Y || a[i].X[0] != b[i].X[0] {
			t.Fatalf("same seed produced different data at %d", i)
		}
	}
	if ones != 500 {
		t.Errorf("expected exactly 500 class-1 samples, got %d", ones)
	}
}

func TestPartitionIIDBalanced(t *testing.T) {
	train := Generate(rand.New(rand.NewSource(42)), 4000, 8, 1.15)
	shards := PartitionIID(rand.New(rand.NewSource(43)), train, 20)
	if totalSamples(shards) != len(train) {
		t.Fatalf("IID partition lost samples: %d != %d", totalSamples(shards), len(train))
	}
	if dev := meanLabelDeviation(shards); dev > 0.08 {
		t.Errorf("IID shards should be near-balanced, mean |frac-0.5| = %.4f", dev)
	}
	for i, s := range shards {
		if len(s) != 200 {
			t.Errorf("IID shard %d size = %d, want 200", i, len(s))
		}
	}
}

func TestPartitionNonIIDSkewed(t *testing.T) {
	train := Generate(rand.New(rand.NewSource(42)), 4000, 8, 1.15)
	iid := PartitionIID(rand.New(rand.NewSource(43)), train, 20)
	nonIID := PartitionNonIID(rand.New(rand.NewSource(44)), train, 20, 0.3)
	if totalSamples(nonIID) != len(train) {
		t.Fatalf("non-IID partition lost samples: %d != %d", totalSamples(nonIID), len(train))
	}
	iidDev, nonIIDDev := meanLabelDeviation(iid), meanLabelDeviation(nonIID)
	if nonIIDDev < 3*iidDev {
		t.Errorf("non-IID skew too weak: deviation %.4f vs IID %.4f", nonIIDDev, iidDev)
	}
	// At alpha=0.3 at least one client should be dominated by one label.
	dominated := false
	for _, s := range nonIID {
		if len(s) > 0 && (LabelFraction(s) > 0.8 || LabelFraction(s) < 0.2) {
			dominated = true
		}
	}
	if !dominated {
		t.Error("expected at least one client with >80% single-label shard at alpha=0.3")
	}
}
