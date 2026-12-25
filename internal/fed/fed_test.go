package fed

import (
	"math"
	"math/rand"
	"testing"

	"github.com/LlvallVeiz/federated-learning-simulator/internal/model"
)

// Hand-computed weighted average: weights 100/(100+300)=0.25 and 0.75.
// W: 0.25*[1,3] + 0.75*[2,-1] = [1.75, 0]; B: 0.25*0.4 + 0.75*(-0.8) = -0.5.
func TestAggregateWeightedAverage(t *testing.T) {
	got := Aggregate([]Update{
		{Model: model.Model{W: []float64{1, 3}, B: 0.4}, Samples: 100},
		{Model: model.Model{W: []float64{2, -1}, B: -0.8}, Samples: 300},
	}, 2)
	want := []float64{1.75, 0}
	for j := range want {
		if math.Abs(got.W[j]-want[j]) > 1e-12 {
			t.Errorf("W[%d] = %v, want %v", j, got.W[j], want[j])
		}
	}
	if math.Abs(got.B-(-0.5)) > 1e-12 {
		t.Errorf("B = %v, want -0.5", got.B)
	}
	// A plain (unweighted) average would give W=[1.5,1], B=-0.2:
	// assert we are NOT that, so the weighting is really applied.
	if math.Abs(got.W[0]-1.5) < 1e-9 {
		t.Error("aggregate looks unweighted")
	}
}

func TestAggregateEmpty(t *testing.T) {
	got := Aggregate(nil, 3)
	if len(got.W) != 3 || got.B != 0 {
		t.Errorf("empty aggregate = %+v, want zero model dim 3", got)
	}
}

func TestSamplingAndDropoutBounds(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	selected := SampleClients(rng, 20, 10)
	if len(selected) != 10 {
		t.Fatalf("selected %d clients, want 10", len(selected))
	}
	seen := map[int]bool{}
	for _, c := range selected {
		if c < 0 || c >= 20 || seen[c] {
			t.Fatalf("invalid/duplicate client index %d", c)
		}
		seen[c] = true
	}
	if got := SampleClients(rng, 5, 99); len(got) != 5 {
		t.Errorf("k clamped: got %d, want 5", len(got))
	}
	if got := ApplyDropout(rng, selected, 0); len(got) != len(selected) {
		t.Errorf("dropout p=0 kept %d, want %d", len(got), len(selected))
	}
	if got := ApplyDropout(rng, selected, 1); len(got) != 0 {
		t.Errorf("dropout p=1 kept %d, want 0", len(got))
	}
	// Intermediate p: survivors are a subset, never larger than selected.
	for trial := 0; trial < 50; trial++ {
		survivors := ApplyDropout(rng, selected, 0.3)
		if len(survivors) > len(selected) {
			t.Fatalf("survivors %d > selected %d", len(survivors), len(selected))
		}
		for _, c := range survivors {
			if !seen[c] {
				t.Fatalf("survivor %d was not selected", c)
			}
		}
	}
}

func TestLocalTrainDoesNotMutateGlobal(t *testing.T) {
	global := model.New(2)
	shard := []model.Sample{{X: []float64{2, 0}, Y: 1}, {X: []float64{-2, 0}, Y: 0}}
	update := LocalTrain(global, shard, 10, 0.2, 0)
	if global.W[0] != 0 || global.B != 0 {
		t.Error("LocalTrain mutated the global model")
	}
	if update.Samples != 2 || update.Model.W[0] <= 0 {
		t.Errorf("unexpected update: %+v", update)
	}
}
