package model

import (
	"math"
	"math/rand"
	"testing"
)

func toyData(rng *rand.Rand, n, dim int) []Sample {
	data := make([]Sample, n)
	for i := range data {
		x := make([]float64, dim)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		y := 0
		if x[0]+0.5*x[1] > 0 {
			y = 1
		}
		data[i] = Sample{X: x, Y: y}
	}
	return data
}

// Analytic gradient must match central finite differences of the loss.
func TestGradientFiniteDifference(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	data := toyData(rng, 40, 4)
	m := Model{W: []float64{0.3, -0.2, 0.1, 0.05}, B: -0.15}
	const lambda = 0.01
	gradW, gradB := m.Gradient(data, lambda)
	const eps = 1e-6
	for j := range m.W {
		plus, minus := m.Clone(), m.Clone()
		plus.W[j] += eps
		minus.W[j] -= eps
		numeric := (plus.Loss(data, lambda) - minus.Loss(data, lambda)) / (2 * eps)
		if math.Abs(numeric-gradW[j]) > 1e-6 {
			t.Errorf("gradW[%d]: analytic %.8f vs numeric %.8f", j, gradW[j], numeric)
		}
	}
	plus, minus := m.Clone(), m.Clone()
	plus.B += eps
	minus.B -= eps
	numeric := (plus.Loss(data, lambda) - minus.Loss(data, lambda)) / (2 * eps)
	if math.Abs(numeric-gradB) > 1e-6 {
		t.Errorf("gradB: analytic %.8f vs numeric %.8f", gradB, numeric)
	}
}

// On separable-ish data, training must raise accuracy and lower loss.
func TestModelLearns(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	data := toyData(rng, 400, 4)
	m := New(4)
	beforeAcc, beforeLoss := m.Accuracy(data), m.Loss(data, 1e-4)
	m.Train(data, 200, 0.2, 1e-4)
	if m.Accuracy(data) <= beforeAcc {
		t.Errorf("accuracy did not improve: %.4f -> %.4f", beforeAcc, m.Accuracy(data))
	}
	if m.Loss(data, 1e-4) >= beforeLoss {
		t.Errorf("loss did not decrease: %.4f -> %.4f", beforeLoss, m.Loss(data, 1e-4))
	}
	if m.Accuracy(data) < 0.9 {
		t.Errorf("expected >0.9 accuracy on this toy problem, got %.4f", m.Accuracy(data))
	}
}

func TestSigmoidExtremes(t *testing.T) {
	if Sigmoid(1000) != 1 || Sigmoid(-1000) != 0 || Sigmoid(0) != 0.5 {
		t.Errorf("sigmoid extremes wrong: %v %v %v", Sigmoid(1000), Sigmoid(-1000), Sigmoid(0))
	}
}
