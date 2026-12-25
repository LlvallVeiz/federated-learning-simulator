// Package model implements binary logistic regression from scratch:
// manual full-batch gradient descent, no external dependencies.
package model

import "math"

// Sample is one labelled feature vector. Y is 0 or 1.
type Sample struct {
	X []float64
	Y int
}

// Model holds the weight vector and bias of a logistic regression.
type Model struct {
	W []float64
	B float64
}

// New returns a zero-initialised model for dim features. Zero init is
// deterministic and fine here: logistic regression is convex, so there
// is no symmetry to break (unlike a neural network).
func New(dim int) Model {
	return Model{W: make([]float64, dim)}
}

// Clone returns a deep copy.
func (m Model) Clone() Model {
	w := make([]float64, len(m.W))
	copy(w, m.W)
	return Model{W: w, B: m.B}
}

// Params returns the number of scalar parameters (weights + bias),
// which is what a federated round has to transmit.
func (m Model) Params() int { return len(m.W) + 1 }

// Sigmoid is the logistic function, written to avoid overflow for
// large negative inputs.
func Sigmoid(z float64) float64 {
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	e := math.Exp(z)
	return e / (1 + e)
}

// PredictProba returns P(y=1 | x).
func (m Model) PredictProba(x []float64) float64 {
	z := m.B
	for j, w := range m.W {
		z += w * x[j]
	}
	return Sigmoid(z)
}

// Predict returns the hard class label (threshold 0.5).
func (m Model) Predict(x []float64) int {
	if m.PredictProba(x) >= 0.5 {
		return 1
	}
	return 0
}

// Loss is the mean binary cross-entropy plus an L2 penalty
// (lambda/2 * ||w||^2, bias not penalised). Probabilities are clamped
// so log never sees exactly 0 or 1.
func (m Model) Loss(data []Sample, lambda float64) float64 {
	if len(data) == 0 {
		return 0
	}
	const eps = 1e-12
	total := 0.0
	for _, s := range data {
		p := math.Min(1-eps, math.Max(eps, m.PredictProba(s.X)))
		if s.Y == 1 {
			total -= math.Log(p)
		} else {
			total -= math.Log(1 - p)
		}
	}
	reg := 0.0
	for _, w := range m.W {
		reg += w * w
	}
	return total/float64(len(data)) + 0.5*lambda*reg
}

// Gradient returns dLoss/dW and dLoss/dB for the loss above.
// For one sample the derivative w.r.t. the logit is (p - y), which
// chains into (p-y)*x for the weights and (p-y) for the bias.
func (m Model) Gradient(data []Sample, lambda float64) (gradW []float64, gradB float64) {
	gradW = make([]float64, len(m.W))
	if len(data) == 0 {
		return gradW, 0
	}
	for _, s := range data {
		d := m.PredictProba(s.X) - float64(s.Y)
		for j := range gradW {
			gradW[j] += d * s.X[j]
		}
		gradB += d
	}
	n := float64(len(data))
	for j := range gradW {
		gradW[j] = gradW[j]/n + lambda*m.W[j]
	}
	gradB /= n
	return gradW, gradB
}

// Train runs epochs of full-batch gradient descent in place.
// Full batch (rather than SGD) keeps every run exactly reproducible
// for a given seed and makes client updates easy to reason about.
func (m *Model) Train(data []Sample, epochs int, lr, lambda float64) {
	for e := 0; e < epochs; e++ {
		gradW, gradB := m.Gradient(data, lambda)
		for j := range m.W {
			m.W[j] -= lr * gradW[j]
		}
		m.B -= lr * gradB
	}
}

// Accuracy is the fraction of samples classified correctly.
func (m Model) Accuracy(data []Sample) float64 {
	if len(data) == 0 {
		return 0
	}
	correct := 0
	for _, s := range data {
		if m.Predict(s.X) == s.Y {
			correct++
		}
	}
	return float64(correct) / float64(len(data))
}
