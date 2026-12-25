package sim

import (
	"bytes"
	"strings"
	"testing"
)

func smallConfig() Config {
	cfg := DefaultConfig()
	cfg.Clients, cfg.Rounds, cfg.TrainSize, cfg.TestSize = 10, 12, 2000, 500
	return cfg
}

func TestRunDeterministic(t *testing.T) {
	a, err := Run(smallConfig())
	if err != nil {
		t.Fatal(err)
	}
	b, err := Run(smallConfig())
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Summaries) != 4 || len(a.Rounds) != 4*12 {
		t.Fatalf("got %d summaries / %d rounds, want 4 / 48", len(a.Summaries), len(a.Rounds))
	}
	for i := range a.Summaries {
		if a.Summaries[i] != b.Summaries[i] {
			t.Errorf("summary %d differs between identical runs: %+v vs %+v", i, a.Summaries[i], b.Summaries[i])
		}
	}
	for i := range a.Rounds {
		if a.Rounds[i] != b.Rounds[i] {
			t.Fatalf("round record %d differs between identical runs", i)
		}
	}
}

// The federated/centralized models must actually learn, and the
// accounting fields must stay within their bounds every round.
func TestRunLearnsAndAccounts(t *testing.T) {
	res, err := Run(smallConfig())
	if err != nil {
		t.Fatal(err)
	}
	byRegime := map[string][]float64{} // regime -> [firstLoss, lastLoss, lastAcc]
	for _, r := range res.Rounds {
		if r.Accuracy < 0 || r.Accuracy > 1 || r.Loss < 0 {
			t.Fatalf("implausible metrics: %+v", r)
		}
		if r.Participated > r.Selected || r.Dropped != r.Selected-r.Participated {
			// local-only reports participated without selection; skip it
			if r.Regime != RegimeLocalOnly {
				t.Fatalf("sampling/dropout accounting broken: %+v", r)
			}
		}
		if _, ok := byRegime[r.Regime]; !ok {
			byRegime[r.Regime] = []float64{r.Loss, r.Loss, r.Accuracy}
		}
		byRegime[r.Regime][1] = r.Loss
		byRegime[r.Regime][2] = r.Accuracy
	}
	// Accuracy saturates near the Bayes rate within a round or two on
	// this problem, so learning is asserted on loss (first vs last
	// round) plus a final-accuracy floor well above the 0.5 baseline.
	for _, regime := range []string{RegimeIID, RegimeNonIID, RegimeCentralized} {
		firstLoss, lastLoss, lastAcc := byRegime[regime][0], byRegime[regime][1], byRegime[regime][2]
		if lastLoss >= firstLoss || lastAcc < 0.75 {
			t.Errorf("%s did not learn: loss %.4f -> %.4f, final acc %.4f", regime, firstLoss, lastLoss, lastAcc)
		}
	}
	for _, s := range res.Summaries {
		if (s.Regime == RegimeIID || s.Regime == RegimeNonIID) && s.TotalCommBytes <= 0 {
			t.Errorf("%s should report communication bytes", s.Regime)
		}
		if (s.Regime == RegimeCentralized || s.Regime == RegimeLocalOnly) && s.TotalCommBytes != 0 {
			t.Errorf("%s should report 0 communication bytes, got %d", s.Regime, s.TotalCommBytes)
		}
	}
}

// With dropout=1 every federated round has zero participants and the
// global model never moves from its zero initialisation (accuracy of
// the all-0.5-probability model on a balanced test set).
func TestFullDropoutFreezesGlobalModel(t *testing.T) {
	cfg := smallConfig()
	cfg.Dropout = 1
	res, err := Run(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range res.Rounds {
		if r.Regime == RegimeIID || r.Regime == RegimeNonIID {
			if r.Participated != 0 || r.Dropped != r.Selected {
				t.Fatalf("dropout=1 but record shows participation: %+v", r)
			}
			if r.Accuracy != 0.5 {
				t.Fatalf("global model moved despite full dropout: acc %.4f", r.Accuracy)
			}
		}
	}
}

func TestValidateRejectsBadConfig(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Fraction = 1.5
	if _, err := Run(cfg); err == nil {
		t.Error("expected error for fraction > 1")
	}
	cfg = DefaultConfig()
	cfg.Alpha = 0
	if _, err := Run(cfg); err == nil {
		t.Error("expected error for alpha = 0")
	}
}

func TestExportCSVAndJSON(t *testing.T) {
	res, err := Run(smallConfig())
	if err != nil {
		t.Fatal(err)
	}
	var csvBuf bytes.Buffer
	if err := res.WriteCSV(&csvBuf); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(csvBuf.String()), "\n")
	if len(lines) != 1+48 {
		t.Errorf("CSV has %d lines, want header + 48", len(lines))
	}
	if !strings.HasPrefix(lines[0], "regime,round,accuracy,loss") {
		t.Errorf("unexpected CSV header: %s", lines[0])
	}
	var jsonBuf bytes.Buffer
	if err := res.WriteJSON(&jsonBuf); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"regime": "iid-fedavg"`, `"final_accuracy"`, `"comm_bytes_cumulative"`} {
		if !strings.Contains(jsonBuf.String(), want) {
			t.Errorf("JSON export missing %s", want)
		}
	}
}
