// Package sim runs the four-regime comparison on one shared dataset
// and seed, and exports the results as CSV / JSON.
//
// Regimes (same train/test split, same initial zero model):
//   - iid-fedavg:     FedAvg over IID shards
//   - noniid-fedavg:  FedAvg over Dirichlet label-skewed shards
//   - centralized:    one model trained on the pooled training set
//     (the privacy-violating upper reference; raw data would have to
//     leave the clients, which is what federation avoids)
//   - local-only:     each non-IID client trains alone, no federation;
//     reported accuracy/loss are the mean over client models
//
// Budget matching: a "round" is LocalEpochs passes over a client's
// shard. Centralized and local-only run Rounds blocks of LocalEpochs
// epochs, so every regime gets the same number of local passes; the
// difference is only what data each pass sees and whether models are
// averaged. Communication is counted only for federated regimes.
package sim

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"strconv"

	"github.com/LlvallVeiz/federated-learning-simulator/internal/data"
	"github.com/LlvallVeiz/federated-learning-simulator/internal/fed"
	"github.com/LlvallVeiz/federated-learning-simulator/internal/metrics"
	"github.com/LlvallVeiz/federated-learning-simulator/internal/model"
)

// Regime names, also used verbatim in CSV/JSON output.
const (
	RegimeIID         = "iid-fedavg"
	RegimeNonIID      = "noniid-fedavg"
	RegimeCentralized = "centralized"
	RegimeLocalOnly   = "local-only"
)

// Config is the full experiment configuration. Every source of
// randomness derives from Seed, so a Config fully determines the run.
type Config struct {
	Seed        int64   `json:"seed"`
	Clients     int     `json:"clients"`
	Rounds      int     `json:"rounds"`
	LocalEpochs int     `json:"local_epochs"`
	LR          float64 `json:"lr"`
	Lambda      float64 `json:"lambda"`
	TrainSize   int     `json:"train_size"`
	TestSize    int     `json:"test_size"`
	Dim         int     `json:"dim"`
	Sigma       float64 `json:"sigma"`
	Fraction    float64 `json:"fraction"` // clients sampled per round
	Dropout     float64 `json:"dropout"`  // P(selected client fails to return)
	Alpha       float64 `json:"alpha"`    // Dirichlet concentration (non-IID)
}

// DefaultConfig is the demo configuration quoted in the README.
// Alpha=0.1 is the strong label-skew setting commonly used in the
// federated learning literature; with many more rounds this convex
// problem's IID/non-IID gap essentially closes (try -rounds 60),
// which is itself one of the things the simulator demonstrates.
func DefaultConfig() Config {
	return Config{
		Seed: 42, Clients: 20, Rounds: 20, LocalEpochs: 10,
		LR: 0.2, Lambda: 1e-4, TrainSize: 4000, TestSize: 1000,
		Dim: 8, Sigma: 1.15, Fraction: 0.5, Dropout: 0.1, Alpha: 0.1,
	}
}

// Validate rejects configurations that cannot run meaningfully.
func (c Config) Validate() error {
	switch {
	case c.Clients < 1:
		return fmt.Errorf("clients must be >= 1, got %d", c.Clients)
	case c.Rounds < 1:
		return fmt.Errorf("rounds must be >= 1, got %d", c.Rounds)
	case c.LocalEpochs < 1:
		return fmt.Errorf("local-epochs must be >= 1, got %d", c.LocalEpochs)
	case c.LR <= 0:
		return fmt.Errorf("lr must be > 0, got %g", c.LR)
	case c.TrainSize < c.Clients || c.TestSize < 1:
		return fmt.Errorf("train-size must be >= clients and test-size >= 1, got %d/%d", c.TrainSize, c.TestSize)
	case c.Dim < 1:
		return fmt.Errorf("dim must be >= 1, got %d", c.Dim)
	case c.Sigma <= 0:
		return fmt.Errorf("sigma must be > 0, got %g", c.Sigma)
	case c.Fraction <= 0 || c.Fraction > 1:
		return fmt.Errorf("fraction must be in (0, 1], got %g", c.Fraction)
	case c.Dropout < 0 || c.Dropout > 1:
		return fmt.Errorf("dropout must be in [0, 1], got %g", c.Dropout)
	case c.Alpha <= 0:
		return fmt.Errorf("alpha must be > 0, got %g", c.Alpha)
	}
	return nil
}

// Result is everything one comparison run produces.
type Result struct {
	Config    Config            `json:"config"`
	Summaries []metrics.Summary `json:"summaries"`
	Rounds    []metrics.Round   `json:"rounds"`
}

// Run executes all four regimes. Data generation and partitioning use
// rng streams derived from cfg.Seed; the federated regimes get
// separate sampling/dropout streams so IID vs non-IID differ only in
// the partition, not in which client indices happen to be picked
// (both streams start from the same derived seed).
func Run(cfg Config) (Result, error) {
	if err := cfg.Validate(); err != nil {
		return Result{}, err
	}
	dataRng := rand.New(rand.NewSource(cfg.Seed))
	train := data.Generate(dataRng, cfg.TrainSize, cfg.Dim, cfg.Sigma)
	test := data.Generate(dataRng, cfg.TestSize, cfg.Dim, cfg.Sigma)

	iidShards := data.PartitionIID(rand.New(rand.NewSource(cfg.Seed+1)), train, cfg.Clients)
	nonIIDShards := data.PartitionNonIID(rand.New(rand.NewSource(cfg.Seed+2)), train, cfg.Clients, cfg.Alpha)

	res := Result{Config: cfg}
	fedSeed := cfg.Seed + 100
	collect := func(summary metrics.Summary, rounds []metrics.Round) {
		res.Summaries = append(res.Summaries, summary)
		res.Rounds = append(res.Rounds, rounds...)
	}
	collect(runFederated(cfg, RegimeIID, iidShards, test, fedSeed))
	collect(runFederated(cfg, RegimeNonIID, nonIIDShards, test, fedSeed))
	collect(runCentralized(cfg, train, test))
	collect(runLocalOnly(cfg, nonIIDShards, test))
	return res, nil
}

func runFederated(cfg Config, regime string, shards [][]model.Sample, test []model.Sample, seed int64) (metrics.Summary, []metrics.Round) {
	rng := rand.New(rand.NewSource(seed))
	global := model.New(cfg.Dim)
	perRound := int(math.Round(cfg.Fraction * float64(cfg.Clients)))
	if perRound < 1 {
		perRound = 1
	}
	rounds := make([]metrics.Round, 0, cfg.Rounds)
	var cumulative int64
	totalDropped := 0
	for r := 1; r <= cfg.Rounds; r++ {
		selected := fed.SampleClients(rng, cfg.Clients, perRound)
		participants := fed.ApplyDropout(rng, selected, cfg.Dropout)
		updates := make([]fed.Update, 0, len(participants))
		for _, c := range participants {
			if len(shards[c]) == 0 {
				continue // an empty shard has nothing to train on
			}
			updates = append(updates, fed.LocalTrain(global, shards[c], cfg.LocalEpochs, cfg.LR, cfg.Lambda))
		}
		if len(updates) > 0 {
			global = fed.Aggregate(updates, cfg.Dim)
		}
		// If everyone dropped out, the global model is unchanged this
		// round; the record below shows participated=0 honestly.
		comm := metrics.CommBytes(global.Params(), len(selected), len(participants))
		cumulative += comm
		dropped := len(selected) - len(participants)
		totalDropped += dropped
		rounds = append(rounds, metrics.Round{
			Regime: regime, Round: r,
			Accuracy: global.Accuracy(test), Loss: global.Loss(test, cfg.Lambda),
			Selected: len(selected), Participated: len(participants), Dropped: dropped,
			CommBytesRound: comm, CommBytesCumulative: cumulative,
		})
	}
	last := rounds[len(rounds)-1]
	return metrics.Summary{
		Regime: regime, FinalAccuracy: last.Accuracy, FinalLoss: last.Loss,
		TotalCommBytes: cumulative, TotalDropped: totalDropped,
	}, rounds
}

func runCentralized(cfg Config, train, test []model.Sample) (metrics.Summary, []metrics.Round) {
	m := model.New(cfg.Dim)
	rounds := make([]metrics.Round, 0, cfg.Rounds)
	for r := 1; r <= cfg.Rounds; r++ {
		m.Train(train, cfg.LocalEpochs, cfg.LR, cfg.Lambda)
		rounds = append(rounds, metrics.Round{
			Regime: RegimeCentralized, Round: r,
			Accuracy: m.Accuracy(test), Loss: m.Loss(test, cfg.Lambda),
		})
	}
	last := rounds[len(rounds)-1]
	return metrics.Summary{Regime: RegimeCentralized, FinalAccuracy: last.Accuracy, FinalLoss: last.Loss}, rounds
}

func runLocalOnly(cfg Config, shards [][]model.Sample, test []model.Sample) (metrics.Summary, []metrics.Round) {
	models := make([]model.Model, len(shards))
	for i := range models {
		models[i] = model.New(cfg.Dim)
	}
	rounds := make([]metrics.Round, 0, cfg.Rounds)
	for r := 1; r <= cfg.Rounds; r++ {
		accSum, lossSum, counted := 0.0, 0.0, 0
		for i, shard := range shards {
			if len(shard) == 0 {
				continue
			}
			models[i].Train(shard, cfg.LocalEpochs, cfg.LR, cfg.Lambda)
			accSum += models[i].Accuracy(test)
			lossSum += models[i].Loss(test, cfg.Lambda)
			counted++
		}
		rounds = append(rounds, metrics.Round{
			Regime: RegimeLocalOnly, Round: r,
			Accuracy: accSum / float64(counted), Loss: lossSum / float64(counted),
			Participated: counted,
		})
	}
	last := rounds[len(rounds)-1]
	return metrics.Summary{Regime: RegimeLocalOnly, FinalAccuracy: last.Accuracy, FinalLoss: last.Loss}, rounds
}

// WriteCSV writes one row per round per regime.
func (res Result) WriteCSV(w io.Writer) error {
	cw := csv.NewWriter(w)
	header := []string{"regime", "round", "accuracy", "loss", "selected", "participated", "dropped", "comm_bytes_round", "comm_bytes_cumulative"}
	if err := cw.Write(header); err != nil {
		return err
	}
	for _, r := range res.Rounds {
		row := []string{
			r.Regime, strconv.Itoa(r.Round),
			strconv.FormatFloat(r.Accuracy, 'f', 6, 64),
			strconv.FormatFloat(r.Loss, 'f', 6, 64),
			strconv.Itoa(r.Selected), strconv.Itoa(r.Participated), strconv.Itoa(r.Dropped),
			strconv.FormatInt(r.CommBytesRound, 10), strconv.FormatInt(r.CommBytesCumulative, 10),
		}
		if err := cw.Write(row); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

// WriteJSON writes config + summaries + all per-round records.
func (res Result) WriteJSON(w io.Writer) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(res)
}
