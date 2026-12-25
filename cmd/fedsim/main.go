// Command fedsim runs the four-regime federated learning comparison
// (IID FedAvg vs non-IID FedAvg vs centralized vs local-only) and
// optionally exports per-round metrics as CSV and/or JSON.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/LlvallVeiz/federated-learning-simulator/internal/sim"
)

func main() {
	cfg := sim.DefaultConfig()
	fs := flag.NewFlagSet("fedsim", flag.ContinueOnError)
	fs.Int64Var(&cfg.Seed, "seed", cfg.Seed, "random seed (data, partitioning, sampling, dropout)")
	fs.IntVar(&cfg.Clients, "clients", cfg.Clients, "number of federated clients")
	fs.IntVar(&cfg.Rounds, "rounds", cfg.Rounds, "communication rounds (or equivalent epoch blocks)")
	fs.IntVar(&cfg.LocalEpochs, "local-epochs", cfg.LocalEpochs, "local epochs per client per round")
	fs.Float64Var(&cfg.LR, "lr", cfg.LR, "gradient descent learning rate")
	fs.IntVar(&cfg.TrainSize, "train", cfg.TrainSize, "training samples")
	fs.IntVar(&cfg.TestSize, "test", cfg.TestSize, "held-out test samples")
	fs.IntVar(&cfg.Dim, "dim", cfg.Dim, "feature dimension")
	fs.Float64Var(&cfg.Sigma, "sigma", cfg.Sigma, "Gaussian class noise (stddev)")
	fs.Float64Var(&cfg.Fraction, "fraction", cfg.Fraction, "fraction of clients sampled per round")
	fs.Float64Var(&cfg.Dropout, "dropout", cfg.Dropout, "probability a selected client drops out")
	fs.Float64Var(&cfg.Alpha, "alpha", cfg.Alpha, "Dirichlet alpha for non-IID label skew (smaller = more skewed)")
	csvPath := fs.String("csv", "", "write per-round metrics to this CSV file")
	jsonPath := fs.String("json", "", "write config+summaries+rounds to this JSON file")
	if err := fs.Parse(os.Args[1:]); err != nil {
		os.Exit(2)
	}

	res, err := sim.Run(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fedsim:", err)
		os.Exit(2)
	}

	fmt.Printf("config: seed=%d clients=%d rounds=%d local-epochs=%d lr=%g train=%d test=%d dim=%d sigma=%g fraction=%g dropout=%g alpha=%g\n",
		cfg.Seed, cfg.Clients, cfg.Rounds, cfg.LocalEpochs, cfg.LR, cfg.TrainSize, cfg.TestSize, cfg.Dim, cfg.Sigma, cfg.Fraction, cfg.Dropout, cfg.Alpha)
	fmt.Printf("%-16s %10s %10s %16s %8s\n", "regime", "accuracy", "loss", "comm_bytes", "dropped")
	for _, s := range res.Summaries {
		fmt.Printf("%-16s %10.4f %10.4f %16d %8d\n", s.Regime, s.FinalAccuracy, s.FinalLoss, s.TotalCommBytes, s.TotalDropped)
	}
	fmt.Println("note: accuracy/loss on the held-out synthetic test set; comm_bytes assumes float64 parameters,")
	fmt.Println("download for every selected client + upload for every participant (see internal/metrics).")
	fmt.Println("centralized/local-only report 0 comm_bytes: centralized would instead move raw data,")
	fmt.Println("and local-only accuracy is the mean over isolated non-IID client models.")

	if *csvPath != "" {
		if err := writeFile(*csvPath, res.WriteCSV); err != nil {
			fmt.Fprintln(os.Stderr, "fedsim:", err)
			os.Exit(1)
		}
		fmt.Println("wrote", *csvPath)
	}
	if *jsonPath != "" {
		if err := writeFile(*jsonPath, res.WriteJSON); err != nil {
			fmt.Fprintln(os.Stderr, "fedsim:", err)
			os.Exit(1)
		}
		fmt.Println("wrote", *jsonPath)
	}
}

func writeFile(path string, write func(io.Writer) error) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return write(f)
}
