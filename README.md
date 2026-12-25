# Federated Learning Simulator (FedAvg from scratch, Go)

Phones, hospitals, and banks hold data that cannot be pooled in one
place — yet a model trained on only one device's skewed local data is
usually much worse than one trained on everyone's. Federated learning
is the standard answer: train locally, share only model updates, and
average them on a server. This project implements that loop
(FedAvg) **from scratch in Go, standard library only** — logistic
regression with manual gradient descent, IID vs Dirichlet label-skewed
non-IID client partitions, per-round client sampling and dropout, and
communication-cost accounting — then measures four regimes head-to-head
on the same seeded synthetic dataset: IID FedAvg, non-IID FedAvg,
centralized training, and local-only training with no federation.

Verified headline result (default run below, seed 42): federation
recovers almost all of the centralized accuracy without pooling data
(IID FedAvg **0.8970**, non-IID FedAvg **0.8900**, centralized
**0.8960**), while isolated clients training alone on their skewed
shards average only **0.7289**. The non-IID penalty is real but small
at 20 rounds and nearly closes by 60 rounds — expected for this convex
problem, and reported as measured rather than dramatised (details
under [Results](#results-verified-run)).

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Skills demonstrated

- **Machine learning from first principles** — binary logistic
  regression, cross-entropy loss, L2 regularisation, and analytic
  gradients verified against finite differences in tests.
- **Federated learning** — FedAvg rounds (broadcast → local epochs →
  sample-weighted averaging), client sampling, dropout modelling,
  Dirichlet non-IID partitioning (Gamma/Dirichlet samplers implemented
  from scratch), communication-cost accounting.
- **Go engineering** — stdlib-only module, small internal packages
  (`data`, `model`, `fed`, `metrics`, `sim`), flag-driven CLI,
  CSV/JSON export, deterministic seeded experiments.
- **Experimental method** — matched compute budgets across regimes,
  shared train/test split and initial model, honest reporting of a
  small non-IID effect, and stated limitations.
- **Testing** — gradient checks, hand-computed aggregation, partition
  skew/balance assertions, determinism, dropout edge cases
  (`go test ./...`, `go vet ./...`, `gofmt` clean).

## Quick start

Requires Go 1.23+. No external dependencies.

```bash
go run ./cmd/fedsim
go run ./cmd/fedsim -csv results.csv -json results.json
go test ./...
```

Useful flags (all optional): `-seed`, `-clients`, `-rounds`,
`-local-epochs`, `-lr`, `-train`, `-test`, `-dim`, `-sigma`,
`-fraction` (clients sampled per round), `-dropout` (probability a
selected client fails to return), `-alpha` (Dirichlet concentration;
smaller = more label skew). Try `-rounds 60` to watch the
IID/non-IID gap close, or `-dropout 0.5` to stress participation.

## Results (verified run)

Default configuration: seed 42, 20 clients, 20 rounds, 10 local
epochs, lr 0.2, 4,000 train / 1,000 test samples, 8 features,
sigma 1.15, sampling fraction 0.5 (10 clients/round), dropout 0.1,
Dirichlet alpha 0.1. Accuracy/loss are on the held-out test set.
This is the exact output of `go run ./cmd/fedsim`:

```text
config: seed=42 clients=20 rounds=20 local-epochs=10 lr=0.2 train=4000 test=1000 dim=8 sigma=1.15 fraction=0.5 dropout=0.1 alpha=0.1
regime             accuracy       loss       comm_bytes  dropped
iid-fedavg           0.8970     0.2570            26928       26
noniid-fedavg        0.8900     0.2596            26928       26
centralized          0.8960     0.2571                0        0
local-only           0.7289     0.6190                0        0
```

Reading the table:

- **Federation works here.** Both federated regimes land within
  0.7 points of centralized training, which sees all raw data pooled.
- **Non-IID costs a little.** At alpha 0.1 (most clients hold mostly
  one label), non-IID FedAvg trails IID by 0.0070 accuracy and 0.0026
  loss after 20 rounds. Re-running with `-rounds 60` narrows it to
  0.8990 vs 0.8970 — for a convex model with full-batch local training,
  averaging eventually undoes client drift. Deep networks are less
  forgiving; see `docs/RESEARCH.md` (FedProx, SCAFFOLD).
- **No federation is the expensive option.** Local-only clients
  (same non-IID shards, no averaging) average 0.7289 accuracy and
  0.6190 loss — the heterogeneity cost federation removes. Their
  accuracy also degrades over rounds as each model overfits its
  single-label-dominated shard.
- **Dropout is survivable, not free.** 26 of 200 selected clients
  dropped in the default run. With `-dropout 0.5` (111 dropped),
  non-IID FedAvg falls to 0.8840 accuracy / 0.2769 loss, while
  communication drops to 20,808 bytes because fewer updates are
  uploaded.
- **Communication accounting.** 26,928 bytes total per federated
  regime = 374 model transfers (200 downloads to selected clients +
  174 uploads from participants) × 9 parameters × 8 bytes. Assumption:
  float64 parameters, download charged to every selected client
  (including ones that then drop), upload only to participants, no
  compression or protocol overhead. Centralized/local-only report 0:
  centralized would instead move raw data (the thing federation
  avoids), and local-only never communicates.

Exports: `-csv` writes one row per round per regime (header + 80 rows
at defaults: accuracy, loss, selected/participated/dropped,
per-round and cumulative communication bytes); `-json` writes the
config, per-regime summaries, and all per-round records.

## How it works

- **Data** (`internal/data`) — synthetic and labelled as such: two
  balanced Gaussian classes in 8 dimensions (mirrored means with
  decaying per-feature signal, isotropic noise sigma 1.15), so the
  Bayes boundary is linear and logistic regression is the right model.
  Heterogeneity comes only from partitioning, the variable under study.
- **Partitioning** — IID: shuffled near-equal shards. Non-IID: per
  class, client proportions drawn from Dirichlet(alpha) via a
  from-scratch Marsaglia–Tsang Gamma sampler; small alpha concentrates
  each label on a few clients and makes shard sizes unequal.
- **Model** (`internal/model`) — logistic regression (8 weights +
  bias), full-batch gradient descent, L2 lambda 1e-4, zero init
  (deterministic; convex, so no symmetry to break).
- **FedAvg round** (`internal/fed`, `internal/sim`) — sample
  `fraction` of clients without replacement, apply seeded dropout,
  each survivor trains locally from the broadcast model, server takes
  the sample-weighted average. If every selected client drops, the
  global model is unchanged that round and the record says so.
- **Baselines** — centralized trains on the pooled set; local-only
  trains each non-IID client in isolation and reports the mean test
  accuracy/loss over non-empty shards. Both run the same number of
  epoch blocks as federated rounds, so compute budgets match.
- **Determinism** — every random stream derives from `-seed`; the two
  federated regimes share the sampling/dropout stream so they differ
  only in partitioning. Same config ⇒ identical output (tested).

## Project structure

```text
cmd/fedsim/          CLI: flags, summary table, CSV/JSON export
internal/data/       synthetic Gaussians, IID + Dirichlet non-IID partitions
internal/model/      logistic regression: loss, gradient, training
internal/fed/        FedAvg aggregation, client sampling, dropout
internal/metrics/    per-round record + communication accounting
internal/sim/        four-regime runner, config validation, exporters
docs/RESEARCH.md     FedAvg / FedProx / SCAFFOLD / survey notes
```

Each `internal/` package has tests: finite-difference gradient check
and learning test (`model`), IID balance vs non-IID skew (`data`),
hand-computed weighted average and sampling/dropout bounds (`fed`),
communication arithmetic (`metrics`), and end-to-end determinism,
learning, full-dropout freeze, config validation, and CSV/JSON export
(`sim`).

## Limitations

- Synthetic Gaussian data and a convex linear model: results show
  federation mechanics, not performance on any real dataset, and the
  small non-IID gap should not be extrapolated to deep networks.
- Single-process simulation: no network latency, no real devices, no
  secure aggregation or differential privacy. FedAvg alone is not a
  privacy guarantee — updates can leak information about local data.
- Label skew only (no feature skew or concept drift); dropout is
  i.i.d. per round (no correlated failures); full-batch local training
  instead of minibatch SGD.
- Communication bytes assume uncompressed float64; real systems send
  float32 or compressed updates.
- Default numbers are one seed (42). The CLI makes seed sweeps easy;
  conclusions above are stated for the verified default run.

## References

See [docs/RESEARCH.md](docs/RESEARCH.md): FedAvg (McMahan et al.,
2017, arXiv:1602.05629), FedProx (Li et al., 2020, arXiv:1812.06127),
SCAFFOLD (Karimireddy et al., 2020, arXiv:1910.06378), and the
federated learning survey (Li et al., 2020, arXiv:1908.07873).

## License

MIT — see [LICENSE](LICENSE).
