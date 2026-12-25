# Research notes

This simulator is a small, from-scratch implementation of the core
federated averaging loop, built to make three effects measurable:
statistical heterogeneity (non-IID client data), partial participation
(client sampling + dropout), and communication cost. The references
below are the ones the design is based on; what is implemented here
and what is deliberately left out is stated per reference.

## References

### FedAvg — the algorithm implemented here

H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas,
"Communication-Efficient Learning of Deep Networks from Decentralized
Data," *AISTATS*, 2017. arXiv:1602.05629.
<https://arxiv.org/abs/1602.05629>

The paper introduces Federated Averaging: each round, the server
broadcasts the current global model to a sampled subset of clients,
each client trains locally for several epochs on its own data, and the
server averages the returned models weighted by each client's number
of local samples. It also frames the two constraints that shape the
algorithm — data is non-IID and unbalanced across clients, and
communication is expensive relative to local computation, which is why
many local epochs per round are worthwhile.

Implemented here (`internal/fed`, `internal/sim`): client sampling by
fraction, local full-batch gradient descent for a configurable number
of epochs, sample-weighted averaging, and per-round communication
accounting. Adaptations for a teaching simulator: logistic regression
instead of a deep network, full-batch instead of minibatch SGD (exact
reproducibility from a seed), and all "clients" simulated in one
process (no network, no real data leaving anywhere).

### Heterogeneity and client drift — why non-IID hurts

T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith,
"Federated Optimization in Heterogeneous Networks" (FedProx),
*MLSys*, 2020. arXiv:1812.06127.
<https://arxiv.org/abs/1812.06127>

FedProx targets exactly the failure mode this simulator measures:
when client data distributions differ, local training pulls each
client model toward its own optimum ("client drift"), and plain
averaging of drifted models converges slower or worse. FedProx adds a
proximal term, (mu/2)||w - w_global||^2, to each client's objective to
limit that drift, and also tolerates clients doing partial local work
(stragglers).

Not implemented here — FedProx is the natural next step, and the
proximal term slots directly into `internal/model`'s gradient. The
dropout mechanism in this simulator is a simplified stand-in for the
straggler/partial-participation problem FedProx also addresses:
a selected client either returns a full update or nothing.

### Correcting drift with control variates

S. P. Karimireddy, S. Kale, M. Mohri, S. J. Reddi, S. U. Stich, and
A. T. Suresh, "SCAFFOLD: Stochastic Controlled Averaging for Federated
Learning," *ICML*, 2020. arXiv:1910.06378.
<https://arxiv.org/abs/1910.06378>

SCAFFOLD attacks the same client-drift problem differently: server
and client control variates estimate each client's gradient bias
relative to the global objective and correct local updates with them,
which the authors show removes the drift that slows FedAvg under
heterogeneity.

Not implemented here. It is listed because it explains *why* the
non-IID regime in this simulator lags at equal round counts, and
because comparing FedAvg vs FedProx vs SCAFFOLD on the same seeded
partition would be a clean extension of the current four-regime setup.

### Survey: challenges and open directions

T. Li, A. K. Sahu, A. Talwalkar, and V. Smith, "Federated Learning:
Challenges, Methods, and Future Directions," *IEEE Signal Processing
Magazine*, 2020. arXiv:1908.07873.
<https://arxiv.org/abs/1908.07873>

A survey of the field's main challenge areas — expensive
communication, systems heterogeneity (unreliable/slow devices),
statistical heterogeneity (non-IID data), and privacy — and the
methods proposed for each. This simulator touches the first three in
miniature (communication accounting, sampling/dropout, Dirichlet
label skew) and deliberately does not claim the fourth: FedAvg by
itself is not a privacy guarantee, since model updates can leak
information about local data; real deployments layer secure
aggregation and/or differential privacy on top, neither of which is
implemented here.

## Design choices in this project

- **Dirichlet label skew.** Non-IID shards are produced by drawing,
  per class, client proportions from a symmetric Dirichlet(alpha)
  (Gamma sampler implemented from scratch in `internal/data`) and
  allocating that class's samples accordingly. Small alpha (default
  0.1) concentrates each class on a few clients. This controls
  heterogeneity with one interpretable knob; it models label skew
  only, not feature skew or concept drift.
- **Convex model on synthetic Gaussians.** Logistic regression on two
  Gaussian classes has a linear Bayes boundary, so accuracy
  differences between regimes reflect the federation mechanics rather
  than model capacity. The trade-off, stated plainly: a convex problem
  is forgiving — with enough rounds the IID/non-IID gap here nearly
  closes, which would not be expected to hold as cleanly for deep
  networks. The local-only regime shows the heterogeneity cost that
  federation actually removes.
- **Communication accounting.** Bytes assume float64 parameters, a
  download for every selected client, and an upload for every
  participant (a dropped client still cost its download). No
  compression, quantisation, or protocol overhead — the numbers are
  for comparing configurations, not predicting a network bill.
- **Matched budgets.** Centralized and local-only run the same number
  of epoch blocks as the federated regimes run rounds, so regimes
  differ in what data each pass sees and whether models are averaged,
  not in how much local computation happens.
