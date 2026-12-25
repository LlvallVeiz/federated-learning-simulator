// Package metrics defines the per-round record every regime reports,
// including communication cost.
package metrics

// BytesPerParam is the assumed wire size of one parameter: float64.
// Real systems usually send float32 (or quantised/compressed values),
// so treat the byte counts as an upper-bound accounting unit, useful
// for comparing configurations rather than predicting a real bill.
const BytesPerParam = 8

// Round is one row of results: one communication round (federated
// regimes) or one equivalent block of local epochs (centralized and
// local-only regimes, which have no communication).
type Round struct {
	Regime              string  `json:"regime"`
	Round               int     `json:"round"`
	Accuracy            float64 `json:"accuracy"`
	Loss                float64 `json:"loss"`
	Selected            int     `json:"selected"`
	Participated        int     `json:"participated"`
	Dropped             int     `json:"dropped"`
	CommBytesRound      int64   `json:"comm_bytes_round"`
	CommBytesCumulative int64   `json:"comm_bytes_cumulative"`
}

// CommBytes accounts one federated round. Assumption: every selected
// client downloads the global model (params), and every client that
// survives dropout uploads its update (params). A dropped client
// therefore still costs the download — it received the model, then
// failed before/while returning. No compression, no protocol overhead.
func CommBytes(params, selected, participated int) int64 {
	return int64(params) * BytesPerParam * int64(selected+participated)
}

// Summary is the final line of a regime.
type Summary struct {
	Regime         string  `json:"regime"`
	FinalAccuracy  float64 `json:"final_accuracy"`
	FinalLoss      float64 `json:"final_loss"`
	TotalCommBytes int64   `json:"total_comm_bytes"`
	TotalDropped   int     `json:"total_dropped"`
}
