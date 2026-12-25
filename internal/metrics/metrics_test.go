package metrics

import "testing"

// 9 params, 10 selected, 9 participated:
// (10 downloads + 9 uploads) * 9 params * 8 bytes = 1368.
func TestCommBytes(t *testing.T) {
	if got := CommBytes(9, 10, 9); got != 1368 {
		t.Errorf("CommBytes(9,10,9) = %d, want 1368", got)
	}
	if got := CommBytes(9, 0, 0); got != 0 {
		t.Errorf("CommBytes with no clients = %d, want 0", got)
	}
	// A dropped client still costs its download.
	if CommBytes(9, 10, 0) != 720 {
		t.Errorf("all-dropped round should cost downloads only, got %d", CommBytes(9, 10, 0))
	}
}
