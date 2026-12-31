// Rust-like contract only. This file is intentionally not claimed as compiled.
// The Python fixture defines the canonical JSON and replay semantics.
#[derive(Clone)]
struct Event { id: u32, value: f64, parent: Option<u32> }
fn replay(events: &[Event]) -> f64 {
    let mut state = 0.0;
    for e in events { state = state * 0.97 + e.value * 0.03; }
    state
}
