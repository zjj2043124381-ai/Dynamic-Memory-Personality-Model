// Independent fixed-point replay. Each line is a complete timestamp batch.
// Two-bit tokens are (context, observed label). A dash starts another person.
use std::collections::VecDeque;
use std::io::{self, BufRead};

type Count = [u64; 2]; // positives and observations
const S: u64 = 10_000;

fn rate(c: Count) -> u64 { (c[0] + 1) * S / (c[1] + 2) }

struct State {
    by_cue: [Count; 2],
    recent: VecDeque<Count>,
    q: u64,
    risk: [u64; 4],
}

impl State {
    fn new() -> Self {
        Self { by_cue: [[0; 2]; 2], recent: VecDeque::new(), q: 5000, risk: [2500; 4] }
    }
    fn predict(&self, cue: usize) -> ([u64; 4], u64) {
        let pool = |x: &[Count]| -> u64 {
            rate([x.iter().map(|v| v[0]).sum(), x.iter().map(|v| v[1]).sum()])
        };
        let r: Vec<Count> = self.recent.iter().copied().collect();
        let values = [pool(&self.by_cue), self.q, pool(&r), rate(self.by_cue[cue])];
        let (mut numerator, mut denom) = (0, 0);
        for i in 0..4 {
            let w = (1_000_000_000 / (self.risk[i]+250).pow(2)).max(1);
            numerator += w * values[i];
            denom += w;
        }
        (values, numerator / denom)
    }
    fn advance(&mut self, line: &str) -> Result<(), &'static str> {
        let (a, pred0) = self.predict(0);
        let (b, pred1) = self.predict(1);
        let mut sums = [0; 4];
        let mut num = 0;
        let mut wins = 0;
        for word in line.split_ascii_whitespace() {
            let (cue, y) = match word {
                "00" => (0, 0), "01" => (0, 1),
                "10" => (1, 0), "11" => (1, 1),
                _ => return Err("bad observation"),
            };
            for i in 0..4 {
                let v = if cue == 0 {a[i]} else {b[i]};
                sums[i] += v.abs_diff(y*S).pow(2);
            }
            self.by_cue[cue][0] += y;
            self.by_cue[cue][1] += 1;
            num += 1;
            wins += y;
        }
        if num == 0 { return Err("empty batch"); }
        self.recent.push_back([wins, num]);
        if self.recent.len() > 8 { self.recent.pop_front(); }
        let target = wins*S/num;
        let d = if self.q.abs_diff(target) < 3000 { 8 } else { 2 };
        self.q = (target+(d-1)*self.q)/d;
        for i in 0..4 {
            self.risk[i] = (7*self.risk[i] + sums[i]/(num*S))/8;
        }
        println!("{} {} {} {} {} {} {}", pred0, pred1, self.q,
                 self.risk[0], self.risk[1], self.risk[2], self.risk[3]);
        Ok(())
    }
}

fn main() -> Result<(), &'static str> {
    let mut state = State::new();
    for row in io::stdin().lock().lines() {
        let row = row.map_err(|_| "input")?;
        if row == "-" { state = State::new(); }
        else { state.advance(&row)?; }
    }
    Ok(())
}
