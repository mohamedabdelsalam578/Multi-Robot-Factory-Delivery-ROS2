//! AI-assisted (Assignment 2): tabular Q-learning trainer matching factory_navigation_c

use crate::network::Random;

const N_ACTIONS: usize = 8;
const ALPHA: f64 = 0.5;
const GAMMA: f64 = 1.0;
const EPS_START: f64 = 1.0;
const EPS_END: f64 = 0.05;
const EPS_DECAY_FRAC: f64 = 0.8;
const INVALID_PENALTY: f64 = -10.0;
const MAX_EPISODE_STEPS: i32 = 120;

const MOVE_DR: [i32; N_ACTIONS] = [-1, 1, 0, 0, -1, -1, 1, 1];
const MOVE_DC: [i32; N_ACTIONS] = [0, 0, -1, 1, -1, 1, -1, 1];
const MOVE_STEP: [f64; N_ACTIONS] = [
    1.0, 1.0, 1.0, 1.0,
    1.4142135623730951, 1.4142135623730951, 1.4142135623730951, 1.4142135623730951,
];

fn idx(r: i32, c: i32, width: i32) -> usize {
    (r * width + c) as usize
}

fn argmax8(q: &[f32]) -> usize {
    let mut best = 0usize;
    for a in 1..N_ACTIONS {
        if q[a] > q[best] {
            best = a;
        }
    }
    best
}

fn epsilon_at(update: i64, updates: i64) -> f64 {
    let mut span = updates as f64 * EPS_DECAY_FRAC;
    if span < 1.0 {
        span = 1.0;
    }
    let mut t = update as f64 / span;
    if t > 1.0 {
        t = 1.0;
    }
    EPS_START + (EPS_END - EPS_START) * t
}

fn try_move(
    passable: &[u8],
    restricted: &[u8],
    height: i32,
    width: i32,
    r: i32,
    c: i32,
    a: usize,
) -> Option<(i32, i32)> {
    let dr = MOVE_DR[a];
    let dc = MOVE_DC[a];
    let rr = r + dr;
    let cc = c + dc;
    if rr < 0 || rr >= height || cc < 0 || cc >= width || passable[idx(rr, cc, width)] == 0 {
        return None;
    }
    if dr != 0
        && dc != 0
        && (passable[idx(r + dr, c, width)] == 0 || passable[idx(r, c + dc, width)] == 0)
    {
        return None;
    }
    // Leave-only: free -> restricted is invalid; all-zero restricted disables the rule.
    if restricted[idx(r, c, width)] == 0 && restricted[idx(rr, cc, width)] != 0 {
        return None;
    }
    Some((rr, cc))
}

/// Train one Q-table into `q_out` with shape height*width*8, matching the C trainer bit-for-bit.
/// Returns 0 on success (Rust allocation cannot fail here the way C malloc can).
pub fn train(
    passable: &[u8],
    costs: &[f32],
    restricted: &[u8],
    height: i32,
    width: i32,
    goal_r: i32,
    goal_c: i32,
    updates: i64,
    seed: u64,
    q_out: &mut [f32],
) -> i32 {
    let n = (height * width) as usize;
    q_out[..n * N_ACTIONS].fill(0.0);

    let mut states = Vec::with_capacity(n);
    for r in 0..height {
        for c in 0..width {
            if passable[idx(r, c, width)] != 0 && !(r == goal_r && c == goal_c) {
                states.push(idx(r, c, width));
            }
        }
    }
    if states.is_empty() {
        return 0;
    }

    let mut random = Random::seeded(seed);
    let n_states = states.len();

    let (mut r, mut c, mut steps) = (0, 0, 0);
    // updates counts sampled transitions, not episodes or planning sweeps.
    for u in 0..updates {
        if steps == 0 {
            let pick = ((random.uniform() * n_states as f64) as usize).min(n_states - 1);
            r = states[pick] as i32 / width;
            c = states[pick] as i32 % width;
        }
        let eps = epsilon_at(u, updates);
        let a = if random.uniform() < eps {
            ((random.uniform() * N_ACTIONS as f64) as usize).min(N_ACTIONS - 1)
        } else {
            let base = idx(r, c, width) * N_ACTIONS;
            argmax8(&q_out[base..base + N_ACTIONS])
        };
        let (nr, nc, reward) = match try_move(passable, restricted, height, width, r, c, a) {
            None => (r, c, INVALID_PENALTY),
            Some((nr, nc)) => (nr, nc, -(MOVE_STEP[a] * f64::from(costs[idx(nr, nc, width)]))),
        };
        let qa_i = idx(r, c, width) * N_ACTIONS + a;
        let mut target = reward;
        if !(nr == goal_r && nc == goal_c) {
            let base = idx(nr, nc, width) * N_ACTIONS;
            target += GAMMA * f64::from(q_out[base + argmax8(&q_out[base..base + N_ACTIONS])]);
        }
        q_out[qa_i] = (f64::from(q_out[qa_i]) + ALPHA * (target - f64::from(q_out[qa_i]))) as f32;
        r = nr;
        c = nc;
        steps += 1;
        if (r == goal_r && c == goal_c) || steps == MAX_EPISODE_STEPS {
            steps = 0;
        }
    }
    0
}
