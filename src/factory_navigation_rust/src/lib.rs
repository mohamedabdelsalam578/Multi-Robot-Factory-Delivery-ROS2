//! Rust planner-free navigation for the factory fleet: the arena simulator, the 29-64-64-n policy
//! networks, the per-cycle particle swarm and the Double DQN and PPO learners. Exports the same C
//! ABI as factory_navigation_c (see its factory_navigation.h), so Python can drive either library
//! through native_navigation.py.

mod environment;
mod network;
mod pso;
mod qlearning;
mod train;

use std::os::raw::{c_int, c_long};
use std::slice;

use environment::{Episode, NavArenas, Outcome, BEAM_SCALE};
use network::{forward_one, parameter_count, Net, Random, HIDDEN, INPUTS};

#[repr(C)]
pub struct NavNetwork {
    outputs: c_int,
    activation: c_int,
    w1: *const f32,
    b1: *const f32,
    w2: *const f32,
    b2: *const f32,
    w3: *const f32,
    b3: *const f32,
}

#[repr(C)]
pub struct NavTrainConfig {
    huber: f64,
}

#[no_mangle]
pub extern "C" fn nav_parameter_count(outputs: c_int) -> c_int {
    parameter_count(outputs as usize) as c_int
}

/// # Safety
/// `net` must point to valid weights; `states` holds `count` rows of 29 and `out` has room for
/// `count * outputs` floats.
#[no_mangle]
pub unsafe extern "C" fn nav_forward(net: *const NavNetwork, states: *const f32, count: c_int, out: *mut f32) {
    let n = &*net;
    let outputs = n.outputs as usize;
    let view = Net {
        outputs,
        activation: n.activation,
        w1: slice::from_raw_parts(n.w1, INPUTS * HIDDEN),
        b1: slice::from_raw_parts(n.b1, HIDDEN),
        w2: slice::from_raw_parts(n.w2, HIDDEN * HIDDEN),
        b2: slice::from_raw_parts(n.b2, HIDDEN),
        w3: slice::from_raw_parts(n.w3, HIDDEN * outputs),
        b3: slice::from_raw_parts(n.b3, outputs),
    };
    let count = count as usize;
    let states = slice::from_raw_parts(states, count * INPUTS);
    let out = slice::from_raw_parts_mut(out, count * outputs);
    for k in 0..count {
        forward_one(&view, &states[k * INPUTS..(k + 1) * INPUTS], &mut out[k * outputs..(k + 1) * outputs], None);
    }
}

/// # Safety
/// `random` must point to a writable NavRandom.
#[no_mangle]
pub unsafe extern "C" fn nav_random_seed(random: *mut Random, seed: u64) {
    *random = Random::seeded(seed);
}

/// # Safety
/// `random` must point to a valid NavRandom.
#[no_mangle]
pub unsafe extern "C" fn nav_random_uniform(random: *mut Random) -> f64 {
    (*random).uniform()
}

#[no_mangle]
pub extern "C" fn nav_beam_scale() -> f64 {
    BEAM_SCALE
}

/// # Safety
/// `v` and `w` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nav_scale_action(forward: f64, turn: f64, distance: f64, speed: f64, max_turn: f64,
                                          v: *mut f64, w: *mut f64) {
    let (a, b) = environment::scale_action(forward, turn, distance, speed, max_turn);
    *v = a;
    *w = b;
}

/// # Safety
/// `arenas`, `episode` and `random` must be valid.
#[no_mangle]
pub unsafe extern "C" fn nav_episode_reset(arenas: *const NavArenas, episode: *mut Episode, random: *mut Random) {
    environment::reset(&*arenas, &mut *episode, &mut *random);
}

/// # Safety
/// `arenas` and `episode` must be valid; `phases` holds NAV_MAX_MOVERS doubles; arena and pair in range.
#[no_mangle]
pub unsafe extern "C" fn nav_episode_place(arenas: *const NavArenas, episode: *mut Episode, arena: c_int,
                                           pair: c_int, heading: f64, phases: *const f64) {
    let phases = slice::from_raw_parts(phases, environment::MAX_MOVERS);
    environment::place(&*arenas, &mut *episode, arena as usize, pair as usize, heading, phases);
}

/// # Safety
/// `arenas` and `episode` must be valid and `observation` must have room for 29 floats.
#[no_mangle]
pub unsafe extern "C" fn nav_observation(arenas: *const NavArenas, episode: *const Episode, observation: *mut f32) {
    environment::observation(&*arenas, &*episode, slice::from_raw_parts_mut(observation, INPUTS));
}

/// # Safety
/// All pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn nav_step(arenas: *const NavArenas, episode: *mut Episode, forward: f64, turn: f64,
                                  outcome: *mut Outcome) -> f64 {
    let (reward, out) = environment::step(&*arenas, &mut *episode, forward, turn);
    *outcome = out;
    reward
}

/// # Safety
/// `observation` must hold 29 floats.
#[no_mangle]
pub unsafe extern "C" fn nav_pso_cost(observation: *const f32, forward: f64, turn: f64) -> f64 {
    let obs = slice::from_raw_parts(observation, INPUTS);
    pso::cost(&pso::Problem::new(obs), forward, turn)
}

/// # Safety
/// `random` must be valid, `observation` must hold 29 floats and `action` must have room for 2.
#[no_mangle]
pub unsafe extern "C" fn nav_pso(random: *mut Random, observation: *const f32, action: *mut f64) {
    let obs = slice::from_raw_parts(observation, INPUTS);
    let best = pso::search(&mut *random, obs);
    *action = best[0];
    *action.add(1) = best[1];
}

/// # Safety
/// `arenas` must be valid and `q_weights` must have room for nav_parameter_count(6) floats.
/// `config` may be null (today's huber=1).
#[no_mangle]
pub unsafe extern "C" fn nav_train_double_dqn(arenas: *const NavArenas, steps: c_long, seed: u64,
                                              q_weights: *mut f32, config: *const NavTrainConfig) -> c_int {
    let huber = if config.is_null() { None } else { Some((*config).huber) };
    match train::double_dqn(&*arenas, steps as usize, seed, huber) {
        Ok(q) => {
            slice::from_raw_parts_mut(q_weights, q.len()).copy_from_slice(&q);
            0
        }
        Err(code) => code,
    }
}

/// # Safety
/// `arenas` must be valid; the buffers must have room for nav_parameter_count(2), 2 and
/// nav_parameter_count(1) floats.
#[no_mangle]
pub unsafe extern "C" fn nav_train_ppo(arenas: *const NavArenas, steps: c_long, seed: u64, actor_weights: *mut f32,
                                       log_std: *mut f32, critic_weights: *mut f32) -> c_int {
    let (actor, std, critic) = train::ppo(&*arenas, steps as usize, seed);
    slice::from_raw_parts_mut(actor_weights, actor.len()).copy_from_slice(&actor);
    slice::from_raw_parts_mut(log_std, 2).copy_from_slice(&std);
    slice::from_raw_parts_mut(critic_weights, critic.len()).copy_from_slice(&critic);
    0
}

/// # Safety
/// `passable`, `costs` and `restricted` hold height*width entries; `q_out` holds height*width*8 floats.
#[no_mangle]
pub unsafe extern "C" fn nav_train_qlearning(
    passable: *const u8,
    costs: *const f32,
    restricted: *const u8,
    height: c_int,
    width: c_int,
    goal_r: c_int,
    goal_c: c_int,
    updates: c_long,
    seed: u64,
    q_out: *mut f32,
) -> c_int {
    let n = (height * width) as usize;
    let pas = slice::from_raw_parts(passable, n);
    let cost = slice::from_raw_parts(costs, n);
    let rest = slice::from_raw_parts(restricted, n);
    let q = slice::from_raw_parts_mut(q_out, n * 8);
    qlearning::train(pas, cost, rest, height, width, goal_r, goal_c, updates as i64, seed, q)
}
