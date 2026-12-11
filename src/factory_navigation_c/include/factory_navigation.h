#ifndef FACTORY_NAVIGATION_H
#define FACTORY_NAVIGATION_H

/* Native C planner-free navigation for the factory fleet (course Labs 7-9 interface):
 * the arena simulator of navigation_env.ArenaEpisodes, the 29-64-64-n policy networks, the
 * per-cycle particle swarm and the Double DQN and PPO learners.
 * Weights use NumPy's layout: w[in][out], row-major. Arenas are navigation_arenas.packed(). */

#include <stdint.h>

#define NAV_BEAMS 24
#define NAV_RAYS_PER_BEAM 3
#define NAV_INPUTS (NAV_BEAMS + 5)
#define NAV_HIDDEN 64
#define NAV_DQN_ACTIONS 6
#define NAV_MAX_SEGMENTS 72
#define NAV_MAX_CIRCLES 8
#define NAV_MAX_MOVERS 2
#define NAV_PAIRS 64
#define NAV_PSO_PARTICLES 16

enum { NAV_RELU = 0, NAV_TANH = 1 };

/* A 29-64-64-n network whose weights are owned by the caller. */
typedef struct {
    int outputs, activation;
    const float *w1, *b1, *w2, *b2, *w3, *b3;
} NavNetwork;

typedef struct { uint64_t s[2]; } NavRandom;

/* Packed arenas: arrays owned by the caller (navigation_arenas.packed). */
typedef struct {
    int count;
    const double *segments;        /* [count][NAV_MAX_SEGMENTS][4]  x1 y1 x2 y2 */
    const int32_t *kinds;          /* [count][NAV_MAX_SEGMENTS]     0 wall, 1 zone edge */
    const int32_t *segment_count;  /* [count] */
    const double *circles;         /* [count][NAV_MAX_CIRCLES][3]   x y radius */
    const int32_t *circle_count;
    const double *movers;          /* [count][NAV_MAX_MOVERS][6]    ax ay bx by radius speed */
    const int32_t *mover_count;
    const double *pairs;           /* [count][NAV_PAIRS][4]         start x y, goal x y */
} NavArenas;

/* One episode: robot pose and measured velocity, goal, walker phases, steps taken. */
typedef struct {
    int arena, steps;
    double x, y, theta, v, w, gx, gy;
    double phase[NAV_MAX_MOVERS];
} NavEpisode;

typedef struct { int reached, collision, zone, terminated, truncated; } NavOutcome;

/* Optional Double DQN options. NULL means today: huber=1. */
typedef struct {
    double huber;            /* Huber delta (1 = today). Must be finite and > 0. */
} NavTrainConfig;

/* Number of floats in a packed network with `outputs` outputs. */
int nav_parameter_count(int outputs);
void nav_forward(const NavNetwork *net, const float *states, int count, float *out);

void nav_random_seed(NavRandom *random, uint64_t seed);
double nav_random_uniform(NavRandom *random);
double nav_beam_scale(void);

/* Normalised (forward, turn) in [-1, 1] -> (v, w): course scale_action, then the fleet limits. */
void nav_scale_action(double forward, double turn, double distance, double speed, double max_turn,
                      double *v, double *w);

void nav_episode_reset(const NavArenas *arenas, NavEpisode *episode, NavRandom *random);
void nav_episode_place(const NavArenas *arenas, NavEpisode *episode, int arena, int pair, double heading,
                       const double *phases);
void nav_observation(const NavArenas *arenas, const NavEpisode *episode, float *observation);
/* One 0.1 s step with a normalised action; returns the reward. */
double nav_step(const NavArenas *arenas, NavEpisode *episode, double forward, double turn, NavOutcome *outcome);

/* The swarm's cost of one normalised action for one observation, and the swarm itself: writes the
 * best normalised action. */
double nav_pso_cost(const float *observation, double forward, double turn);
void nav_pso(NavRandom *random, const float *observation, double *action);

/* Learners on 16 parallel training-arena episodes for `steps` transitions. Weights are written to
 * the caller's buffers. `config` may be NULL (today's huber=1). Return 0 on success, -1 on OOM,
 * -2 on invalid config (huber not finite or <= 0). */
int nav_train_double_dqn(const NavArenas *arenas, long steps, uint64_t seed, float *q_weights,
                         const NavTrainConfig *config);
int nav_train_ppo(const NavArenas *arenas, long steps, uint64_t seed, float *actor_weights, float *log_std,
                  float *critic_weights);

/* Tabular Q-learning: `updates` sampled transitions, random exploring starts, 8 actions.
 * Positive dimensions and costs, passable goal, buffers of height*width entries;
 * restricted is height*width flags (all zeros = no leave-only rule);
 * q_out holds height*width*8 floats. Returns 0 ok, -1 on allocation failure.
 * Constants match qlearn.py and qlearning.rs. */
int nav_train_qlearning(const uint8_t *passable, const float *costs, const uint8_t *restricted,
                        int height, int width, int goal_r, int goal_c, long updates, uint64_t seed,
                        float *q_out);

#endif
