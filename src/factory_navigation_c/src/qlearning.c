/* AI-assisted (Assignment 2): tabular Q-learning trainer for coarse route tables */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

#define N_ACTIONS 8
#define ALPHA 0.5
#define GAMMA 1.0
#define EPS_START 1.0
#define EPS_END 0.05
#define EPS_DECAY_FRAC 0.8
#define INVALID_PENALTY (-10.0)
#define MAX_EPISODE_STEPS 120

static const double MOVE_DR[N_ACTIONS] = {-1, 1, 0, 0, -1, -1, 1, 1};
static const double MOVE_DC[N_ACTIONS] = {0, 0, -1, 1, -1, 1, -1, 1};
static const double MOVE_STEP[N_ACTIONS] = {
    1.0, 1.0, 1.0, 1.0,
    1.4142135623730951, 1.4142135623730951, 1.4142135623730951, 1.4142135623730951
};

static int idx(int r, int c, int width)
{
    return r * width + c;
}

static int argmax8(const float *q)
{
    int best = 0;
    for (int a = 1; a < N_ACTIONS; ++a)
        if (q[a] > q[best]) best = a;
    return best;
}

static double epsilon_at(long update, long updates)
{
    double span = (double)updates * EPS_DECAY_FRAC;
    if (span < 1.0) span = 1.0;
    double t = (double)update / span;
    if (t > 1.0) t = 1.0;
    return EPS_START + (EPS_END - EPS_START) * t;
}

static int try_move(const uint8_t *passable, const uint8_t *restricted, int height, int width,
                    int r, int c, int a, int *nr, int *nc)
{
    int dr = (int)MOVE_DR[a], dc = (int)MOVE_DC[a];
    int rr = r + dr, cc = c + dc;
    if (rr < 0 || rr >= height || cc < 0 || cc >= width || !passable[idx(rr, cc, width)])
        return 0;
    if (dr && dc &&
        (!passable[idx(r + dr, c, width)] || !passable[idx(r, c + dc, width)]))
        return 0;
    /* Leave-only: free -> restricted is invalid; all-zero restricted disables the rule. */
    if (restricted && !restricted[idx(r, c, width)] && restricted[idx(rr, cc, width)])
        return 0;
    *nr = rr;
    *nc = cc;
    return 1;
}

int nav_train_qlearning(const uint8_t *passable, const float *costs, const uint8_t *restricted,
                        int height, int width, int goal_r, int goal_c, long updates, uint64_t seed,
                        float *q_out)
{
    const int n = height * width;
    float *Q = q_out;
    memset(Q, 0, sizeof(float) * (size_t)n * N_ACTIONS);

    int *states = (int *)malloc(sizeof(int) * (size_t)n);
    if (!states) return -1;
    int n_states = 0;
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c)
            if (passable[idx(r, c, width)] && !(r == goal_r && c == goal_c))
                states[n_states++] = idx(r, c, width);
    if (n_states == 0) {
        free(states);
        return 0;
    }

    NavRandom random;
    nav_random_seed(&random, seed);

    int r = 0, c = 0, steps = 0;
    /* updates counts sampled transitions, not episodes or planning sweeps. */
    for (long u = 0; u < updates; ++u) {
        if (steps == 0) {
            int pick = (int)(nav_uniform(&random) * n_states);
            if (pick >= n_states) pick = n_states - 1;
            r = states[pick] / width;
            c = states[pick] % width;
        }
        double eps = epsilon_at(u, updates);
        int a;
        if (nav_uniform(&random) < eps)
            a = (int)(nav_uniform(&random) * N_ACTIONS);
        else
            a = argmax8(Q + ((size_t)idx(r, c, width) * N_ACTIONS));
        if (a >= N_ACTIONS) a = N_ACTIONS - 1;

        int nr, nc;
        double reward;
        if (!try_move(passable, restricted, height, width, r, c, a, &nr, &nc)) {
            reward = INVALID_PENALTY;
            nr = r;
            nc = c;
        } else {
            reward = -(MOVE_STEP[a] * (double)costs[idx(nr, nc, width)]);
        }
        float *qa = Q + ((size_t)idx(r, c, width) * N_ACTIONS) + a;
        double target = reward;
        if (!(nr == goal_r && nc == goal_c)) {
            const float *qn = Q + ((size_t)idx(nr, nc, width) * N_ACTIONS);
            target += GAMMA * (double)qn[argmax8(qn)];
        }
        *qa = (float)((double)*qa + ALPHA * (target - (double)*qa));
        r = nr;
        c = nc;
        ++steps;
        if ((r == goal_r && c == goal_c) || steps == MAX_EPISODE_STEPS)
            steps = 0;
    }
    free(states);
    return 0;
}
