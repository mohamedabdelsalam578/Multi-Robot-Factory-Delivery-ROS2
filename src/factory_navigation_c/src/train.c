/* Double DQN and PPO (continuous actions) on 16 parallel training-arena episodes. Settings and
 * update rules follow the Stable-Baselines3 runs in train_navigation.py (course Lab 7 / Lab 8:
 * budget, network size, schedules, losses, gradient clipping, Adam settings, timeout bootstrapping),
 * so the backends can be compared. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

#define N NAV_ENVS
#define A NAV_DQN_ACTIONS

static int argmax(const float *values, int count)
{
    int best = 0;
    for (int k = 1; k < count; ++k)
        if (values[k] > values[best]) best = k;
    return best;
}

static void reset_all(const NavArenas *arenas, NavEpisode *episodes, float *states, NavRandom *random)
{
    for (int i = 0; i < N; ++i) {
        nav_episode_reset(arenas, &episodes[i], random);
        nav_observation(arenas, &episodes[i], states + i * NAV_INPUTS);
    }
}

/* ------------------------------------------------------------------ Double DQN */

int nav_train_double_dqn(const NavArenas *arenas, long steps, uint64_t seed, float *q_weights,
                         const NavTrainConfig *config)
{
    const double huber = config ? config->huber : 1.0;
    if (!(huber > 0.0) || !isfinite(huber))
        return -2;
    const long capacity = 200000;
    const int batch = 64, gradient_steps = N / 4, learning_starts = 5000, target_calls = 1000 / N;
    const double gamma = .99, rate = 3e-4, adam_eps = 1e-8, max_norm = 10.0;
    const long iterations = (steps + N - 1) / N;
    const int count = nav_parameter_count(A);
    NavRandom random, env_random;
    nav_random_seed(&random, seed);
    nav_random_seed(&env_random, seed + 1);

    float *online_p = malloc(sizeof(float) * count), *target_p = malloc(sizeof(float) * count);
    float *grad = malloc(sizeof(float) * count);
    float *obs = malloc(sizeof(float) * (size_t)capacity * NAV_INPUTS);
    float *next = malloc(sizeof(float) * (size_t)capacity * NAV_INPUTS);
    float *rewards = malloc(sizeof(float) * capacity);
    int *actions = malloc(sizeof(int) * capacity);
    unsigned char *terminal = malloc((size_t)capacity);
    NavAdam adam = {0};
    int status = -1;
    if (!online_p || !target_p || !grad || !obs || !next || !rewards || !actions || !terminal ||
        nav_adam_create(&adam, count) != 0)
        goto done;

    NavParams online, target;
    nav_params_bind(&online, online_p, A, NAV_RELU);
    nav_params_bind(&target, target_p, A, NAV_RELU);
    nav_init_uniform(&online, &random);
    memcpy(target_p, online_p, sizeof(float) * count);
    NavNetwork online_view = nav_params_view(&online), target_view = nav_params_view(&target);

    NavEpisode episodes[N];
    float states[N * NAV_INPUTS];
    reset_all(arenas, episodes, states, &env_random);
    long stored = 0, timesteps = 0;
    for (long step = 0; step < iterations; ++step) {
        double progress = (double)timesteps / (double)steps;          /* 1 - progress_remaining */
        double epsilon = progress < .7 ? 1.0 + (.05 - 1.0) * progress / .7 : .05;
        for (int i = 0; i < N; ++i) {
            float *state = states + i * NAV_INPUTS, q[A];
            int action;
            if (timesteps < learning_starts || nav_uniform(&random) < epsilon) {
                action = (int)(nav_uniform(&random) * A);
            } else {
                nav_forward_one(&online_view, state, q, NULL);
                action = argmax(q, A);
            }
            NavOutcome outcome;
            double reward = nav_step(arenas, &episodes[i], nav_dqn_actions[action][0], nav_dqn_actions[action][1],
                                     &outcome);
            long slot = stored % capacity;
            memcpy(obs + slot * NAV_INPUTS, state, sizeof(float) * NAV_INPUTS);
            nav_observation(arenas, &episodes[i], next + slot * NAV_INPUTS);
            actions[slot] = action;
            rewards[slot] = (float)reward;
            terminal[slot] = (unsigned char)outcome.terminated;      /* timeouts bootstrap */
            stored += 1;
            if (outcome.terminated || outcome.truncated) nav_episode_reset(arenas, &episodes[i], &env_random);
            nav_observation(arenas, &episodes[i], state);
        }
        timesteps += N;
        if (timesteps > learning_starts) {
            long available = stored < capacity ? stored : capacity;
            for (int g = 0; g < gradient_steps; ++g) {
                memset(grad, 0, sizeof(float) * count);
                for (int b = 0; b < batch; ++b) {
                    long k = (long)(nav_uniform(&random) * (double)available);
                    const float *s = obs + k * NAV_INPUTS, *s2 = next + k * NAV_INPUTS;
                    float q[A], q_next[A], q_target[A], d_out[A] = {0};
                    NavCache cache;
                    nav_forward_one(&online_view, s, q, &cache);
                    nav_forward_one(&online_view, s2, q_next, NULL);
                    nav_forward_one(&target_view, s2, q_target, NULL);
                    /* Double DQN: the online network picks the next action, the target scores it. */
                    double y = rewards[k] + (terminal[k] ? 0.0 : gamma * q_target[argmax(q_next, A)]);
                    double error = q[actions[k]] - y;
                    error = error > huber ? huber : (error < -huber ? -huber : error);   /* Huber loss */
                    d_out[actions[k]] = (float)(error / batch);
                    nav_backward_one(&online, s, &cache, d_out, grad);
                }
                double norm = sqrt(nav_square_norm(grad, count));
                if (norm > max_norm) nav_scale(grad, count, max_norm / (norm + 1e-6));
                nav_adam_step(&adam, online_p, grad, rate, adam_eps);
            }
        }
        if ((step + 1) % target_calls == 0) memcpy(target_p, online_p, sizeof(float) * count);
    }
    memcpy(q_weights, online_p, sizeof(float) * count);
    status = 0;
done:
    nav_adam_free(&adam);
    free(online_p); free(target_p); free(grad); free(obs); free(next);
    free(rewards); free(actions); free(terminal);
    return status;
}

/* ------------------------------------------------------------------ PPO, continuous actions */

/* log N(a; mean, exp(log_std)) summed over the two action dimensions. */
static double gaussian_log_prob(const double *a, const float *mean, const float *log_std)
{
    double total = 0.0;
    for (int k = 0; k < 2; ++k) {
        double z = (a[k] - mean[k]) / exp(log_std[k]);
        total += -0.5 * z * z - log_std[k] - 0.5 * log(2.0 * M_PI);
    }
    return total;
}

int nav_train_ppo(const NavArenas *arenas, long steps, uint64_t seed, float *actor_weights, float *log_std_out,
                  float *critic_weights)
{
    const int horizon = 2048 / N, epochs = 10, minibatch = 256;
    const double gamma = .99, lam = .95, clip = .2, entropy_coef = .005, value_coef = .5;
    const double max_norm = .5, rate = 3e-4, adam_eps = 1e-5;
    const int size = horizon * N;
    const long rollouts = (steps + size - 1) / size;
    const int actor_count = nav_parameter_count(2), critic_count = nav_parameter_count(1);
    NavRandom random, env_random;
    nav_random_seed(&random, seed);
    nav_random_seed(&env_random, seed + 1);

    float *actor_p = malloc(sizeof(float) * actor_count), *critic_p = malloc(sizeof(float) * critic_count);
    float *actor_grad = malloc(sizeof(float) * actor_count);
    float *critic_grad = malloc(sizeof(float) * critic_count);
    float *obs = malloc(sizeof(float) * (size_t)size * NAV_INPUTS);
    double *taken = malloc(sizeof(double) * (size_t)size * 2);
    int *order = malloc(sizeof(int) * size);
    double *log_prob = malloc(sizeof(double) * size), *values = malloc(sizeof(double) * size);
    double *rewards = malloc(sizeof(double) * size), *advantages = malloc(sizeof(double) * size);
    double *returns = malloc(sizeof(double) * size);
    unsigned char *dones = malloc((size_t)size);
    float log_std[2] = {0.f, 0.f}, log_std_grad[2];
    NavAdam actor_adam = {0}, critic_adam = {0}, std_adam = {0};
    int status = -1;
    if (!actor_p || !critic_p || !actor_grad || !critic_grad || !obs || !taken || !order || !log_prob ||
        !values || !rewards || !advantages || !returns || !dones ||
        nav_adam_create(&actor_adam, actor_count) != 0 || nav_adam_create(&critic_adam, critic_count) != 0 ||
        nav_adam_create(&std_adam, 2) != 0)
        goto done;

    NavParams actor, critic;
    nav_params_bind(&actor, actor_p, 2, NAV_TANH);
    nav_params_bind(&critic, critic_p, 1, NAV_TANH);
    nav_init_orthogonal(&actor, &random, sqrt(2.0), .01);   /* Stable-Baselines3 PPO gains */
    nav_init_orthogonal(&critic, &random, sqrt(2.0), 1.0);
    NavNetwork actor_view = nav_params_view(&actor), critic_view = nav_params_view(&critic);

    NavEpisode episodes[N];
    float states[N * NAV_INPUTS];
    reset_all(arenas, episodes, states, &env_random);
    for (long rollout = 0; rollout < rollouts; ++rollout) {
        for (int t = 0; t < horizon; ++t)
            for (int i = 0; i < N; ++i) {
                int n = t * N + i;
                float *state = states + i * NAV_INPUTS, mean[2], value;
                nav_forward_one(&actor_view, state, mean, NULL);
                nav_forward_one(&critic_view, state, &value, NULL);
                double a[2];
                for (int k = 0; k < 2; ++k) a[k] = mean[k] + exp(log_std[k]) * nav_normal(&random);
                NavOutcome outcome;
                double reward = nav_step(arenas, &episodes[i], a[0], a[1], &outcome);   /* clipped inside */
                memcpy(obs + n * NAV_INPUTS, state, sizeof(float) * NAV_INPUTS);
                nav_observation(arenas, &episodes[i], state);
                if (outcome.truncated) {                     /* timeout: bootstrap its value */
                    float last;
                    nav_forward_one(&critic_view, state, &last, NULL);
                    reward += gamma * last;
                }
                taken[2 * n] = a[0];
                taken[2 * n + 1] = a[1];
                log_prob[n] = gaussian_log_prob(a, mean, log_std);
                values[n] = value;
                rewards[n] = reward;
                dones[n] = (unsigned char)(outcome.terminated || outcome.truncated);
                if (dones[n]) {
                    nav_episode_reset(arenas, &episodes[i], &env_random);
                    nav_observation(arenas, &episodes[i], state);
                }
            }
        for (int i = 0; i < N; ++i) {                          /* generalized advantage estimation */
            float last;
            nav_forward_one(&critic_view, states + i * NAV_INPUTS, &last, NULL);
            double running = 0.0, next_value = last;
            for (int t = horizon - 1; t >= 0; --t) {
                int n = t * N + i;
                double alive = dones[n] ? 0.0 : 1.0;
                double delta = rewards[n] + gamma * next_value * alive - values[n];
                running = delta + gamma * lam * alive * running;
                advantages[n] = running;
                returns[n] = running + values[n];
                next_value = values[n];
            }
        }
        for (int epoch = 0; epoch < epochs; ++epoch) {
            for (int n = 0; n < size; ++n) order[n] = n;
            for (int n = size - 1; n > 0; --n) {               /* Fisher-Yates shuffle */
                int k = (int)(nav_uniform(&random) * (n + 1)), swap = order[n];
                order[n] = order[k];
                order[k] = swap;
            }
            for (int start = 0; start < size; start += minibatch) {
                int m = size - start < minibatch ? size - start : minibatch;
                const int *chosen = order + start;
                double mean_adv = 0.0, spread = 0.0;
                for (int b = 0; b < m; ++b) mean_adv += advantages[chosen[b]];
                mean_adv /= m;
                for (int b = 0; b < m; ++b) {
                    double d = advantages[chosen[b]] - mean_adv;
                    spread += d * d;
                }
                spread = sqrt(spread / (m > 1 ? m - 1 : 1)) + 1e-8;
                memset(actor_grad, 0, sizeof(float) * actor_count);
                memset(critic_grad, 0, sizeof(float) * critic_count);
                double std_grad[2] = {-entropy_coef, -entropy_coef};   /* entropy bonus: d/dlog_std = 1 */
                double sigma2[2] = {exp(2.0 * log_std[0]), exp(2.0 * log_std[1])};
                for (int b = 0; b < m; ++b) {
                    int n = chosen[b];
                    const float *x = obs + n * NAV_INPUTS;
                    const double *a = taken + 2 * n;
                    double adv = (advantages[n] - mean_adv) / spread;
                    float mean[2], d_mean[2], value, d_value;
                    NavCache actor_cache, critic_cache;
                    nav_forward_one(&actor_view, x, mean, &actor_cache);
                    double ratio = exp(gaussian_log_prob(a, mean, log_std) - log_prob[n]);
                    double clipped = ratio < 1.0 - clip ? 1.0 - clip : (ratio > 1.0 + clip ? 1.0 + clip : ratio);
                    int active = ratio * adv <= clipped * adv;   /* unclipped term is the minimum */
                    double d_logp = active ? -adv * ratio / m : 0.0;
                    for (int k = 0; k < 2; ++k) {
                        double diff = a[k] - mean[k];
                        d_mean[k] = (float)(d_logp * diff / sigma2[k]);
                        std_grad[k] += d_logp * (diff * diff / sigma2[k] - 1.0);
                    }
                    nav_backward_one(&actor, x, &actor_cache, d_mean, actor_grad);
                    nav_forward_one(&critic_view, x, &value, &critic_cache);
                    d_value = (float)(value_coef * 2.0 * (value - returns[n]) / m);
                    nav_backward_one(&critic, x, &critic_cache, &d_value, critic_grad);
                }
                log_std_grad[0] = (float)std_grad[0];
                log_std_grad[1] = (float)std_grad[1];
                double norm = sqrt(nav_square_norm(actor_grad, actor_count) + nav_square_norm(critic_grad, critic_count)
                                   + nav_square_norm(log_std_grad, 2));
                if (norm > max_norm) {
                    nav_scale(actor_grad, actor_count, max_norm / (norm + 1e-6));
                    nav_scale(critic_grad, critic_count, max_norm / (norm + 1e-6));
                    nav_scale(log_std_grad, 2, max_norm / (norm + 1e-6));
                }
                nav_adam_step(&actor_adam, actor_p, actor_grad, rate, adam_eps);
                nav_adam_step(&std_adam, log_std, log_std_grad, rate, adam_eps);
                nav_adam_step(&critic_adam, critic_p, critic_grad, rate, adam_eps);
            }
        }
    }
    memcpy(actor_weights, actor_p, sizeof(float) * actor_count);
    memcpy(log_std_out, log_std, sizeof log_std);
    memcpy(critic_weights, critic_p, sizeof(float) * critic_count);
    status = 0;
done:
    nav_adam_free(&actor_adam);
    nav_adam_free(&critic_adam);
    nav_adam_free(&std_adam);
    free(actor_p); free(critic_p); free(actor_grad); free(critic_grad); free(obs); free(taken);
    free(order); free(log_prob); free(values); free(rewards); free(advantages); free(returns); free(dones);
    return status;
}
