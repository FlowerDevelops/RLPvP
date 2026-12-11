#ifndef PVPRL_PPO_H
#define PVPRL_PPO_H
#include "net.h"

typedef struct {
    float gamma;
    float lambda;
    float clip_eps;
    float lr_actor;
    float lr_critic;
    float grad_clip;
    int epochs;
    int minibatch;
} PPOConfig;

typedef struct {
    float *obs;       /* [T*OBS_DIM] */
    int   *actions;   /* [T*ACT_HEADS] */
    float *rewards;   /* [T] */
    float *dones;     /* [T] */
    float *values;    /* [T] */
    float *logps;     /* [T] */
    float *advs;      /* [T] */
    float *returns;   /* [T] */
    int capacity;
    int count;
} Rollout;

void rollout_init(Rollout *r, int capacity);
void rollout_free(Rollout *r);
void rollout_clear(Rollout *r);
void rollout_add(Rollout *r, const float *obs, const int action[ACT_HEADS], float reward, float done, float value, float logp);
void rollout_compute_gae(Rollout *r, float last_value, float gamma, float lambda);
void ppo_update(Actor *actor, Critic *critic, Rollout *r, const PPOConfig *cfg, unsigned int *seed,
                float *out_policy_loss, float *out_value_loss, float *out_entropy);

#endif
