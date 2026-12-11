#ifndef PVPRL_NET_H
#define PVPRL_NET_H
#include "spec.h"

#define H1 64
#define H2 64

typedef struct {
    /* 2-layer MLP trunk+heads for policy (actor) */
    float w1[H1][OBS_DIM];
    float b1[H1];
    float w2[H2][H1];
    float b2[H2];
    /* heads */
    float wm[ACT_MOVE_N][H2];   float bm[ACT_MOVE_N];
    float ws[ACT_STRAFE_N][H2]; float bs[ACT_STRAFE_N];
    float wt[ACT_TURN_N][H2];   float bt[ACT_TURN_N];
    float wj[ACT_JUMP_N][H2];   float bj[ACT_JUMP_N];
    float wsp[ACT_SPRINT_N][H2];float bsp[ACT_SPRINT_N];
    float wa[ACT_ATTACK_N][H2]; float ba[ACT_ATTACK_N];
} Actor;

typedef struct {
    float w1[H1][OBS_DIM];
    float b1[H1];
    float w2[H2][H1];
    float b2[H2];
    float wv[H2];
    float bv;
} Critic;

typedef struct {
    /* cached forward pass for training */
    float obs[OBS_DIM];
    float h1[H1];
    float z1[H1];
    float h2[H2];
    float z2[H2];
    float logits_move[ACT_MOVE_N];
    float logits_strafe[ACT_STRAFE_N];
    float logits_turn[ACT_TURN_N];
    float logits_jump[ACT_JUMP_N];
    float logits_sprint[ACT_SPRINT_N];
    float logits_attack[ACT_ATTACK_N];
    float prob_move[ACT_MOVE_N];
    float prob_strafe[ACT_STRAFE_N];
    float prob_turn[ACT_TURN_N];
    float prob_jump[ACT_JUMP_N];
    float prob_sprint[ACT_SPRINT_N];
    float prob_attack[ACT_ATTACK_N];
    int action[ACT_HEADS];
    float logp[ACT_HEADS];
    float logp_total;
    float value;
    float entropy;
} ForwardCache;

void actor_init(Actor *a, unsigned int *seed);
void critic_init(Critic *c, unsigned int *seed);
void actor_forward(const Actor *a, const float *obs, ForwardCache *cache);
void critic_forward(const Critic *c, const float *obs, float *value_out, float *h1, float *z1, float *h2, float *z2);
void actor_sample(ForwardCache *cache, unsigned int *seed);
void actor_greedy(ForwardCache *cache);
float actor_logp_action(const Actor *a, const float *obs, const int action[ACT_HEADS], float *entropy_out);
void actor_copy(Actor *dst, const Actor *src);
void critic_copy(Critic *dst, const Critic *src);
void actor_soft_update(Actor *dst, const Actor *src, float tau); /* unused but handy */

/* Gradient accumulation structures */
typedef struct { Actor g; } ActorGrad;
typedef struct { Critic g; } CriticGrad;
void actor_grad_zero(ActorGrad *g);
void critic_grad_zero(CriticGrad *g);
/* accumulate gradients from one sample; returns logp_total and entropy */
void actor_backward(const Actor *a, const ForwardCache *cache, const int action[ACT_HEADS], float adv, ActorGrad *g, float *logp_out, float *entropy_out);
void critic_backward(const Critic *c, const float *obs, float target_value, CriticGrad *g, float *value_out, float *vloss_out);
void actor_apply(Actor *a, const ActorGrad *g, float lr, float clip_grad, int batch);
void critic_apply(Critic *c, const CriticGrad *g, float lr, float clip_grad, int batch);

int actor_save(const Actor *a, const char *path);
int actor_load(Actor *a, const char *path);
int critic_save(const Critic *c, const char *path);
int critic_load(Critic *c, const char *path);

#endif
