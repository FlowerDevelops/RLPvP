#include "ppo.h"
#include "util.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#ifdef PVPRL_OMP
#include <omp.h>
#endif

void rollout_init(Rollout *r, int capacity){
    memset(r,0,sizeof(*r));
    r->capacity=capacity;
    r->obs = (float*)calloc((size_t)capacity*OBS_DIM, sizeof(float));
    r->actions = (int*)calloc((size_t)capacity*ACT_HEADS, sizeof(int));
    r->rewards = (float*)calloc(capacity, sizeof(float));
    r->dones = (float*)calloc(capacity, sizeof(float));
    r->values = (float*)calloc(capacity, sizeof(float));
    r->logps = (float*)calloc(capacity, sizeof(float));
    r->advs = (float*)calloc(capacity, sizeof(float));
    r->returns = (float*)calloc(capacity, sizeof(float));
    r->count=0;
}
void rollout_free(Rollout *r){
    free(r->obs); free(r->actions); free(r->rewards); free(r->dones);
    free(r->values); free(r->logps); free(r->advs); free(r->returns);
    memset(r,0,sizeof(*r));
}
void rollout_clear(Rollout *r){ r->count=0; }
void rollout_add(Rollout *r, const float *obs, const int action[ACT_HEADS], float reward, float done, float value, float logp){
    if(r->count >= r->capacity) return;
    int i = r->count++;
    memcpy(&r->obs[(size_t)i*OBS_DIM], obs, sizeof(float)*OBS_DIM);
    memcpy(&r->actions[(size_t)i*ACT_HEADS], action, sizeof(int)*ACT_HEADS);
    r->rewards[i]=reward; r->dones[i]=done; r->values[i]=value; r->logps[i]=logp;
}

void rollout_compute_gae(Rollout *r, float last_value, float gamma, float lambda){
    int T = r->count;
    float gae = 0.f;
    for(int t=T-1; t>=0; t--){
        float next_non_terminal = 1.0f - r->dones[t];
        float next_value = (t == T-1) ? last_value : r->values[t+1];
        float delta = r->rewards[t] + gamma * next_value * next_non_terminal - r->values[t];
        gae = delta + gamma * lambda * next_non_terminal * gae;
        r->advs[t] = gae;
        r->returns[t] = gae + r->values[t];
    }
    /* normalize advantages */
    float mean=0.f; for(int i=0;i<T;i++) mean += r->advs[i];
    mean /= (T>0?T:1);
    float var=0.f; for(int i=0;i<T;i++){ float d=r->advs[i]-mean; var+=d*d; }
    var /= (T>0?T:1);
    float std = sqrtf(var + 1e-8f);
    for(int i=0;i<T;i++) r->advs[i] = (r->advs[i]-mean)/std;
}

static void shuffle_int(int *arr, int n, unsigned int *seed){
    for(int i=n-1;i>0;i--){
        int j = (int)(rand_r(seed) % (unsigned int)(i+1));
        int tmp=arr[i]; arr[i]=arr[j]; arr[j]=tmp;
    }
}

/* Per-sample PPO gradient coefficient.
 * Net effect of the original clipped-surrogate logic:
 *   coeff = ratio*adv, zeroed when the ratio is outside the clip range
 *   in the direction the advantage would push it further out. */
static float ppo_grad_coeff(const ForwardCache *cache, const int *act, float adv, float old_logp,
                            const PPOConfig *cfg, float *use_surr_out, float *entropy_out){
    float new_logp = 0.f, entropy = 0.f;
    const float *probs_arr[6] = {cache->prob_move,cache->prob_strafe,cache->prob_turn,cache->prob_jump,cache->prob_sprint,cache->prob_attack};
    const int ns[6] = {ACT_MOVE_N,ACT_STRAFE_N,ACT_TURN_N,ACT_JUMP_N,ACT_SPRINT_N,ACT_ATTACK_N};
    for(int h=0;h<6;h++){
        new_logp += logf(fmaxf(probs_arr[h][act[h]],1e-8f));
        float e=0.f; for(int j=0;j<ns[h];j++){ float pp=probs_arr[h][j]; if(pp>1e-8f) e -= pp*logf(pp);} entropy+=e;
    }
    float ratio = expf(new_logp - old_logp);
    float surr1 = ratio * adv;
    float surr2 = clampf(ratio, 1.0f - cfg->clip_eps, 1.0f + cfg->clip_eps) * adv;
    *use_surr_out = fminf(surr1, surr2);
    *entropy_out = entropy;
    if((adv > 0.f && ratio > 1.0f + cfg->clip_eps) || (adv < 0.f && ratio < 1.0f - cfg->clip_eps)) return 0.f;
    return ratio * adv;
}

#ifdef PVPRL_OMP
static void add_actor_grad(ActorGrad *dst, const ActorGrad *src){
    float *d = (float*)dst; const float *s_ = (const float*)src;
    size_t n = sizeof(ActorGrad)/sizeof(float);
    for(size_t i=0;i<n;i++) d[i] += s_[i];
}
static void add_critic_grad(CriticGrad *dst, const CriticGrad *src){
    float *d = (float*)dst; const float *s_ = (const float*)src;
    size_t n = sizeof(CriticGrad)/sizeof(float);
    for(size_t i=0;i<n;i++) d[i] += s_[i];
}
#endif

void ppo_update(Actor *actor, Critic *critic, Rollout *r, const PPOConfig *cfg, unsigned int *seed,
                float *out_policy_loss, float *out_value_loss, float *out_entropy){
    int T = r->count;
    if(T <= 0) { *out_policy_loss=0; *out_value_loss=0; *out_entropy=0; return; }
    int *idx = (int*)malloc(sizeof(int)*T);
    for(int i=0;i<T;i++) idx[i]=i;

    float total_pl=0.f, total_vl=0.f, total_ent=0.f; int total_n=0;
    int mb = cfg->minibatch > 0 ? cfg->minibatch : T;
    if(mb > T) mb = T;

#ifdef PVPRL_OMP
    int nthr = omp_get_max_threads();
    if(nthr < 1) nthr = 1;
    if(nthr > 64) nthr = 64;
    ActorGrad *ags = (ActorGrad*)calloc((size_t)nthr, sizeof(ActorGrad));
    CriticGrad *cgs = (CriticGrad*)calloc((size_t)nthr, sizeof(CriticGrad));
    if(!ags || !cgs){ free(ags); free(cgs); ags=NULL; cgs=NULL; nthr=1; }
#else
    int nthr = 1;
#endif

    for(int epoch=0; epoch<cfg->epochs; epoch++){
        shuffle_int(idx, T, seed);
        for(int start=0; start < T; start += mb){
            int end = start + mb; if(end > T) end = T;
            int bsz = end-start;
            ActorGrad ag; CriticGrad cg;
            actor_grad_zero(&ag); critic_grad_zero(&cg);
            float mb_pl=0.f, mb_vl=0.f, mb_ent=0.f;

#ifdef PVPRL_OMP
            int use_parallel = (ags != NULL && bsz >= 128);
#else
            int use_parallel = 0;
#endif
            if(use_parallel){
                /* Weights are frozen for the whole minibatch (applied below), so
                 * per-sample gradients are independent and can be computed in
                 * parallel into per-thread buffers, then summed. Same math as
                 * the sequential path up to float summation order. */
#ifdef PVPRL_OMP
#pragma omp parallel reduction(+:mb_pl,mb_vl,mb_ent)
                {
                    int tid = omp_get_thread_num();
                    if(tid >= nthr) tid = nthr - 1;
                    actor_grad_zero(&ags[tid]);
                    critic_grad_zero(&cgs[tid]);
#pragma omp for schedule(static)
                    for(int k=start; k<end; k++){
                        int i = idx[k];
                        float *obs = &r->obs[(size_t)i*OBS_DIM];
                        int *act = &r->actions[(size_t)i*ACT_HEADS];
                        ForwardCache cache;
                        actor_forward(actor, obs, &cache);
                        float use_surr=0.f, entropy=0.f;
                        float grad_coeff = ppo_grad_coeff(&cache, act, r->advs[i], r->logps[i], cfg, &use_surr, &entropy);
                        float lp2=0.f, ent2=0.f;
                        actor_backward(actor, &cache, act, grad_coeff, &ags[tid], &lp2, &ent2);
                        float v=0.f, vloss=0.f;
                        critic_backward(critic, obs, r->returns[i], &cgs[tid], &v, &vloss);
                        mb_pl += -use_surr;
                        mb_vl += vloss;
                        mb_ent += entropy;
                    }
                }
                for(int t=0;t<nthr;t++){ add_actor_grad(&ag, &ags[t]); add_critic_grad(&cg, &cgs[t]); }
#endif
            } else {
                for(int k=start; k<end; k++){
                    int i = idx[k];
                    float *obs = &r->obs[(size_t)i*OBS_DIM];
                    int *act = &r->actions[(size_t)i*ACT_HEADS];
                    ForwardCache cache;
                    actor_forward(actor, obs, &cache);
                    float use_surr=0.f, entropy=0.f;
                    float grad_coeff = ppo_grad_coeff(&cache, act, r->advs[i], r->logps[i], cfg, &use_surr, &entropy);
                    float lp2=0.f, ent2=0.f;
                    actor_backward(actor, &cache, act, grad_coeff, &ag, &lp2, &ent2);
                    float v=0.f, vloss=0.f;
                    critic_backward(critic, obs, r->returns[i], &cg, &v, &vloss);
                    mb_pl += -use_surr;
                    mb_vl += vloss;
                    mb_ent += entropy;
                }
            }
            actor_apply(actor, &ag, cfg->lr_actor, cfg->grad_clip, bsz);
            critic_apply(critic, &cg, cfg->lr_critic, cfg->grad_clip, bsz);
            total_pl += mb_pl; total_vl += mb_vl; total_ent += mb_ent; total_n += bsz;
        }
    }
#ifdef PVPRL_OMP
    free(ags); free(cgs);
#endif
    free(idx);
    if(total_n<=0) total_n=1;
    *out_policy_loss = total_pl / total_n;
    *out_value_loss = total_vl / total_n;
    *out_entropy = total_ent / total_n;
}
