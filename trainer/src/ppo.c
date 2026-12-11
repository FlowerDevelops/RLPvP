#include "ppo.h"
#include "util.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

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

void ppo_update(Actor *actor, Critic *critic, Rollout *r, const PPOConfig *cfg, unsigned int *seed,
                float *out_policy_loss, float *out_value_loss, float *out_entropy){
    int T = r->count;
    if(T <= 0) { *out_policy_loss=0; *out_value_loss=0; *out_entropy=0; return; }
    int *idx = (int*)malloc(sizeof(int)*T);
    for(int i=0;i<T;i++) idx[i]=i;

    float total_pl=0.f, total_vl=0.f, total_ent=0.f; int total_n=0;
    int mb = cfg->minibatch > 0 ? cfg->minibatch : T;
    if(mb > T) mb = T;

    for(int epoch=0; epoch<cfg->epochs; epoch++){
        shuffle_int(idx, T, seed);
        for(int start=0; start < T; start += mb){
            int end = start + mb; if(end > T) end = T;
            int bsz = end-start;
            ActorGrad ag; CriticGrad cg;
            actor_grad_zero(&ag); critic_grad_zero(&cg);
            float mb_pl=0.f, mb_vl=0.f, mb_ent=0.f;
            for(int k=start; k<end; k++){
                int i = idx[k];
                float *obs = &r->obs[(size_t)i*OBS_DIM];
                int *act = &r->actions[(size_t)i*ACT_HEADS];
                float adv = r->advs[i];
                float old_logp = r->logps[i];
                float ret = r->returns[i];

                /* compute new logp and entropy */
                float new_logp=0.f, entropy=0.f;
                ForwardCache cache;
                actor_forward(actor, obs, &cache);
                /* evaluate action logp */
                const float *probs_arr[6] = {cache.prob_move,cache.prob_strafe,cache.prob_turn,cache.prob_jump,cache.prob_sprint,cache.prob_attack};
                int ns[6] = {ACT_MOVE_N,ACT_STRAFE_N,ACT_TURN_N,ACT_JUMP_N,ACT_SPRINT_N,ACT_ATTACK_N};
                for(int h=0;h<6;h++){ new_logp += logf(fmaxf(probs_arr[h][act[h]],1e-8f));
                    float e=0.f; for(int j=0;j<ns[h];j++){ float p=probs_arr[h][j]; if(p>1e-8f) e -= p*logf(p);} entropy+=e; }

                float ratio = expf(new_logp - old_logp);
                float surr1 = ratio * adv;
                float clipped_ratio = clampf(ratio, 1.0f - cfg->clip_eps, 1.0f + cfg->clip_eps);
                float surr2 = clipped_ratio * adv;
                float use_surr = fminf(surr1, surr2);
                /* PPO gradient: we want to maximize min(surr1,surr2).
                 * For the clipped case where surr2 is worse, gradient is zero.
                 * Also clamp when ratio is outside clip and adv pushes further out. */
                float adv_coeff = adv;
                int clipped = (surr2 < surr1);
                if(clipped){
                    /* if clipped, gradient through ratio is zero when it would go further out */
                    if((adv > 0.f && ratio > 1.0f + cfg->clip_eps) || (adv < 0.f && ratio < 1.0f - cfg->clip_eps)){
                        adv_coeff = 0.f;
                    } else {
                        adv_coeff = adv; /* still inside clipped region but surr2 smaller (edge) */
                    }
                }
                /* Note: our actor_backward adds adv_coeff * dlogp. That corresponds to gradient of adv_coeff*logp.
                 * For unclipped: d/dtheta ratio*adv = ratio*adv*dlogp => coeff = ratio*adv. */
                float grad_coeff = (adv_coeff == 0.f) ? 0.f : (ratio * adv_coeff);
                /* But if clipped and we decided to zero, keep zero. */
                if(clipped && ((adv > 0.f && ratio > 1.0f + cfg->clip_eps) || (adv < 0.f && ratio < 1.0f - cfg->clip_eps))){
                    grad_coeff = 0.f;
                } else {
                    grad_coeff = ratio * adv; /* standard PPO policy grad uses ratio*adv */
                    /* if surr2 was the min and ratio is clipped in the "bad" direction, zero gradient */
                    if(adv > 0.f && ratio > 1.0f + cfg->clip_eps) grad_coeff = 0.f;
                    if(adv < 0.f && ratio < 1.0f - cfg->clip_eps) grad_coeff = 0.f;
                }

                float lp2=0.f, ent2=0.f;
                actor_backward(actor, &cache, act, grad_coeff, &ag, &lp2, &ent2);

                float v=0.f, vloss=0.f;
                critic_backward(critic, obs, ret, &cg, &v, &vloss);

                mb_pl += -use_surr; /* report loss (negative objective) */
                mb_vl += vloss;
                mb_ent += entropy;
            }
            actor_apply(actor, &ag, cfg->lr_actor, cfg->grad_clip, bsz);
            critic_apply(critic, &cg, cfg->lr_critic, cfg->grad_clip, bsz);
            total_pl += mb_pl; total_vl += mb_vl; total_ent += mb_ent; total_n += bsz;
        }
    }
    free(idx);
    if(total_n<=0) total_n=1;
    *out_policy_loss = total_pl / total_n;
    *out_value_loss = total_vl / total_n;
    *out_entropy = total_ent / total_n;
}
