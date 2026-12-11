#include "net.h"
#include "util.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static void softmax(const float *logits, float *probs, int n){
    float m = logits[0];
    for(int i=1;i<n;i++) if(logits[i]>m) m=logits[i];
    float s=0.f;
    for(int i=0;i<n;i++){ probs[i]=expf(logits[i]-m); s+=probs[i]; }
    if(s<=0.f){ float inv=1.f/(float)n; for(int i=0;i<n;i++) probs[i]=inv; return; }
    float inv=1.f/s; for(int i=0;i<n;i++) probs[i]*=inv;
}
static int sample_cat(const float *probs, int n, unsigned int *seed){
    float r = randf01(seed);
    float cum=0.f;
    for(int i=0;i<n;i++){ cum+=probs[i]; if(r<=cum) return i; }
    return n-1;
}
static float cat_entropy(const float *probs, int n){
    float e=0.f; for(int i=0;i<n;i++) if(probs[i]>1e-8f) e -= probs[i]*logf(probs[i]); return e;
}

void actor_init(Actor *a, unsigned int *seed){
    memset(a,0,sizeof(*a));
    float s1 = sqrtf(2.f/OBS_DIM);
    for(int i=0;i<H1;i++){ for(int j=0;j<OBS_DIM;j++) a->w1[i][j]=randn(seed)*s1; }
    float s2 = sqrtf(2.f/H1);
    for(int i=0;i<H2;i++){ for(int j=0;j<H1;j++) a->w2[i][j]=randn(seed)*s2; }
    float sh = 0.01f;
    for(int i=0;i<ACT_MOVE_N;i++) for(int j=0;j<H2;j++) a->wm[i][j]=randn(seed)*sh;
    for(int i=0;i<ACT_STRAFE_N;i++) for(int j=0;j<H2;j++) a->ws[i][j]=randn(seed)*sh;
    for(int i=0;i<ACT_TURN_N;i++) for(int j=0;j<H2;j++) a->wt[i][j]=randn(seed)*sh;
    for(int i=0;i<ACT_JUMP_N;i++) for(int j=0;j<H2;j++) a->wj[i][j]=randn(seed)*sh;
    for(int i=0;i<ACT_SPRINT_N;i++) for(int j=0;j<H2;j++) a->wsp[i][j]=randn(seed)*sh;
    for(int i=0;i<ACT_ATTACK_N;i++) for(int j=0;j<H2;j++) a->wa[i][j]=randn(seed)*sh;

    /* Bias toward sane defaults to avoid "spin forever" at initialization. */
    a->bm[1] = 0.4f;    /* move: prefer none */
    a->bs[1] = 0.4f;    /* strafe: prefer none */
    a->bt[ACT_TURN_N/2] = 1.0f;    /* turn: strongly prefer no-turn initially (center bin) */
    a->bj[0] = 0.6f;    /* jump: prefer no */
    a->bsp[0] = 0.2f;   /* sprint: slight no */
    a->ba[0] = 0.6f;    /* attack: prefer no until learned */
}
void critic_init(Critic *c, unsigned int *seed){
    memset(c,0,sizeof(*c));
    float s1 = sqrtf(2.f/OBS_DIM);
    for(int i=0;i<H1;i++){ for(int j=0;j<OBS_DIM;j++) c->w1[i][j]=randn(seed)*s1; }
    float s2 = sqrtf(2.f/H1);
    for(int i=0;i<H2;i++){ for(int j=0;j<H1;j++) c->w2[i][j]=randn(seed)*s2; }
    for(int j=0;j<H2;j++) c->wv[j]=randn(seed)*0.01f;
}

static void dense_relu(const float *in, int in_n, int out_n, const float *w, int w_stride, const float *b, float *z, float *h){
    for(int i=0;i<out_n;i++){
        float s=b[i];
        const float *row = w + (size_t)i*w_stride;
        for(int j=0;j<in_n;j++) s += row[j]*in[j];
        z[i]=s; h[i]=s>0.f?s:0.f;
    }
}

void actor_forward(const Actor *a, const float *obs, ForwardCache *cache){
    memcpy(cache->obs, obs, sizeof(float)*OBS_DIM);
    dense_relu(obs, OBS_DIM, H1, &a->w1[0][0], OBS_DIM, a->b1, cache->z1, cache->h1);
    dense_relu(cache->h1, H1, H2, &a->w2[0][0], H1, a->b2, cache->z2, cache->h2);
    for(int i=0;i<ACT_MOVE_N;i++){ float s=a->bm[i]; for(int j=0;j<H2;j++) s+=a->wm[i][j]*cache->h2[j]; cache->logits_move[i]=s; }
    for(int i=0;i<ACT_STRAFE_N;i++){ float s=a->bs[i]; for(int j=0;j<H2;j++) s+=a->ws[i][j]*cache->h2[j]; cache->logits_strafe[i]=s; }
    for(int i=0;i<ACT_TURN_N;i++){ float s=a->bt[i]; for(int j=0;j<H2;j++) s+=a->wt[i][j]*cache->h2[j]; cache->logits_turn[i]=s; }
    for(int i=0;i<ACT_JUMP_N;i++){ float s=a->bj[i]; for(int j=0;j<H2;j++) s+=a->wj[i][j]*cache->h2[j]; cache->logits_jump[i]=s; }
    for(int i=0;i<ACT_SPRINT_N;i++){ float s=a->bsp[i]; for(int j=0;j<H2;j++) s+=a->wsp[i][j]*cache->h2[j]; cache->logits_sprint[i]=s; }
    for(int i=0;i<ACT_ATTACK_N;i++){ float s=a->ba[i]; for(int j=0;j<H2;j++) s+=a->wa[i][j]*cache->h2[j]; cache->logits_attack[i]=s; }
    softmax(cache->logits_move, cache->prob_move, ACT_MOVE_N);
    softmax(cache->logits_strafe, cache->prob_strafe, ACT_STRAFE_N);
    softmax(cache->logits_turn, cache->prob_turn, ACT_TURN_N);
    softmax(cache->logits_jump, cache->prob_jump, ACT_JUMP_N);
    softmax(cache->logits_sprint, cache->prob_sprint, ACT_SPRINT_N);
    softmax(cache->logits_attack, cache->prob_attack, ACT_ATTACK_N);
}
void actor_sample(ForwardCache *c, unsigned int *seed){
    c->action[ACT_MOVE]=sample_cat(c->prob_move, ACT_MOVE_N, seed);
    c->action[ACT_STRAFE]=sample_cat(c->prob_strafe, ACT_STRAFE_N, seed);
    c->action[ACT_TURN]=sample_cat(c->prob_turn, ACT_TURN_N, seed);
    c->action[ACT_JUMP]=sample_cat(c->prob_jump, ACT_JUMP_N, seed);
    c->action[ACT_SPRINT]=sample_cat(c->prob_sprint, ACT_SPRINT_N, seed);
    c->action[ACT_ATTACK]=sample_cat(c->prob_attack, ACT_ATTACK_N, seed);
    c->logp[ACT_MOVE]=logf(fmaxf(c->prob_move[c->action[ACT_MOVE]],1e-8f));
    c->logp[ACT_STRAFE]=logf(fmaxf(c->prob_strafe[c->action[ACT_STRAFE]],1e-8f));
    c->logp[ACT_TURN]=logf(fmaxf(c->prob_turn[c->action[ACT_TURN]],1e-8f));
    c->logp[ACT_JUMP]=logf(fmaxf(c->prob_jump[c->action[ACT_JUMP]],1e-8f));
    c->logp[ACT_SPRINT]=logf(fmaxf(c->prob_sprint[c->action[ACT_SPRINT]],1e-8f));
    c->logp[ACT_ATTACK]=logf(fmaxf(c->prob_attack[c->action[ACT_ATTACK]],1e-8f));
    c->logp_total = c->logp[0]+c->logp[1]+c->logp[2]+c->logp[3]+c->logp[4]+c->logp[5];
    c->entropy = cat_entropy(c->prob_move,ACT_MOVE_N)+cat_entropy(c->prob_strafe,ACT_STRAFE_N)+
                 cat_entropy(c->prob_turn,ACT_TURN_N)+cat_entropy(c->prob_jump,ACT_JUMP_N)+
                 cat_entropy(c->prob_sprint,ACT_SPRINT_N)+cat_entropy(c->prob_attack,ACT_ATTACK_N);
}
void actor_greedy(ForwardCache *c){
    c->action[ACT_MOVE]=argmaxf(c->prob_move, ACT_MOVE_N);
    c->action[ACT_STRAFE]=argmaxf(c->prob_strafe, ACT_STRAFE_N);
    c->action[ACT_TURN]=argmaxf(c->prob_turn, ACT_TURN_N);
    c->action[ACT_JUMP]=argmaxf(c->prob_jump, ACT_JUMP_N);
    c->action[ACT_SPRINT]=argmaxf(c->prob_sprint, ACT_SPRINT_N);
    c->action[ACT_ATTACK]=argmaxf(c->prob_attack, ACT_ATTACK_N);
    c->logp_total=0.f; c->entropy=0.f;
}

void critic_forward(const Critic *c, const float *obs, float *value_out, float *h1, float *z1, float *h2, float *z2){
    dense_relu(obs, OBS_DIM, H1, &c->w1[0][0], OBS_DIM, c->b1, z1, h1);
    dense_relu(h1, H1, H2, &c->w2[0][0], H1, c->b2, z2, h2);
    float v=c->bv; for(int j=0;j<H2;j++) v += c->wv[j]*h2[j];
    *value_out=v;
}

void actor_copy(Actor *d, const Actor *s){ memcpy(d,s,sizeof(*d)); }
void critic_copy(Critic *d, const Critic *s){ memcpy(d,s,sizeof(*d)); }
void actor_soft_update(Actor *dst, const Actor *src, float tau){
    float *d=(float*)dst; const float *s=(const float*)src; size_t n=sizeof(Actor)/sizeof(float);
    for(size_t i=0;i<n;i++) d[i]=d[i]*(1.f-tau)+s[i]*tau;
}

void actor_grad_zero(ActorGrad *g){ memset(g,0,sizeof(*g)); }
void critic_grad_zero(CriticGrad *g){ memset(g,0,sizeof(*g)); }


void actor_backward(const Actor *a, const ForwardCache *cache, const int action[ACT_HEADS], float adv, ActorGrad *g, float *logp_out, float *entropy_out){
    /* recompute forward to be safe/consistent */
    ForwardCache c = *cache;
    /* ensure probs correspond to obs */
    actor_forward(a, c.obs, &c);
    /* compute logp/entropy for given action */
    float logp = 0.f, ent=0.f;
    const float *probs_arr[6] = {c.prob_move,c.prob_strafe,c.prob_turn,c.prob_jump,c.prob_sprint,c.prob_attack};
    int ns[6] = {ACT_MOVE_N,ACT_STRAFE_N,ACT_TURN_N,ACT_JUMP_N,ACT_SPRINT_N,ACT_ATTACK_N};
    for(int h=0;h<6;h++){ logp += logf(fmaxf(probs_arr[h][action[h]],1e-8f)); ent += cat_entropy(probs_arr[h],ns[h]); }
    if(logp_out) *logp_out = logp;
    if(entropy_out) *entropy_out = ent;

    /* gradient scale: we want to MAXIMIZE (adv*logp + ent_coef*ent). caller passes adv already scaled for PPO. */
    /* We'll apply +adv for logp term and +ent_coef inside. Here adv is the PPO coefficient (including sign/min). */
    const float ent_coef = 0.01f;
    float dh2[H2]; memset(dh2,0,sizeof(dh2));

    /* per-head */
    const int acts[6] = {action[0],action[1],action[2],action[3],action[4],action[5]};
    float *wgs[6] = {&g->g.wm[0][0], &g->g.ws[0][0], &g->g.wt[0][0], &g->g.wj[0][0], &g->g.wsp[0][0], &g->g.wa[0][0]};
    float *bgs[6] = {g->g.bm, g->g.bs, g->g.bt, g->g.bj, g->g.bsp, g->g.ba};
    const float *ws[6] = {&a->wm[0][0], &a->ws[0][0], &a->wt[0][0], &a->wj[0][0], &a->wsp[0][0], &a->wa[0][0]};

    for(int h=0;h<6;h++){
        int n=ns[h]; int act=acts[h]; const float *p=probs_arr[h];
        float sum_p_logp=0.f; for(int i=0;i<n;i++) sum_p_logp += p[i]*logf(fmaxf(p[i],1e-8f));
        for(int i=0;i<n;i++){
            float dlogp = ((i==act)?1.f:0.f) - p[i];
            float dent = -p[i]*(logf(fmaxf(p[i],1e-8f)) - sum_p_logp);
            float d = adv * dlogp + ent_coef * dent;
            bgs[h][i] += d;
            float *wg = wgs[h] + i*H2;
            const float *wrow = ws[h] + i*H2;
            for(int j=0;j<H2;j++){ wg[j] += d * c.h2[j]; dh2[j] += d * wrow[j]; }
        }
    }

    /* backprop through trunk */
    float dz2[H2];
    for(int j=0;j<H2;j++) dz2[j] = (c.z2[j] > 0.f) ? dh2[j] : 0.f;
    float dh1[H1]; memset(dh1,0,sizeof(dh1));
    for(int i=0;i<H2;i++){
        g->g.b2[i] += dz2[i];
        for(int j=0;j<H1;j++){ g->g.w2[i][j] += dz2[i]*c.h1[j]; dh1[j] += dz2[i]*a->w2[i][j]; }
    }
    float dz1[H1];
    for(int j=0;j<H1;j++) dz1[j] = (c.z1[j] > 0.f) ? dh1[j] : 0.f;
    for(int i=0;i<H1;i++){
        g->g.b1[i] += dz1[i];
        for(int j=0;j<OBS_DIM;j++){ g->g.w1[i][j] += dz1[i]*c.obs[j]; }
    }
}

void critic_backward(const Critic *cnet, const float *obs, float target_value, CriticGrad *g, float *value_out, float *vloss_out){
    float h1[H1], z1[H1], h2[H2], z2[H2], v=0.f;
    critic_forward(cnet, obs, &v, h1, z1, h2, z2);
    if(value_out) *value_out = v;
    float diff = v - target_value;
    if(vloss_out) *vloss_out = 0.5f * diff * diff;
    /* gradient of 0.5*(v-target)^2 is diff. We minimize -> subtract lr*grad. */
    float dv = diff;
    g->g.bv += dv;
    float dh2[H2]; memset(dh2,0,sizeof(dh2));
    for(int j=0;j<H2;j++){ g->g.wv[j] += dv * h2[j]; dh2[j] = dv * cnet->wv[j]; }
    float dz2[H2]; for(int j=0;j<H2;j++) dz2[j] = (z2[j]>0.f)?dh2[j]:0.f;
    float dh1[H1]; memset(dh1,0,sizeof(dh1));
    for(int i=0;i<H2;i++){ g->g.b2[i]+=dz2[i]; for(int j=0;j<H1;j++){ g->g.w2[i][j]+=dz2[i]*h1[j]; dh1[j]+=dz2[i]*cnet->w2[i][j]; } }
    float dz1[H1]; for(int j=0;j<H1;j++) dz1[j]=(z1[j]>0.f)?dh1[j]:0.f;
    for(int i=0;i<H1;i++){ g->g.b1[i]+=dz1[i]; for(int j=0;j<OBS_DIM;j++){ g->g.w1[i][j]+=dz1[i]*obs[j]; } }
}

static void apply_array(float *params, const float *grads, size_t n, float lr, float clip_grad, int batch, int sign){
    float scale = lr / (float)batch;
    for(size_t i=0;i<n;i++){
        float g = grads[i];
        if(g > clip_grad) g = clip_grad;
        if(g < -clip_grad) g = -clip_grad;
        params[i] += sign * scale * g; /* sign=+1 for gradient ascent, -1 for descent */
    }
}
void actor_apply(Actor *a, const ActorGrad *g, float lr, float clip_grad, int batch){
    /* ascent (we accumulated gradients of objective to maximize) */
    apply_array((float*)a, (const float*)&g->g, sizeof(Actor)/sizeof(float), lr, clip_grad, batch, +1);
}
void critic_apply(Critic *c, const CriticGrad *g, float lr, float clip_grad, int batch){
    /* descent (we accumulated gradients of loss to minimize) */
    apply_array((float*)c, (const float*)&g->g, sizeof(Critic)/sizeof(float), lr, clip_grad, batch, -1);
}

int actor_save(const Actor *a, const char *path){
    FILE *f=fopen(path,"wb"); if(!f) return -1;
    uint32_t magic=0x5056524C, ver=1; /* PVRL */
    fwrite(&magic,4,1,f); fwrite(&ver,4,1,f);
    fwrite(a,sizeof(*a),1,f);
    fclose(f); return 0;
}
/* Legacy 5-bin turn-head layout (checkpoints saved before the 9-bin expansion). */
typedef struct {
    float w1[H1][OBS_DIM]; float b1[H1];
    float w2[H2][H1]; float b2[H2];
    float wm[ACT_MOVE_N][H2]; float bm[ACT_MOVE_N];
    float ws[ACT_STRAFE_N][H2]; float bs[ACT_STRAFE_N];
    float wt[5][H2]; float bt[5];
    float wj[ACT_JUMP_N][H2]; float bj[ACT_JUMP_N];
    float wsp[ACT_SPRINT_N][H2]; float bsp[ACT_SPRINT_N];
    float wa[ACT_ATTACK_N][H2]; float ba[ACT_ATTACK_N];
} ActorOld5;
#define ACT_OLD5_TURN_N 5

int actor_load(Actor *a, const char *path){
    FILE *f=fopen(path,"rb"); if(!f) return -1;
    if(fseek(f,0,SEEK_END)!=0){fclose(f);return -1;}
    long sz=ftell(f);
    if(sz<0 || fseek(f,0,SEEK_SET)!=0){fclose(f);return -1;}
    uint32_t magic=0, ver=0; if(fread(&magic,4,1,f)!=1){fclose(f);return -1;}
    if(fread(&ver,4,1,f)!=1){fclose(f);return -1;}
    if(magic!=0x5056524C||ver!=1){fclose(f);return -1;}
    long new_size = 8 + (long)sizeof(*a);
    long old_size = 8 + (long)sizeof(ActorOld5);
    int ok;
    if(sz==new_size){
        ok = (fread(a,sizeof(*a),1,f)==1) ? 0 : -1;
    } else if(sz==old_size){
        /* Migrate 5-bin turn head (-18,-6,0,6,18) into the 9-bin head
         * (-36,-18,-9,-3,0,3,9,18,36): each new row takes the nearest old
         * row (0<-0, 1<-0, 2<-1, 3<-1, 4<-2, 5<-3, 6<-3, 7<-4, 8<-4), so an
         * old policy loads and plays, then fine-tunes under the new bins. */
        ActorOld5 o;
        if(fread(&o,sizeof(o),1,f)!=1){ fclose(f); return -1; }
        memset(a,0,sizeof(*a));
        memcpy(a->w1,o.w1,sizeof(a->w1)); memcpy(a->b1,o.b1,sizeof(a->b1));
        memcpy(a->w2,o.w2,sizeof(a->w2)); memcpy(a->b2,o.b2,sizeof(a->b2));
        memcpy(a->wm,o.wm,sizeof(a->wm)); memcpy(a->bm,o.bm,sizeof(a->bm));
        memcpy(a->ws,o.ws,sizeof(a->ws)); memcpy(a->bs,o.bs,sizeof(a->bs));
        {
            static const int from_old[9] = {0,0,1,1,2,3,3,4,4};
            for(int i=0;i<ACT_TURN_N;i++){
                int src = (i < (int)(sizeof(from_old)/sizeof(from_old[0]))) ? from_old[i] : ACT_OLD5_TURN_N-1;
                if(src<0) src=0; if(src>=ACT_OLD5_TURN_N) src=ACT_OLD5_TURN_N-1;
                memcpy(a->wt[i],o.wt[src],sizeof(float)*H2);
                a->bt[i]=o.bt[src];
            }
        }
        memcpy(a->wj,o.wj,sizeof(a->wj)); memcpy(a->bj,o.bj,sizeof(a->bj));
        memcpy(a->wsp,o.wsp,sizeof(a->wsp)); memcpy(a->bsp,o.bsp,sizeof(a->bsp));
        memcpy(a->wa,o.wa,sizeof(a->wa)); memcpy(a->ba,o.ba,sizeof(a->ba));
        ok=0;
    } else {
        ok=-1;
    }
    fclose(f); return ok;
}
int critic_save(const Critic *c, const char *path){
    FILE *f=fopen(path,"wb"); if(!f) return -1;
    uint32_t magic=0x50565243, ver=1; /* PVRC */
    fwrite(&magic,4,1,f); fwrite(&ver,4,1,f);
    fwrite(c,sizeof(*c),1,f); fclose(f); return 0;
}
int critic_load(Critic *c, const char *path){
    FILE *f=fopen(path,"rb"); if(!f) return -1;
    uint32_t magic=0, ver=0; if(fread(&magic,4,1,f)!=1){fclose(f);return -1;}
    if(fread(&ver,4,1,f)!=1){fclose(f);return -1;}
    if(magic!=0x50565243||ver!=1){fclose(f);return -1;}
    int ok=fread(c,sizeof(*c),1,f)==1; fclose(f); return ok?0:-1;
}
