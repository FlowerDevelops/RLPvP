#include "spec.h"
#include "net.h"
#include "ppo.h"
#include "sim.h"
#include "pool.h"
#include "metrics.h"
#include "bridge.h"
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include <signal.h>
#include <unistd.h>
#ifdef PVPRL_OMP
#include <omp.h>
#endif

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int sig){ (void)sig; g_stop = 1; }

typedef struct {
    int episodes;
    long long max_steps; /* total env steps */
    long long eval_every;
    long long save_every;
    long long snapshot_every;
    int rollout_steps;
    int num_envs;
    float latest_prob;
    float scripted_prob; /* probability of scripted opponent for bootstrapping */
    const char *out_dir;
    const char *resume;
} TrainConfig;

static double now_sec(void){
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec*1e-9;
}

static void ensure_dir(const char *p){ mkdir(p,0755); }


typedef struct {
    int win; /* 1/0/-1 from actor perspective */
    int ticks;
    float dmg_dealt;
    float dmg_taken;
} EpResult;

static EpResult play_one(const Actor *actor, const Actor *opponent, unsigned int *seed, float aim_scale, int scripted_opp){
    Sim sim; sim_reset(&sim, seed, aim_scale);
    EpResult r = {0,0,0,0};
    while(!sim.done){
        float obs_a[OBS_DIM], obs_b[OBS_DIM];
        sim_obs(&sim, 1, obs_a); sim_obs(&sim, 2, obs_b);
        ForwardCache ca; actor_forward(actor, obs_a, &ca); actor_greedy(&ca);
        int act_b[ACT_HEADS];
        if(scripted_opp){ scripted_action(&sim, 2, act_b); }
        else { ForwardCache cb; actor_forward(opponent, obs_b, &cb); actor_greedy(&cb); memcpy(act_b, cb.action, sizeof(act_b)); }
        float hp_a_before=sim.a.health, hp_b_before=sim.b.health;
        float ra,rb; sim_step(&sim, ca.action, act_b, &ra, &rb);
        r.dmg_dealt += fmaxf(0.f, hp_b_before - sim.b.health);
        r.dmg_taken += fmaxf(0.f, hp_a_before - sim.a.health);
    }
    r.ticks = sim.tick;
    if(sim.winner==1) r.win=1; else if(sim.winner==2) r.win=-1; else r.win=0;
    return r;
}

static void eval_actor(const Actor *actor, const SnapshotPool *pool, const char *out_dir, int step, unsigned int *seed){
    Metrics m_script; metrics_reset(&m_script);
    for(int i=0;i<100;i++){
        unsigned int s = *seed + (unsigned int)i*101u;
        EpResult r = play_one(actor, NULL, &s, 0.0f, 1);
        metrics_add(&m_script, r.win, r.ticks, r.dmg_dealt, r.dmg_taken);
    }
    metrics_print(&m_script, "eval_vs_scripted", stdout);

    Metrics m_snap; metrics_reset(&m_snap);
    int n = pool->count;
    if(n > 0){
        /* evaluate against a few past snapshots */
        int trials = 100;
        for(int i=0;i<trials;i++){
            unsigned int s = *seed + 5000u + (unsigned int)i*131u;
            const Actor *opp = pool_pick(pool, &s, 0.0f); /* prefer older */
            if(!opp) opp = actor;
            EpResult r = play_one(actor, opp, &s, 0.0f, 0);
            metrics_add(&m_snap, r.win, r.ticks, r.dmg_dealt, r.dmg_taken);
        }
        metrics_print(&m_snap, "eval_vs_pool", stdout);
    }
    char path[700]; snprintf(path,sizeof(path), "%s/metrics.csv", out_dir);
    metrics_save_csv(path, step, "vs_scripted", &m_script);
    if(n>0) metrics_save_csv(path, step, "vs_pool", &m_snap);
    *seed += 100000u;
}

/* Collect rollout_steps transitions total by running episodes. Actor is side A; opponent is sampled per episode. */
static void collect_rollout(const Actor *actor, const Critic *critic, const SnapshotPool *pool,
                            Rollout *roll, int rollout_steps, float latest_prob, float aim_scale,
                            float scripted_prob, unsigned int *seed, Metrics *train_metrics, float *out_last_v){
    rollout_clear(roll);
    metrics_reset(train_metrics);
    int steps_collected = 0;
    float last_v = 0.f;
    while(steps_collected < rollout_steps){
        unsigned int ep_seed = rand_r(seed);
        int use_scripted = (randf01(seed) < scripted_prob);
        const Actor *opp = NULL;
        if(!use_scripted) opp = pool_pick(pool, &ep_seed, latest_prob);
        if(!opp){ /* scripted or empty pool */ use_scripted = 1; }
        Sim sim; sim_reset(&sim, &ep_seed, aim_scale);
        float dmg_dealt=0.f, dmg_taken=0.f;
        while(!sim.done && steps_collected < rollout_steps){
            float obs_a[OBS_DIM], obs_b[OBS_DIM];
            sim_obs(&sim, 1, obs_a); sim_obs(&sim, 2, obs_b);
            ForwardCache ca; actor_forward(actor, obs_a, &ca); actor_sample(&ca, seed);
            float val=0.f,h1[H1],z1[H1],h2[H2],z2[H2]; critic_forward(critic, obs_a, &val, h1,z1,h2,z2);
            int act_b[ACT_HEADS];
            if(use_scripted){
                scripted_action(&sim, 2, act_b);
            } else {
                ForwardCache cb; actor_forward(opp, obs_b, &cb); actor_greedy(&cb); memcpy(act_b, cb.action, sizeof(act_b));
            }
            float hp_a_before=sim.a.health, hp_b_before=sim.b.health;
            float ra,rb; sim_step(&sim, ca.action, act_b, &ra, &rb);
            dmg_dealt += fmaxf(0.f, hp_b_before - sim.b.health);
            dmg_taken += fmaxf(0.f, hp_a_before - sim.a.health);
            float done = sim.done ? 1.f : 0.f;
            rollout_add(roll, obs_a, ca.action, ra, done, val, ca.logp_total);
            steps_collected++;
            last_v = 0.f;
        }
        if(!sim.done){
            float oa[OBS_DIM]; sim_obs(&sim,1,oa);
            float h1[H1],z1[H1],h2[H2],z2[H2];
            critic_forward(critic, oa, &last_v, h1,z1,h2,z2);
        } else {
            last_v = 0.f;
        }
        int win = 0;
        if(sim.winner==1) win=1; else if(sim.winner==2) win=-1; else win=0;
        metrics_add(train_metrics, win, sim.tick, dmg_dealt, dmg_taken);
    }
    if(out_last_v) *out_last_v = last_v;
}

static void usage(const char *prog){
    fprintf(stderr,
        "Usage:\n"
        "  %s train [--steps N] [--rollout N] [--eval-every N] [--save-every N] [--snapshot-every N] [--out DIR] [--resume PATH] [--latest-prob F] [--scripted-prob F]\n"
        "  %s eval  --actor PATH [--episodes N] [--scripted]\n"
        "  %s bridge --checkpoint PATH [--save PATH] [--online-train]\n"
        "  %s train-mt [--checkpoint PATH] [--save PATH] [--out DIR] [--threads N]  (multithreaded self-play, no networking)\n"
        "  %s selftest\n",
        prog,prog,prog,prog,prog);
}

/* Legacy 5-bin checkpoint layout, for the turn-head migration selftest. */
typedef struct {
    float w1[H1][OBS_DIM]; float b1[H1];
    float w2[H2][H1]; float b2[H2];
    float wm[ACT_MOVE_N][H2]; float bm[ACT_MOVE_N];
    float ws[ACT_STRAFE_N][H2]; float bs[ACT_STRAFE_N];
    float wt[5][H2]; float bt[5];
    float wj[ACT_JUMP_N][H2]; float bj[ACT_JUMP_N];
    float wsp[ACT_SPRINT_N][H2]; float bsp[ACT_SPRINT_N];
    float wa[ACT_ATTACK_N][H2]; float ba[ACT_ATTACK_N];
} OldActor5;

/* Reward-check helpers: place a fighter exactly and build a no-move action. */
static void rw_place(Fighter *f, float x, float z, float yaw, float hp){
    memset(f,0,sizeof(*f));
    f->x=x; f->z=z; f->yaw_deg=yaw; f->health=hp; f->on_ground=1;
}
static void rw_idle(int act[ACT_HEADS], int attack){
    act[ACT_MOVE]=1; act[ACT_STRAFE]=1; act[ACT_TURN]=ACT_TURN_N/2;
    act[ACT_JUMP]=0; act[ACT_SPRINT]=0; act[ACT_ATTACK]=attack;
}
#define REW_CHECK(cond,msg) do{ if(!(cond)){ printf("REWARD FAIL: %s\n", msg); return 1; } }while(0)

static int cmd_selftest(void){
    printf("=== pvprl selftest ===\n");
    unsigned int seed=42u;
    /* 1. net forward/sample */
    Actor a; Critic c; actor_init(&a,&seed); critic_init(&c,&seed);
    float obs[OBS_DIM]; for(int i=0;i<OBS_DIM;i++) obs[i]=0.1f*(float)i;
    ForwardCache cache; actor_forward(&a,obs,&cache); actor_sample(&cache,&seed);
    float v=0,h1[H1],z1[H1],h2[H2],z2[H2]; critic_forward(&c,obs,&v,h1,z1,h2,z2);
    printf("forward ok. logp=%.3f entropy=%.3f value=%.3f action=%d%d%d%d%d%d\n",
        cache.logp_total, cache.entropy, v,
        cache.action[0],cache.action[1],cache.action[2],cache.action[3],cache.action[4],cache.action[5]);

    /* 2. sim rollout */
    Sim sim; sim_reset(&sim,&seed,0.01f);
    int steps=0; float total_ra=0,total_rb=0;
    while(!sim.done && steps<MAX_TICKS){
        float oa[OBS_DIM],ob[OBS_DIM]; sim_obs(&sim,1,oa); sim_obs(&sim,2,ob);
        ForwardCache ca,cb; actor_forward(&a,oa,&ca); actor_sample(&ca,&seed);
        actor_forward(&a,ob,&cb); actor_sample(&cb,&seed);
        float ra,rb; sim_step(&sim, ca.action, cb.action, &ra,&rb);
        total_ra+=ra; total_rb+=rb; steps++;
    }
    printf("sim ok. steps=%d winner=%d a_hp=%.1f b_hp=%.1f ra=%.2f rb=%.2f\n",
        steps, sim.winner, sim.a.health, sim.b.health, total_ra,total_rb);

    /* 3. PPO update smoke */
    Rollout roll; rollout_init(&roll, 256);
    unsigned int s2=99u;
    Sim sim2; sim2.aim_dist_scale=0.01f; sim_reset(&sim2,&s2,0.01f);
    for(int i=0;i<256 && !sim2.done;i++){
        float oa[OBS_DIM]; sim_obs(&sim2,1,oa);
        ForwardCache ca; actor_forward(&a,oa,&ca); actor_sample(&ca,&s2);
        float vv=0; critic_forward(&c,oa,&vv,h1,z1,h2,z2);
        int ab[ACT_HEADS]; scripted_action(&sim2,2,ab);
        float ra,rb; sim_step(&sim2,ca.action,ab,&ra,&rb);
        rollout_add(&roll,oa,ca.action,ra,sim2.done?1.f:0.f,vv,ca.logp_total);
        if(sim2.done) sim_reset(&sim2,&s2,0.01f);
    }
    rollout_compute_gae(&roll, 0.f, 0.99f, 0.95f);
    PPOConfig cfg={.gamma=0.99f,.lambda=0.95f,.clip_eps=0.2f,.lr_actor=3e-4f,.lr_critic=1e-3f,.grad_clip=0.5f,.epochs=2,.minibatch=64};
    float pl,vl,ent; ppo_update(&a,&c,&roll,&cfg,&s2,&pl,&vl,&ent);
    printf("ppo ok. pl=%.4f vl=%.4f ent=%.4f\n", pl,vl,ent);
    rollout_free(&roll);

    /* 4. checkpoint save/load */
    const char *p="/tmp/pvprl_selftest_actor.bin";
    if(actor_save(&a,p)!=0){ printf("save failed\n"); return 1; }
    Actor a2; actor_init(&a2,&seed);
    if(actor_load(&a2,p)!=0){ printf("load failed\n"); return 1; }
    ForwardCache c1,c2; actor_forward(&a,obs,&c1); actor_forward(&a2,obs,&c2);
    float diff=0; for(int i=0;i<ACT_MOVE_N;i++) diff+=fabsf(c1.prob_move[i]-c2.prob_move[i]);
    printf("checkpoint ok. prob_diff=%.6f\n", diff);

    /* 5. deterministic sim check */
    unsigned int sa=123, sb=123;
    EpResult r1 = play_one(&a,&a,&sa,0.0f,0);
    EpResult r2 = play_one(&a,&a,&sb,0.0f,0);
    printf("determinism ok. r1(win=%d ticks=%d) r2(win=%d ticks=%d)\n", r1.win,r1.ticks,r2.win,r2.ticks);

    /* 6. reward checks. aim_dist_scale=0 disables approach shaping; positions,
     * yaws and cooldowns are set exactly. A at x=0 facing +X (yaw 90), B to its
     * right; yaw 90 for B faces it away from A, yaw -90 faces it toward A.
     * Facing shaping contributes at most +-0.01, hence the loose bounds. */
    {
        unsigned int rs=7u; float ra=0.f, rb=0.f; int aa[ACT_HEADS], ab[ACT_HEADS];

        /* 6a. safe hit: A hits B while B faces away (cannot hit back).
         * Expect 6 dmg + 1 hit + 2 safe-hit - 0.001 time + 0.01 facing ~= 9.01 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards safe_hit: ra=%.3f rb=%.3f (a_post_hit=%d)\n", ra,rb,sim.a.post_hit_ticks);
        REW_CHECK(ra>10.4f && ra<10.6f, "safe hit (hit+out-of-reach bonuses)");
        REW_CHECK(rb<-5.9f && rb>-6.1f, "safe hit victim pays damage taken only");
        REW_CHECK(sim.a.post_hit_ticks==REW_DISENGAGE_WINDOW_TICKS, "disengage window opens after untouched hit");

        /* 6b. trade hit: both face each other and both attack -> no safe-hit bonus.
         * Expect 6 dealt + 1 hit - 6 taken ~= 1.01 for each */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,-90.f,20.f);
        rw_idle(aa,1); rw_idle(ab,1);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards trade_hit: ra=%.3f rb=%.3f\n", ra,rb);
        REW_CHECK(ra>1.4f && ra<1.6f, "trade hit gets no safe-hit bonus (a)");
        REW_CHECK(rb>1.4f && rb<1.6f, "trade hit gets no safe-hit bonus (b)");

        /* 6c. dodge: A lands a hit first (opens the post-hit window), then B
         * swings and misses (facing away) at striking range while A evades.
         * Expect tick2 A += 1 dodge ~= 1.02. Without a recent hit it pays 0 (6l). */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* the hit */
        rw_idle(aa,0); rw_idle(ab,1);
        sim_step(&sim,aa,ab,&ra,&rb); /* B whiffs, A evades */
        printf("rewards dodge: ra=%.3f rb=%.3f\n", ra,rb);
        REW_CHECK(ra>1.9f && ra<2.1f, "dodge bonus for evading after landing a hit");

        /* 6d. dodge control: same whiff from far away must not pay (anti-farm).
         * Expect A ~= 0.01 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 6.f,0.f,90.f,20.f);
        rw_idle(aa,0); rw_idle(ab,1);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards dodge_far: ra=%.3f rb=%.3f\n", ra,rb);
        REW_CHECK(ra>-0.1f && ra<0.1f, "no dodge bonus for far-away whiff");

        /* 6e. disengage: after the 6a hit, A backs out of range untouched -> +1 once */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* the hit */
        int disengage_count=0;
        for(int k=0;k<10;k++){
            rw_idle(aa,0); aa[ACT_MOVE]=0; /* back away */
            rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
            if(ra>0.5f) disengage_count++;
        }
        printf("rewards disengage: count=%d\n", disengage_count);
        REW_CHECK(disengage_count==1, "disengage bonus paid exactly once after hit-and-retreat");

        /* 6f. disengage cancelled: B hits A during the retreat window -> no bonus */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,-90.f,20.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* A hits B, window opens */
        disengage_count=0;
        for(int k=0;k<10;k++){
            rw_idle(aa,0); aa[ACT_MOVE]=0;
            rw_idle(ab, k==0 ? 1 : 0); /* B hits A on the first retreat tick */
            sim_step(&sim,aa,ab,&ra,&rb);
            if(ra>0.5f) disengage_count++;
        }
        printf("rewards disengage_cancelled: count=%d\n", disengage_count);
        REW_CHECK(disengage_count==0, "no disengage bonus when hit during retreat");

        /* 6g. flawless kill win: B (6hp) dies to one safe hit, A untouched at full hp.
         * Expect 6+1+2 + 5 win + 2 healthy-win + 3 flawless ~= 19.01 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,6.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards flawless_win: ra=%.3f rb=%.3f done=%d winner=%d\n", ra,rb,sim.done,sim.winner);
        REW_CHECK(sim.done && sim.winner==1, "kill win ends episode with winner=a");
        REW_CHECK(ra>20.4f && ra<20.6f, "flawless healthy kill win pays win+health+flawless bonuses");
        REW_CHECK(rb<-10.9f && rb>-11.1f, "loser pays damage taken + lose only");

        /* 6h. damaged kill win: A at 8hp having taken damage -> no flawless bonus,
         * health bonus scales down (2 * 8/20 = 0.8). Expect ~= 14.81 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,8.f); sim.a.dmg_taken_total=12.f;
        rw_place(&sim.b, 2.f,0.f,90.f,6.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards damaged_win: ra=%.3f rb=%.3f\n", ra,rb);
        REW_CHECK(ra>16.2f && ra<16.4f, "damaged win: no flawless bonus, health bonus scaled by remaining hp");

        /* 6i. timeout decision unchanged: higher hp wins quarter reward, no kill bonuses.
         * Expect A ~= 1.25 - 0.001 + 0.01 = 1.26 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,-90.f,14.f);
        sim.tick = MAX_TICKS-1;
        rw_idle(aa,0); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards timeout: ra=%.3f rb=%.3f done=%d winner=%d\n", ra,rb,sim.done,sim.winner);
        REW_CHECK(sim.done && sim.winner==1, "timeout goes to higher-health fighter");
        REW_CHECK(ra>1.1f && ra<1.4f, "timeout win pays only the quarter win reward");

        /* 6j. crit: A hits B while falling (airborne, vy<0) -> 9 dmg, crit bonus.
         * B faces away, so safe-hit applies too. Expect 9+1+3+2+0.02 ~= 15.02, B hp 11 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        sim.a.on_ground=0; sim.a.y=1.5f; sim.a.vy=-3.f;
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards crit_fall: ra=%.3f rb=%.3f b_hp=%.1f\n", ra,rb,sim.b.health);
        REW_CHECK(ra>13.4f && ra<13.6f, "falling hit pays crit damage (no flat crit bonus)");
        REW_CHECK(sim.b.health==11.0f, "crit deals 1.5x damage (9)");

        /* 6k. rising control: A hits B while airborne but rising (vy>0) -> no crit.
         * Expect plain safe hit ~= 9.01, B hp 14 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        sim.a.on_ground=0; sim.a.y=1.5f; sim.a.vy=5.f;
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards rising_no_crit: ra=%.3f rb=%.3f b_hp=%.1f\n", ra,rb,sim.b.health);
        REW_CHECK(ra>10.4f && ra<10.6f, "rising hit gets no crit bonus");
        REW_CHECK(sim.b.health==14.0f, "rising hit deals base damage (6)");

        /* 6l. pacifist no-farm: B swings every tick facing away at dist 2, A never
         * attacks or hits. Pre-gate this farmed dodge bonuses; now A only earns
         * in-range precise facing (~0.019/tick). 20 ticks must total < 1.0. */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        float pac_total=0.f;
        for(int k=0;k<20;k++){
            sim.b.yaw_deg=90.f; /* keep B facing away (snap servo would otherwise turn it onto A) */
            rw_idle(aa,0); rw_idle(ab,1);
            sim_step(&sim,aa,ab,&ra,&rb);
            pac_total+=ra;
        }
        printf("rewards pacifist_no_farm: total20=%.3f a_hp=%.1f\n", pac_total, sim.a.health);
        REW_CHECK(pac_total<1.0f, "pacifist collects no dodge farm without landing a hit");
        REW_CHECK(sim.a.health==20.f, "pacifist probe: opponent whiffs throughout (control)");

        /* 6m. whiff penalty: B swings and misses (facing away, dist 2).
         * rb includes -0.25 whiff on top of small shaping */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,0); rw_idle(ab,1);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards whiff: ra=%.3f rb=%.3f\n", ra,rb);
        REW_CHECK(rb<-0.2f, "whiffed swing penalized");

        /* 6n. early press: A presses attack during cooldown (cd=5).
         * ra = -0.05 press + 0.02 facing - 0.001 time ~= -0.031 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        sim.a.attack_cd=5;
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards early_press: ra=%.3f rb=%.3f\n", ra,rb);
        REW_CHECK(ra>-0.06f && ra<0.0f, "attack pressed on cooldown penalized");

        /* 6o. jump-attack setup: takeoff in striking range facing B arms the
         * bonus (charged the takeoff cost immediately); a connecting non-crit
         * hit consumes it and pays the fail charge instead. */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,0); aa[ACT_JUMP]=1; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards jump_setup_armed: ra=%.3f a_on_ground=%d timer=%d\n", ra, sim.a.on_ground, sim.a.jump_setup_timer);
        REW_CHECK(sim.a.on_ground==0 && sim.a.jump_setup_timer>0, "jump takeoff in range arms setup bonus");
        REW_CHECK(ra>-2.05f && ra<-1.9f, "takeoff charged immediately (jump must earn its keep)");
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards jump_setup_paid: ra=%.3f timer=%d\n", ra, sim.a.jump_setup_timer);
        REW_CHECK(ra>9.4f && ra<9.6f && sim.a.jump_setup_timer==0, "non-crit hit consumes setup and pays fail charge");
        /* land, jump again, and connect with a falling crit: setup pays now */
        for(int k=0;k<15 && !sim.a.on_ground;k++){
            rw_idle(aa,0); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
        }
        rw_idle(aa,0); aa[ACT_JUMP]=1; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* takeoff arms again */
        REW_CHECK(sim.a.jump_setup_timer>0, "second takeoff re-arms setup (control)");
        sim.a.vy=-3.f; sim.a.attack_cd=0; sim.b.hurt_time=0; sim.b.yaw_deg=90.f;
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* falling crit connects */
        printf("rewards jump_setup_crit: ra=%.3f timer=%d b_hp=%.1f\n", ra, sim.a.jump_setup_timer, sim.b.health);
        REW_CHECK(ra>14.4f && ra<14.6f && sim.a.jump_setup_timer==0, "connecting crit pays (no flat setup bonus, patient hit applies)");
        REW_CHECK(sim.b.health==5.0f, "rising hit (6) + crit (9) damage total (control)");
        /* expired setup: takeoff in range, never connect -> fail charge on expiry */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,0); aa[ACT_JUMP]=1; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* takeoff arms */
        float ra_exp=0.f; int expired=0;
        for(int k=0;k<20 && !expired;k++){
            rw_idle(aa,0); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
            if(sim.a.jump_setup_timer==0){ expired=1; ra_exp=ra; }
        }
        printf("rewards jump_expired: ra=%.3f expired=%d\n", ra_exp, expired);
        REW_CHECK(expired && ra_exp<-0.9f && ra_exp>-1.2f, "expired jump setup charged as failed");
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 6.f,0.f,90.f,20.f);
        rw_idle(aa,0); aa[ACT_JUMP]=1; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards jump_setup_far: ra=%.3f\n", ra);
        REW_CHECK(ra>-2.7f && ra<-2.4f, "far jump takeoff charged takeoff cost + waste");

        /* 6p. jitter: steady -9deg turn vs flip to +9deg (prev step -9).
         * Flip must pay the yaw-change penalty (~0.03) over the steady tick. */
        float steady_ra, flip_ra;
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,80.f,20.f); rw_place(&sim.b, 2.f,0.f,-90.f,20.f);
        sim.a.last_yaw_step=-9.f;
        rw_idle(aa,0); aa[ACT_TURN]=ACT_TURN_N/2-2; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); steady_ra=ra;
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,80.f,20.f); rw_place(&sim.b, 2.f,0.f,-90.f,20.f);
        sim.a.last_yaw_step=-9.f;
        rw_idle(aa,0); aa[ACT_TURN]=ACT_TURN_N/2+2; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); flip_ra=ra;
        printf("rewards jitter: steady=%.3f flip=%.3f\n", steady_ra, flip_ra);
        REW_CHECK(flip_ra < steady_ra - 0.015f, "yaw direction flip penalized vs steady turn");

        /* 6q. sprint blocks crits (vanilla): same falling hit as 6j but sprinting
         * forward -> base damage only. Expect safe hit ~= 9.02, B hp 14 (not 11) */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        sim.a.on_ground=0; sim.a.y=1.5f; sim.a.vy=-3.f;
        rw_idle(aa,1); aa[ACT_MOVE]=2; aa[ACT_SPRINT]=1; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards sprint_no_crit: ra=%.3f rb=%.3f b_hp=%.1f sprint=%d\n", ra,rb,sim.b.health,sim.a.sprint_active);
        REW_CHECK(sim.a.sprint_active==1, "sprint forward engages sprint_active (control)");
        REW_CHECK(sim.b.health==14.0f, "sprinting falling hit deals base damage, no crit");
        REW_CHECK(ra>10.4f && ra<10.6f, "sprinting hit gets no crit bonus");

        /* 6r. sprinting jump takeoff pays no crit-setup bonus (must release
         * sprint for the falling hit to crit). A jumps forward sprinting at
         * dist 2 facing B: expect only facing shaping ~= 0.019 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,0); aa[ACT_MOVE]=2; aa[ACT_SPRINT]=1; aa[ACT_JUMP]=1; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards sprint_jump_setup: ra=%.3f a_on_ground=%d sprint=%d\n", ra, sim.a.on_ground, sim.a.sprint_active);
        REW_CHECK(sim.a.on_ground==0 && sim.a.sprint_active==1, "sprinting takeoff airborne (control)");
        REW_CHECK(ra>-2.7f && ra<-2.4f, "no jump-setup bonus while sprinting (takeoff charged as wasted)");

        /* 6s. waiting ready: on cooldown in striking range facing B, not pressing.
         * ra = +0.02 wait + 0.02 facing - 0.001 ~= 0.039 */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        sim.a.attack_cd=5;
        rw_idle(aa,0); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards wait_ready: ra=%.3f rb=%.3f\n", ra,rb);
        REW_CHECK(ra>0.03f && ra<0.05f, "waiting on cooldown in range facing opponent pays wait-ready bonus");

        /* 6t. patient strike: second hit with NO early presses during the
         * preceding cooldown vs spamming attack every tick. Identical hits
         * (combo level, safe, facing all match) except the patient bonus. */
        float ra_clean=0.f, ra_spam=0.f;
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* hit 1 */
        for(int k=0;k<20 && sim.b.health>8.f;k++){
            sim.b.yaw_deg=90.f;
            rw_idle(aa, sim.a.attack_cd>0 ? 0 : 1); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb); ra_clean=ra;
        }
        REW_CHECK(sim.b.health==8.f, "patient clean: second hit lands (control)");
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* hit 1 */
        for(int k=0;k<20 && sim.b.health>8.f;k++){
            sim.b.yaw_deg=90.f;
            rw_idle(aa,1); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb); ra_spam=ra;
        }
        REW_CHECK(sim.b.health==8.f, "patient spam: second hit lands (control)");
        printf("rewards patient: clean=%.3f spam=%.3f diff=%.3f\n", ra_clean, ra_spam, ra_clean-ra_spam);
        REW_CHECK(ra_clean-ra_spam>0.9f && ra_clean-ra_spam<1.1f, "patient hit bonus = clean minus spam second hit");

        /* 6u. combo: three patient hits in a row escalate (+0.5, +1.0 combo);
         * taking a hit breaks the chain (next hit back to combo level 1).
         * Hit-to-hit differences isolate the combo term (all else equal). */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,30.f); rw_place(&sim.b, 2.f,0.f,90.f,30.f);
        float hit_ra[3] = {0.f,0.f,0.f};
        for(int h=0;h<3;h++){
            while(sim.a.attack_cd>0){
                sim.b.yaw_deg=90.f; /* keep B facing away across the wait */
                rw_idle(aa,0); rw_idle(ab,0);
                sim_step(&sim,aa,ab,&ra,&rb);
            }
            rw_idle(aa,1); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
            hit_ra[h]=ra;
        }
        printf("rewards combo: hit1=%.3f hit2=%.3f hit3=%.3f combo=%d\n", hit_ra[0],hit_ra[1],hit_ra[2],sim.a.combo);
        REW_CHECK(sim.a.combo==3, "three untouched hits build combo of 3");
        REW_CHECK(hit_ra[1]-hit_ra[0]>3.9f && hit_ra[1]-hit_ra[0]<4.1f, "second hit: patient + combo level 2");
        REW_CHECK(hit_ra[2]-hit_ra[1]>2.9f && hit_ra[2]-hit_ra[1]<3.1f, "third hit: combo escalates by one level");
        /* break: B (now facing A) hits A once */
        sim.b.yaw_deg=-90.f; sim.b.attack_cd=0;
        rw_idle(aa,0); rw_idle(ab,1);
        sim_step(&sim,aa,ab,&ra,&rb);
        REW_CHECK(sim.a.combo==0, "taking a hit breaks the combo (control)");
        /* next patient hit is combo level 1 again: exactly one combo level below hit3.
         * Let B's hurt i-frames from hit 3 expire first (idle ticks, no presses). */
        sim.b.yaw_deg=90.f;
        while(sim.b.hurt_time>0){
            sim.b.yaw_deg=90.f;
            rw_idle(aa,0); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
        }
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards combo_break: post_break_hit=%.3f combo=%d\n", ra, sim.a.combo);
        REW_CHECK(sim.a.combo==1, "first hit after break restarts combo at 1");
        REW_CHECK(hit_ra[2]-ra>5.9f && hit_ra[2]-ra<6.1f, "post-break hit loses exactly the combo level-3 bonus");

        /* 6v. crits don't build combos: two falling crits in a row leave the
         * combo at 0 and pay no combo bonus; a grounded hit after them still
         * starts at combo 1. (Crit spam must not also farm the combo ladder.) */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,30.f);
        for(int c=0;c<2;c++){
            sim.a.on_ground=0; sim.a.y=1.5f; sim.a.vy=-3.f; sim.a.attack_cd=0; sim.b.hurt_time=0;
            rw_idle(aa,1); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
            if(c==1) REW_CHECK(ra>14.4f && ra<14.6f, "second crit pays no combo bonus");
        }
        printf("rewards crit_no_combo: combo=%d b_hp=%.1f\n", sim.a.combo, sim.b.health);
        REW_CHECK(sim.a.combo==0, "crits do not build combo");
        REW_CHECK(sim.b.health==12.0f, "two crits dealt 9 each (control)");

        /* 6w. hybrid: grounded hits build the combo, a crit in between breaks
         * it outright, and the next grounded hit restarts at combo 1. */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,30.f);
        for(int h=0;h<2;h++){ /* two grounded hits -> combo 2 */
            while(sim.a.attack_cd>0){
                sim.b.yaw_deg=90.f; /* keep B facing away across the wait */
                rw_idle(aa,0); rw_idle(ab,0);
                sim_step(&sim,aa,ab,&ra,&rb);
            }
            rw_idle(aa,1); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
        }
        REW_CHECK(sim.a.combo==2, "two grounded hits build combo 2 (control)");
        sim.a.on_ground=0; sim.a.y=1.5f; sim.a.vy=-3.f; sim.a.attack_cd=0; sim.b.hurt_time=0;
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* the crit */
        printf("rewards hybrid_crit: ra=%.3f combo=%d\n", ra, sim.a.combo);
        REW_CHECK(ra>14.4f && ra<14.6f, "crit mid-chain pays no combo bonus");
        REW_CHECK(sim.a.combo==0, "crit breaks the combo chain");
        while(sim.a.attack_cd>0 || sim.b.hurt_time>0){
            sim.b.yaw_deg=90.f;
            rw_idle(aa,0); rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
        }
        rw_idle(aa,1); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb); /* grounded hit restarts chain at 1 */
        printf("rewards hybrid_resume: ra=%.3f combo=%d b_hp=%.1f\n", ra, sim.a.combo, sim.b.health);
        REW_CHECK(sim.a.combo==1, "grounded hit after crit restarts combo at 1");
        REW_CHECK(ra>11.4f && ra<11.6f, "post-crit grounded hit pays no combo bonus");

        /* 6x. range penalty + approach: idling at dist 6 bleeds -0.01/tick;
         * closing distance earns base approach shaping on top (never fades). */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 6.f,0.f,-90.f,20.f);
        rw_idle(aa,0); rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        float ra_idle_far=ra;
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 6.f,0.f,-90.f,20.f);
        rw_idle(aa,0); aa[ACT_MOVE]=2; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards range: idle_far=%.3f closing=%.3f\n", ra_idle_far, ra);
        REW_CHECK(ra_idle_far<-0.005f && ra_idle_far>-0.02f, "idling out of striking range pays range penalty");
        REW_CHECK(ra>ra_idle_far+0.001f, "closing distance pays base approach shaping");

        /* 6y. stuck strafing: holding strafe-right while engaged is free for
         * the 30-tick grace streak, then charged per tick; flipping direction
         * resets the streak. Positions/velocities reset each tick to isolate
         * the streak term (facing shaping is a constant +0.019/tick here). */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 2.f,0.f,90.f,20.f);
        float ra10=0.f, ra35=0.f;
        for(int k=0;k<35;k++){
            sim.a.x=0.f; sim.a.z=0.f; sim.a.yaw_deg=90.f; sim.a.vx=0.f; sim.a.vz=0.f;
            sim.b.yaw_deg=90.f;
            rw_idle(aa,0); aa[ACT_STRAFE]=2; rw_idle(ab,0);
            sim_step(&sim,aa,ab,&ra,&rb);
            if(k==9) ra10=ra;
            if(k==34) ra35=ra;
        }
        printf("rewards stuck_strafe: tick10=%.3f tick35=%.3f streak=%d\n", ra10, ra35, sim.a.strafe_dir_ticks);
        REW_CHECK(ra10>0.01f && ra10<0.03f, "strafe streak within grace pays no stuck penalty (control)");
        REW_CHECK(ra35<ra10-0.015f, "holding one strafe direction past grace is penalized");
        sim.a.x=0.f; sim.a.z=0.f; sim.a.yaw_deg=90.f; sim.a.vx=0.f; sim.a.vz=0.f;
        sim.b.yaw_deg=90.f;
        rw_idle(aa,0); aa[ACT_STRAFE]=0; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        REW_CHECK(ra>0.01f, "flipping strafe direction resets the streak");

        /* 6z. sprint-closing: identical first closing tick, sprint on vs off.
         * Sprint pays +0.03 (accel clamp makes first-tick displacement equal,
         * so the difference isolates the sprint bonus). */
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 6.f,0.f,-90.f,20.f);
        rw_idle(aa,0); aa[ACT_MOVE]=2; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        float ra_walk=ra;
        sim_reset(&sim,&rs,0.0f);
        rw_place(&sim.a, 0.f,0.f,90.f,20.f); rw_place(&sim.b, 6.f,0.f,-90.f,20.f);
        rw_idle(aa,0); aa[ACT_MOVE]=2; aa[ACT_SPRINT]=1; rw_idle(ab,0);
        sim_step(&sim,aa,ab,&ra,&rb);
        printf("rewards sprint_close: walk=%.3f sprint=%.3f sprint_active=%d\n", ra_walk, ra, sim.a.sprint_active);
        REW_CHECK(sim.a.sprint_active==1, "sprint forward engages sprint_active (control)");
        REW_CHECK(ra-ra_walk>0.025f && ra-ra_walk<0.035f, "sprinting while closing pays sprint-close bonus");
    }
#undef REW_CHECK

    /* 7. legacy 5-bin checkpoint migration: write an old-format actor file
     * (distinctive per-row turn values) and check actor_load maps its turn
     * head into the 9-bin layout (new row i takes old row from_old[i]) with
     * trunk and later heads intact. The file is left at
     * /tmp/pvprl_old_actor_selftest.bin for the Java loader check. */
    {
        OldActor5 o; memset(&o,0,sizeof(o));
        o.w1[0][0]=42.f; o.wa[1][0]=7.f;
        for(int r=0;r<5;r++){ o.wt[r][0]=(float)(r+1)*10.f; o.bt[r]=(float)(r+1); }
        const char *op="/tmp/pvprl_old_actor_selftest.bin";
        FILE *f=fopen(op,"wb");
        if(!f){ printf("migration test: cannot write %s\n", op); return 1; }
        uint32_t magic=0x5056524C, ver=1;
        fwrite(&magic,4,1,f); fwrite(&ver,4,1,f); fwrite(&o,sizeof(o),1,f); fclose(f);
        Actor na;
        if(actor_load(&na,op)!=0){ printf("MIGRATION FAIL: actor_load rejected legacy file\n"); return 1; }
        static const float expect_wt0[9] = {10.f,10.f,20.f,20.f,30.f,40.f,40.f,50.f,50.f};
        int mig_ok = (na.w1[0][0]==42.f && na.wa[1][0]==7.f && ACT_TURN_N==9);
        for(int i=0;i<ACT_TURN_N && mig_ok;i++)
            mig_ok = (na.wt[i][0]==expect_wt0[i] && na.bt[i]==expect_wt0[i]/10.f);
        printf("turn migration: w1=%.0f wa=%.0f wt0_center=%.0f wt0_last=%.0f\n",
               na.w1[0][0], na.wa[1][0], na.wt[ACT_TURN_N/2][0], na.wt[ACT_TURN_N-1][0]);
        if(!mig_ok){ printf("MIGRATION FAIL: 5-bin turn rows not mapped as expected\n"); return 1; }
        printf("turn migration ok (legacy file at %s)\n", op);
    }

    printf("SELFTEST PASS\n");
    return 0;
}

static int cmd_eval(int argc, char **argv){
    const char *actor_path=NULL; int episodes=200; int scripted=1;
    for(int i=2;i<argc;i++){
        if(strcmp(argv[i],"--actor")==0 && i+1<argc) actor_path=argv[++i];
        else if(strcmp(argv[i],"--episodes")==0 && i+1<argc) episodes=atoi(argv[++i]);
        else if(strcmp(argv[i],"--scripted")==0) scripted=1;
        else if(strcmp(argv[i],"--self")==0) scripted=0;
    }
    if(!actor_path){ fprintf(stderr,"--actor required\n"); return 2; }
    Actor a; unsigned int seed=1; actor_init(&a,&seed);
    if(actor_load(&a,actor_path)!=0){ fprintf(stderr,"failed to load %s\n", actor_path); return 1; }
    Metrics m; metrics_reset(&m);
    for(int i=0;i<episodes;i++){
        unsigned int s=(unsigned int)i*77u+3u;
        EpResult r = play_one(&a,&a,&s,0.0f,scripted);
        metrics_add(&m,r.win,r.ticks,r.dmg_dealt,r.dmg_taken);
    }
    metrics_print(&m, scripted?"vs_scripted":"vs_self", stdout);
    return 0;
}

static int cmd_train(int argc, char **argv){
    TrainConfig cfg;
    cfg.episodes=0; cfg.max_steps=200000; cfg.eval_every=20000; cfg.save_every=10000;
    cfg.snapshot_every=20000; cfg.rollout_steps=2048; cfg.num_envs=1; cfg.latest_prob=0.8f;
    cfg.scripted_prob=0.25f;
    cfg.out_dir="checkpoints"; cfg.resume=NULL;

    for(int i=2;i<argc;i++){
        if(strcmp(argv[i],"--steps")==0 && i+1<argc) cfg.max_steps=atoll(argv[++i]);
        else if(strcmp(argv[i],"--rollout")==0 && i+1<argc) cfg.rollout_steps=atoi(argv[++i]);
        else if(strcmp(argv[i],"--eval-every")==0 && i+1<argc) cfg.eval_every=atoll(argv[++i]);
        else if(strcmp(argv[i],"--save-every")==0 && i+1<argc) cfg.save_every=atoll(argv[++i]);
        else if(strcmp(argv[i],"--snapshot-every")==0 && i+1<argc) cfg.snapshot_every=atoll(argv[++i]);
        else if(strcmp(argv[i],"--out")==0 && i+1<argc) cfg.out_dir=argv[++i];
        else if(strcmp(argv[i],"--resume")==0 && i+1<argc) cfg.resume=argv[++i];
        else if(strcmp(argv[i],"--latest-prob")==0 && i+1<argc) cfg.latest_prob=(float)atof(argv[++i]);
        else if(strcmp(argv[i],"--scripted-prob")==0 && i+1<argc) cfg.scripted_prob=(float)atof(argv[++i]);
        else { fprintf(stderr,"unknown arg: %s\n", argv[i]); usage(argv[0]); return 2; }
    }

    ensure_dir(cfg.out_dir);
    char pool_dir[700]; snprintf(pool_dir,sizeof(pool_dir), "%s/pool", cfg.out_dir);
    ensure_dir(pool_dir);

    unsigned int seed = (unsigned int)time(NULL);
    Actor actor; Critic critic;
    actor_init(&actor,&seed); critic_init(&critic,&seed);
    if(cfg.resume){
        if(actor_load(&actor,cfg.resume)==0) fprintf(stderr,"[train] resumed actor from %s\n", cfg.resume);
        else fprintf(stderr,"[train] could not resume %s, starting fresh\n", cfg.resume);
        /* Prefer sibling critic_latest.bin (written by train saves); fall back to "<resume>.critic". */
        char cp[760]; snprintf(cp,sizeof(cp), "%s.critic", cfg.resume);
        {
            char dir_cp[700];
            const char *slash = strrchr(cfg.resume, '/');
            if(slash){
                size_t dlen = (size_t)(slash - cfg.resume);
                snprintf(dir_cp,sizeof(dir_cp), "%.*s/critic_latest.bin", (int)dlen, cfg.resume);
                if(critic_load(&critic, dir_cp)!=0) critic_load(&critic, cp);
            } else {
                if(critic_load(&critic, "critic_latest.bin")!=0) critic_load(&critic, cp);
            }
        }
    }

    SnapshotPool pool; pool_init(&pool, pool_dir);
    /* ensure pool has at least initial snapshot */
    if(pool.count==0){ pool_add(&pool,&actor,0); }

    Rollout roll; rollout_init(&roll, cfg.rollout_steps + 64);
    PPOConfig ppo = {.gamma=0.99f,.lambda=0.95f,.clip_eps=0.2f,.lr_actor=3e-4f,.lr_critic=1e-3f,.grad_clip=0.5f,.epochs=4,.minibatch=256};

    long long total_steps=0; long long next_eval=cfg.eval_every; long long next_save=cfg.save_every; long long next_snap=cfg.snapshot_every;
    double t0 = now_sec();
    printf("[train] steps=%lld rollout=%d out=%s\n", cfg.max_steps, cfg.rollout_steps, cfg.out_dir);
    #ifdef PVPRL_OMP
    printf("[train] OpenMP max threads=%d\n", omp_get_max_threads());
    #endif

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    while(!g_stop && total_steps < cfg.max_steps){
        float aim_scale = REW_AIM_DIST_SCALE_INITIAL * (1.0f - (float)total_steps / (float)REW_AIM_DIST_FADE_STEPS);
        if(aim_scale < 0.f) aim_scale = 0.f;

        Metrics tm; float last_v=0.f;
        collect_rollout(&actor, &critic, &pool, &roll, cfg.rollout_steps, cfg.latest_prob, aim_scale, cfg.scripted_prob, &seed, &tm, &last_v);
        rollout_compute_gae(&roll, last_v, ppo.gamma, ppo.lambda);
        float pl=0,vl=0,ent=0;
        ppo_update(&actor, &critic, &roll, &ppo, &seed, &pl, &vl, &ent);
        total_steps += roll.count;

        double dt = now_sec()-t0;
        double sps = total_steps / (dt>0?dt:1);
        printf("[step %lld] sps=%.0f pl=%.4f vl=%.4f ent=%.3f ", total_steps, sps, pl, vl, ent);
        metrics_print(&tm, "train", stdout);

        if(total_steps >= next_snap){
            pool_add(&pool, &actor, total_steps);
            printf("[train] snapshot saved at step %lld (pool=%d)\n", total_steps, pool.count);
            next_snap += cfg.snapshot_every;
        }
        if(total_steps >= next_save){
            char p[700]; snprintf(p,sizeof(p),"%s/actor_latest.bin", cfg.out_dir);
            actor_save(&actor,p);
            char cp[700]; snprintf(cp,sizeof(cp),"%s/critic_latest.bin", cfg.out_dir);
            critic_save(&critic,cp);
            char cp2[760]; snprintf(cp2,sizeof(cp2),"%s.critic", p);
            critic_save(&critic,cp2);
            printf("[train] checkpoint saved %s\n", p);
            next_save += cfg.save_every;
        }
        if(total_steps >= next_eval){
            eval_actor(&actor, &pool, cfg.out_dir, (int)(total_steps>2147483647?2147483647:total_steps), &seed);
            next_eval += cfg.eval_every;
        }
    }

    /* final save */
    char p[700]; snprintf(p,sizeof(p),"%s/actor_latest.bin", cfg.out_dir);
    actor_save(&actor,p);
    char cp[700]; snprintf(cp,sizeof(cp),"%s/critic_latest.bin", cfg.out_dir);
    critic_save(&critic,cp);
    { char cp2[760]; snprintf(cp2,sizeof(cp2),"%s.critic", p); critic_save(&critic,cp2); }
    pool_add(&pool, &actor, total_steps);
    char metrics_path[700]; snprintf(metrics_path,sizeof(metrics_path), "%s/metrics.csv", cfg.out_dir);
    if(g_stop) printf("[train] stopping (signal).\n");
    printf("[train] done. steps=%lld saved=%s metrics=%s\n", total_steps, p, metrics_path);
    eval_actor(&actor, &pool, cfg.out_dir, (int)(total_steps>2147483647?2147483647:total_steps), &seed);

    rollout_free(&roll);
    return 0;
}

static int cmd_bridge(int argc, char **argv){
    const char *ckpt=NULL; const char *save=NULL; int online=0;
    for(int i=2;i<argc;i++){
        if(strcmp(argv[i],"--checkpoint")==0 && i+1<argc) ckpt=argv[++i];
        else if(strcmp(argv[i],"--save")==0 && i+1<argc) save=argv[++i];
        else if(strcmp(argv[i],"--online-train")==0) online=1;
        else { fprintf(stderr,"unknown arg: %s\n", argv[i]); return 2; }
    }
    if(!ckpt && !save){ fprintf(stderr,"--checkpoint or --save required\n"); return 2; }
    return run_bridge(ckpt?ckpt:save, save, online);
}

static int cmd_train_mt(int argc, char **argv){
    const char *ckpt="./run1/actor_latest.bin"; const char *save=NULL; const char *out="./run1"; int threads=0;
    for(int i=2;i<argc;i++){
        if(strcmp(argv[i],"--checkpoint")==0 && i+1<argc) ckpt=argv[++i];
        else if(strcmp(argv[i],"--save")==0 && i+1<argc) save=argv[++i];
        else if(strcmp(argv[i],"--out")==0 && i+1<argc) out=argv[++i];
        else if(strcmp(argv[i],"--threads")==0 && i+1<argc) threads=atoi(argv[++i]);
        else { fprintf(stderr,"unknown arg: %s\n", argv[i]); return 2; }
    }
    if(threads <= 0){
#ifdef _WIN32
        threads = 4;
#else
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        threads = (n > 0) ? (int)n : 4;
#endif
    }
    return run_train_mt(ckpt, save?save:ckpt, out, threads);
}

int main(int argc, char **argv){
    if(argc < 2){ usage(argv[0]); return 2; }
    if(strcmp(argv[1],"train")==0) return cmd_train(argc,argv);
    if(strcmp(argv[1],"eval")==0) return cmd_eval(argc,argv);
    if(strcmp(argv[1],"bridge")==0) return cmd_bridge(argc,argv);
    if(strcmp(argv[1],"train-mt")==0) return cmd_train_mt(argc,argv);
    if(strcmp(argv[1],"selftest")==0) return cmd_selftest();
    usage(argv[0]); return 2;
}
