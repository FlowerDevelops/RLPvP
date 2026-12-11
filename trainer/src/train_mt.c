#include "bridge.h"
#include "net.h"
#include "ppo.h"
#include "sim.h"
#include "pool.h"
#include "metrics.h"
#include "util.h"
#include "spec.h"

#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    Actor actor;
    Critic critic;
    SnapshotPool pool;
    PPOConfig cfg;
    unsigned int seed;
    long long total_steps;
    long long updates;
    char out_dir[512];
    char pool_dir[700];
    char ckpt_path[700];
    pthread_mutex_t mu;
} Shared;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int sig){ (void)sig; g_stop = 1; }

static void ensure_dir(const char *p){ mkdir(p, 0755); }

typedef struct { Shared *sh; int worker_id; } WorkerArg;

/* Self-play training worker: collects rollouts using a local copy of actor/critic,
 * then applies the PPO update under lock. Multiple workers = multithreaded training. */
static void* selfplay_worker(void *arg){
    WorkerArg *wa = (WorkerArg*)arg;
    Shared *sh = wa->sh;
    unsigned int seed = (unsigned int)time(NULL) ^ (unsigned int)(wa->worker_id*2654435761u);
    free(wa);

    while(!g_stop){
        /* snapshot current policy */
        pthread_mutex_lock(&sh->mu);
        Actor actor = sh->actor;
        Critic critic = sh->critic;
        const Actor *opp_latest = NULL;
        Actor opp_snap;
        int use_scripted = (randf01(&seed) < 0.25f);
        if(!use_scripted){
            const Actor *p = pool_pick(&sh->pool, &seed, 0.8f);
            if(p){ opp_snap = *p; opp_latest = &opp_snap; }
            else use_scripted = 1;
        }
        pthread_mutex_unlock(&sh->mu);

        Rollout local; rollout_init(&local, 2048);
        Metrics tm; metrics_reset(&tm);
        float aim_scale = 0.002f;
        int steps_collected = 0;
        float last_v = 0.f;
        while(steps_collected < 2048 && !g_stop){
            int scripted = use_scripted || (randf01(&seed) < 0.10f);
            Sim sim; sim_reset(&sim, &seed, aim_scale);
            float dmg_d=0, dmg_t=0;
            while(!sim.done && steps_collected < 2048){
                float oa[OBS_DIM], ob[OBS_DIM]; sim_obs(&sim,1,oa); sim_obs(&sim,2,ob);
                ForwardCache ca; actor_forward(&actor, oa, &ca); actor_sample(&ca, &seed);
                float val=0,h1[H1],z1[H1],h2[H2],z2[H2]; critic_forward(&critic, oa, &val, h1,z1,h2,z2);
                int ab[ACT_HEADS];
                if(scripted || !opp_latest) scripted_action(&sim,2,ab);
                else { ForwardCache cb; actor_forward(opp_latest, ob, &cb); actor_greedy(&cb); memcpy(ab,cb.action,sizeof(ab)); }
                float ha=sim.a.health,hb=sim.b.health; float ra,rb; sim_step(&sim,ca.action,ab,&ra,&rb);
                dmg_d += fmaxf(0.f, hb-sim.b.health); dmg_t += fmaxf(0.f, ha-sim.a.health);
                rollout_add(&local, oa, ca.action, ra, sim.done?1.f:0.f, val, ca.logp_total);
                steps_collected++;
                last_v = 0.f;
            }
            if(!sim.done){
                float oa[OBS_DIM]; sim_obs(&sim,1,oa);
                float h1[H1],z1[H1],h2[H2],z2[H2];
                critic_forward(&critic, oa, &last_v, h1,z1,h2,z2);
            } else {
                last_v = 0.f;
            }
            int win = (sim.winner==1)?1:((sim.winner==2)?-1:0);
            metrics_add(&tm, win, sim.tick, dmg_d, dmg_t);
        }
        rollout_compute_gae(&local, last_v, sh->cfg.gamma, sh->cfg.lambda);

        /* apply update to shared model */
        pthread_mutex_lock(&sh->mu);
        float pl=0,vl=0,ent=0;
        ppo_update(&sh->actor, &sh->critic, &local, &sh->cfg, &sh->seed, &pl,&vl,&ent);
        sh->total_steps += local.count;
        sh->updates++;
        long long upd = sh->updates;
        long long steps = sh->total_steps;
        if(sh->updates % 25 == 0){
            actor_save(&sh->actor, sh->ckpt_path);
            char cp[760]; snprintf(cp,sizeof(cp),"%s.critic",sh->ckpt_path); critic_save(&sh->critic,cp);
            pool_add(&sh->pool, &sh->actor, sh->total_steps);
            fprintf(stderr, "[train-mt] selfplay steps=%lld updates=%lld pl=%.4f vl=%.4f ent=%.3f\n", steps, upd, pl, vl, ent);
            metrics_print(&tm, "selfplay", stderr);
        }
        pthread_mutex_unlock(&sh->mu);
        rollout_free(&local);
    }
    return NULL;
}

int run_train_mt(const char *checkpoint_path, const char *save_path, const char *out_dir, int threads){
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    if(threads < 1) threads = 1;
    if(threads > 64) threads = 64;
    const char *out = (out_dir && out_dir[0]) ? out_dir : "./run1";

    Shared sh; memset(&sh,0,sizeof(sh));
    pthread_mutex_init(&sh.mu, NULL);
    sh.cfg = (PPOConfig){.gamma=0.99f,.lambda=0.95f,.clip_eps=0.2f,.lr_actor=2e-4f,.lr_critic=7e-4f,.grad_clip=0.5f,.epochs=4,.minibatch=64};
    sh.seed = (unsigned int)time(NULL);
    actor_init(&sh.actor, &sh.seed);
    critic_init(&sh.critic, &sh.seed);

    snprintf(sh.out_dir,sizeof(sh.out_dir),"%s", out);
    snprintf(sh.pool_dir,sizeof(sh.pool_dir),"%s/pool", out);
    if(save_path && save_path[0]) snprintf(sh.ckpt_path,sizeof(sh.ckpt_path),"%s", save_path);
    else if(checkpoint_path && checkpoint_path[0]) snprintf(sh.ckpt_path,sizeof(sh.ckpt_path),"%s", checkpoint_path);
    else snprintf(sh.ckpt_path,sizeof(sh.ckpt_path),"%s/actor_latest.bin", out);

    ensure_dir(out);
    ensure_dir(sh.pool_dir);
    pool_init(&sh.pool, sh.pool_dir);

    if(checkpoint_path && checkpoint_path[0]){
        if(actor_load(&sh.actor, checkpoint_path)==0) fprintf(stderr,"[train-mt] loaded actor %s\n", checkpoint_path);
        else fprintf(stderr,"[train-mt] starting fresh (no %s)\n", checkpoint_path);
        char cp[760]; snprintf(cp,sizeof(cp),"%s.critic", checkpoint_path); critic_load(&sh.critic, cp);
    }
    if(sh.pool.count==0) pool_add(&sh.pool, &sh.actor, 0);

    /* self-play training workers (multithreaded, no networking) */
    pthread_t *workers = (pthread_t*)calloc((size_t)threads, sizeof(pthread_t));
    for(int i=0;i<threads;i++){
        WorkerArg *wa = (WorkerArg*)malloc(sizeof(WorkerArg));
        wa->sh = &sh; wa->worker_id = i;
        pthread_create(&workers[i], NULL, selfplay_worker, wa);
    }

    fprintf(stderr, "[train-mt] multithreaded self-play training (checkpoint=%s out=%s threads=%d)\n", sh.ckpt_path, out, threads);
    fprintf(stderr, "[train-mt] press Ctrl+C to stop (saves on exit)\n");

    while(!g_stop){
        struct timespec ts = {0, 200*1000*1000};
        nanosleep(&ts, NULL);
    }

    for(int i=0;i<threads;i++) pthread_join(workers[i], NULL);
    free(workers);
    pthread_mutex_lock(&sh.mu);
    actor_save(&sh.actor, sh.ckpt_path);
    char cp[760]; snprintf(cp,sizeof(cp),"%s.critic",sh.ckpt_path); critic_save(&sh.critic,cp);
    pthread_mutex_unlock(&sh.mu);
    fprintf(stderr, "[train-mt] saved and exiting\n");
    return 0;
}
