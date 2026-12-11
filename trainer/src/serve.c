#include "bridge.h"
#include "net.h"
#include "ppo.h"
#include "sim.h"
#include "pool.h"
#include "metrics.h"
#include "util.h"
#include "spec.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <sys/select.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/sysinfo.h>
#endif
#define _GNU_SOURCE

#define SERVE_ROLLOUT 1024
#define MAX_CLIENTS 16

typedef struct {
    Actor actor;
    Critic critic;
    SnapshotPool pool;
    Rollout roll;
    PPOConfig cfg;
    unsigned int seed;
    long long total_steps;
    long long updates;
    char out_dir[512];
    char ckpt_path[700];
    pthread_mutex_t mu;
} Shared;

static volatile sig_atomic_t g_serve_stop = 0;
static void on_sig(int sig){ (void)sig; g_serve_stop = 1; }

static void ensure_dir(const char *p){ mkdir(p,0755); }


static void handle_client(int fd, Shared *sh){
    FILE *in = fdopen(dup(fd), "r");
    if(!in){ close(fd); return; }
    dprintf(fd, "READY pvprl 1\n");
    char line[4096];
    while(!g_serve_stop && fgets(line, sizeof(line), in)){
        size_t ln=strlen(line); while(ln>0 && (line[ln-1]=='\n'||line[ln-1]=='\r')) line[--ln]=0;
        if(ln==0) continue;
        if(strcmp(line,"CLOSE")==0||strcmp(line,"QUIT")==0) break;
        if(strcmp(line,"PING")==0){ dprintf(fd,"PONG\n"); continue; }
        if(strcmp(line,"SAVE")==0){
            pthread_mutex_lock(&sh->mu);
            actor_save(&sh->actor, sh->ckpt_path);
            char cp[760]; snprintf(cp,sizeof(cp),"%s.critic",sh->ckpt_path); critic_save(&sh->critic,cp);
            pthread_mutex_unlock(&sh->mu);
            dprintf(fd,"OK SAVED %s\n", sh->ckpt_path); continue;
        }
        if(strncmp(line,"ACT ",4)==0 || strncmp(line,"ACTSAMPLE ",10)==0){
            int sample = (strncmp(line,"ACTSAMPLE ",10)==0);
            const char *p = line + (sample?10:4);
            float obs[OBS_DIM]; int ok=1; memset(obs,0,sizeof(obs));
            for(int i=0;i<OBS_DIM;i++){ char *e=NULL; obs[i]=strtof(p,&e); if(e==p){ok=0;break;} p=e; }
            if(!ok){ dprintf(fd,"ERR bad_obs\n"); continue; }
            ForwardCache cache;
            pthread_mutex_lock(&sh->mu);
            actor_forward(&sh->actor, obs, &cache);
            if(sample) actor_sample(&cache, &sh->seed); else actor_greedy(&cache);
            pthread_mutex_unlock(&sh->mu);
            dprintf(fd,"A %d %d %d %d %d %d\n", cache.action[0],cache.action[1],cache.action[2],cache.action[3],cache.action[4],cache.action[5]);
            continue;
        }
        if(strncmp(line,"STEP ",5)==0){
            const char *p=line+5; int ok=1;
            float obs[OBS_DIM]; int action[ACT_HEADS]; float reward=0, done=0;
            for(int i=0;i<OBS_DIM;i++){ char *e=NULL; obs[i]=strtof(p,&e); if(e==p){ok=0;break;} p=e; }
            for(int i=0;i<ACT_HEADS && ok;i++){ char *e=NULL; action[i]=(int)strtol(p,&e,10); if(e==p){ok=0;break;} p=e; }
            if(ok){ char *e=NULL; reward=strtof(p,&e); if(e==p) ok=0; else p=e; }
            if(ok){ char *e=NULL; done=strtof(p,&e); if(e==p) ok=0; else p=e; }
            if(!ok){ dprintf(fd,"ERR bad_step\n"); continue; }

            pthread_mutex_lock(&sh->mu);
            ForwardCache cache; actor_forward(&sh->actor, obs, &cache);
            const float *probs_arr[6] = {cache.prob_move,cache.prob_strafe,cache.prob_turn,cache.prob_jump,cache.prob_sprint,cache.prob_attack};
            const int ns[6] = {ACT_MOVE_N, ACT_STRAFE_N, ACT_TURN_N, ACT_JUMP_N, ACT_SPRINT_N, ACT_ATTACK_N};
            float logp=0.f; for(int i=0;i<6;i++){ int aidx=action[i]; int n=ns[i]; if(aidx<0)aidx=0; if(aidx>=n)aidx=n-1; logp+=logf(fmaxf(probs_arr[i][aidx],1e-8f)); }
            float val=0.f, h1[H1],z1[H1],h2[H2],z2[H2]; critic_forward(&sh->critic, obs, &val, h1,z1,h2,z2);
            rollout_add(&sh->roll, obs, action, reward, done, val, logp);
            sh->total_steps++;
            int did_update=0; float pl=0,vl=0,ent=0; long long upd=sh->updates;
            if(sh->roll.count >= SERVE_ROLLOUT){
                float last_v = 0.f;
                if(done < 0.5f){ float h1b[H1],z1b[H1],h2b[H2],z2b[H2]; critic_forward(&sh->critic, obs, &last_v, h1b,z1b,h2b,z2b); }
                rollout_compute_gae(&sh->roll, last_v, sh->cfg.gamma, sh->cfg.lambda);
                ppo_update(&sh->actor, &sh->critic, &sh->roll, &sh->cfg, &sh->seed, &pl,&vl,&ent);
                rollout_clear(&sh->roll);
                sh->updates++; upd=sh->updates; did_update=1;
                if(sh->updates % 10 == 0){
                    actor_save(&sh->actor, sh->ckpt_path);
                    char cp[760]; snprintf(cp,sizeof(cp),"%s.critic",sh->ckpt_path); critic_save(&sh->critic,cp);
                    pool_add(&sh->pool, &sh->actor, sh->total_steps);
                }
            }
            pthread_mutex_unlock(&sh->mu);
            if(did_update) dprintf(fd,"OK UPDATE %lld pl=%.5f vl=%.5f ent=%.3f\n", upd, pl, vl, ent);
            else dprintf(fd,"OK %d\n", (int)sh->total_steps);
            continue;
        }
        dprintf(fd,"ERR unknown_command\n");
    }
    fclose(in);
    close(fd);
}

typedef struct { int fd; Shared *sh; } ClientArg;
static void* client_thread(void *p){
    ClientArg *a = (ClientArg*)p;
    handle_client(a->fd, a->sh);
    free(a);
    return NULL;
}

typedef struct { Shared *sh; int worker_id; } WorkerArg;

/* Self-play training worker: collects rollouts using a local copy of actor/critic,
 * then applies PPO update under lock. Multiple workers = multithreaded training. */
static void* selfplay_worker(void *arg){
    WorkerArg *wa = (WorkerArg*)arg;
    Shared *sh = wa->sh;
    unsigned int seed = (unsigned int)time(NULL) ^ (unsigned int)(wa->worker_id*2654435761u);
    free(wa);

    while(!g_serve_stop){
        /* snapshot current policy */
        pthread_mutex_lock(&sh->mu);
        Actor actor = sh->actor;
        Critic critic = sh->critic;
        /* pick opponents from pool */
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
        while(steps_collected < 2048 && !g_serve_stop){
            int scripted = use_scripted || (randf01(&seed) < 0.10f);
            Sim sim; sim_reset(&sim, &seed, aim_scale);
            float dmg_d=0,dmg_t=0;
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
            }
            int win = (sim.winner==1)?1:((sim.winner==2)?-1:0);
            metrics_add(&tm, win, sim.tick, dmg_d, dmg_t);
        }
        rollout_compute_gae(&local, 0.f, sh->cfg.gamma, sh->cfg.lambda);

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
            fprintf(stderr, "[serve] selfplay steps=%lld updates=%lld pl=%.4f vl=%.4f ent=%.3f\n", steps, upd, pl, vl, ent);
            metrics_print(&tm, "selfplay", stderr);
        }
        pthread_mutex_unlock(&sh->mu);
        rollout_free(&local);
    }
    return NULL;
}

int run_serve(const char *checkpoint_path, const char *save_path, int port, int threads){
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    if(threads < 1) threads = 1;
    if(threads > 64) threads = 64;

    Shared sh; memset(&sh,0,sizeof(sh));
    pthread_mutex_init(&sh.mu, NULL);
    sh.cfg = (PPOConfig){.gamma=0.99f,.lambda=0.95f,.clip_eps=0.2f,.lr_actor=2e-4f,.lr_critic=7e-4f,.grad_clip=0.5f,.epochs=4,.minibatch=64};
    sh.seed = (unsigned int)time(NULL);
    actor_init(&sh.actor, &sh.seed);
    critic_init(&sh.critic, &sh.seed);

    snprintf(sh.out_dir,sizeof(sh.out_dir),"./run1");
    const char *out = checkpoint_path ? checkpoint_path : "./run1/actor_latest.bin";
    snprintf(sh.ckpt_path,sizeof(sh.ckpt_path),"%s", save_path ? save_path : out);
    ensure_dir("./run1");
    char pool_dir[700]; snprintf(pool_dir,sizeof(pool_dir),"./run1/pool"); ensure_dir(pool_dir);
    pool_init(&sh.pool, pool_dir);

    if(checkpoint_path && checkpoint_path[0]){
        if(actor_load(&sh.actor, checkpoint_path)==0) fprintf(stderr,"[serve] loaded actor %s\n", checkpoint_path);
        else fprintf(stderr,"[serve] starting fresh (no %s)\n", checkpoint_path);
        char cp[760]; snprintf(cp,sizeof(cp),"%s.critic", checkpoint_path); critic_load(&sh.critic, cp);
    }
    if(sh.pool.count==0) pool_add(&sh.pool, &sh.actor, 0);
    rollout_init(&sh.roll, SERVE_ROLLOUT);

    /* self-play training workers (multithreaded) */
    pthread_t *workers = (pthread_t*)calloc((size_t)threads, sizeof(pthread_t));
    for(int i=0;i<threads;i++){
        WorkerArg *wa = (WorkerArg*)malloc(sizeof(WorkerArg));
        wa->sh = &sh; wa->worker_id = i;
        pthread_create(&workers[i], NULL, selfplay_worker, wa);
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if(sfd < 0){ perror("socket"); return 1; }
    int one=1; setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr; memset(&addr,0,sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)port);
    if(bind(sfd, (struct sockaddr*)&addr, sizeof(addr)) < 0){ perror("bind"); close(sfd); return 1; }
    if(listen(sfd, 16) < 0){ perror("listen"); close(sfd); return 1; }
    fprintf(stderr, "[serve] listening on 0.0.0.0:%d (checkpoint=%s) threads=%d\n", port, sh.ckpt_path, threads);
    fprintf(stderr, "[serve] self-play training is running. Connect a client to play/train against the model.\n");
    fprintf(stderr, "[serve] Minecraft mod: /pvprl start player  then /pvprl connect 127.0.0.1 %d\n", port);

    while(!g_serve_stop){
        struct sockaddr_in caddr; socklen_t clen=sizeof(caddr);
        int cfd = accept(sfd, (struct sockaddr*)&caddr, &clen);
        if(cfd < 0){ if(errno==EINTR) break; perror("accept"); continue; }
        char ip[64]; inet_ntop(AF_INET, &caddr.sin_addr, ip, sizeof(ip));
        fprintf(stderr, "[serve] client connected %s:%d\n", ip, ntohs(caddr.sin_port));
        ClientArg *ca = (ClientArg*)malloc(sizeof(ClientArg)); ca->fd=cfd; ca->sh=&sh;
        pthread_t th; pthread_create(&th, NULL, client_thread, ca); pthread_detach(th);
    }

    close(sfd);
    g_serve_stop = 1;
    for(int i=0;i<threads;i++) pthread_join(workers[i], NULL);
    free(workers);
    pthread_mutex_lock(&sh.mu);
    actor_save(&sh.actor, sh.ckpt_path);
    char cp[760]; snprintf(cp,sizeof(cp),"%s.critic",sh.ckpt_path); critic_save(&sh.critic,cp);
    pthread_mutex_unlock(&sh.mu);
    rollout_free(&sh.roll);
    fprintf(stderr, "[serve] saved and exiting\n");
    return 0;
}
