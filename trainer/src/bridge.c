#include "bridge.h"
#include "net.h"
#include "ppo.h"
#include "spec.h"
#include "util.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define BRIDGE_ROLLOUT 1024

int run_bridge(const char *checkpoint_path, const char *save_path, int do_online_train){
    Actor actor; Critic critic;
    unsigned int seed = 12345u;
    actor_init(&actor, &seed);
    critic_init(&critic, &seed);
    if(checkpoint_path && checkpoint_path[0]){
        if(actor_load(&actor, checkpoint_path)==0){
            fprintf(stderr, "[bridge] loaded actor %s\n", checkpoint_path);
        } else {
            fprintf(stderr, "[bridge] could not load actor %s, using random init\n", checkpoint_path);
        }
        /* try to load critic next to actor */
        char cpath[700]; snprintf(cpath,sizeof(cpath), "%s.critic", checkpoint_path);
        critic_load(&critic, cpath); /* ok if missing */
    }
    const char *out_path = (save_path && save_path[0]) ? save_path : checkpoint_path;

    Rollout roll; rollout_init(&roll, BRIDGE_ROLLOUT);
    PPOConfig cfg = {
        .gamma=0.99f, .lambda=0.95f, .clip_eps=0.2f,
        .lr_actor=3e-4f, .lr_critic=1e-3f, .grad_clip=0.5f,
        .epochs=4, .minibatch=64
    };
    long total_steps = 0;
    int updates = 0;

    char line[4096];
    fprintf(stdout, "READY pvprl 1\n"); fflush(stdout);
    while(fgets(line, sizeof(line), stdin)){
        /* trim newline */
        size_t ln=strlen(line); while(ln>0 && (line[ln-1]=='\n'||line[ln-1]=='\r')) line[--ln]=0;
        if(ln==0) continue;
        if(strcmp(line,"CLOSE")==0 || strcmp(line,"QUIT")==0) break;
        if(strcmp(line,"PING")==0){ fprintf(stdout,"PONG\n"); fflush(stdout); continue; }
        if(strcmp(line,"SAVE")==0){
            if(out_path && out_path[0]){
                actor_save(&actor, out_path);
                char cpath[700]; snprintf(cpath,sizeof(cpath), "%s.critic", out_path);
                critic_save(&critic, cpath);
                fprintf(stdout,"OK SAVED %s\n", out_path);
            } else {
                fprintf(stdout,"ERR no_save_path\n");
            }
            fflush(stdout); continue;
        }
        if(strncmp(line,"LOAD ",5)==0){
            const char *p=line+5;
            if(actor_load(&actor,p)==0){ char cpath[760]; snprintf(cpath,sizeof(cpath), "%.700s.critic", p); critic_load(&critic,cpath); fprintf(stdout,"OK LOADED\n"); }
            else fprintf(stdout,"ERR load_failed\n");
            fflush(stdout); continue;
        }
        if(strncmp(line,"ACT ",4)==0){
            /* ACT <18 floats> */
            float obs[OBS_DIM]; memset(obs,0,sizeof(obs));
            const char *p=line+4;
            int ok=1;
            for(int i=0;i<OBS_DIM;i++){
                char *end=NULL; obs[i]=strtof(p,&end);
                if(end==p){ ok=0; break; }
                p=end;
            }
            if(!ok){ fprintf(stdout,"ERR bad_obs\n"); fflush(stdout); continue; }
            ForwardCache cache; actor_forward(&actor, obs, &cache);
            actor_greedy(&cache); /* deterministic for play; mod can request sample separately */
            fprintf(stdout,"A %d %d %d %d %d %d\n",
                cache.action[0],cache.action[1],cache.action[2],cache.action[3],cache.action[4],cache.action[5]);
            fflush(stdout); continue;
        }
        if(strncmp(line,"ACTSAMPLE ",10)==0){
            float obs[OBS_DIM]; memset(obs,0,sizeof(obs));
            const char *p=line+10; int ok=1;
            for(int i=0;i<OBS_DIM;i++){ char *end=NULL; obs[i]=strtof(p,&end); if(end==p){ok=0;break;} p=end; }
            if(!ok){ fprintf(stdout,"ERR bad_obs\n"); fflush(stdout); continue; }
            ForwardCache cache; actor_forward(&actor, obs, &cache);
            actor_sample(&cache, &seed);
            fprintf(stdout,"A %d %d %d %d %d %d\n",
                cache.action[0],cache.action[1],cache.action[2],cache.action[3],cache.action[4],cache.action[5]);
            fflush(stdout); continue;
        }
        if(strncmp(line,"STEP ",5)==0){
            /* STEP obs(18) action(6) reward done */
            const char *p=line+5; int ok=1;
            float obs[OBS_DIM]; int action[ACT_HEADS]; float reward=0, done=0;
            for(int i=0;i<OBS_DIM;i++){ char *e=NULL; obs[i]=strtof(p,&e); if(e==p){ok=0;break;} p=e; }
            for(int i=0;i<ACT_HEADS && ok;i++){ char *e=NULL; action[i]=(int)strtol(p,&e,10); if(e==p){ok=0;break;} p=e; }
            if(ok){ char *e=NULL; reward=strtof(p,&e); if(e==p) ok=0; else p=e; }
            if(ok){ char *e=NULL; done=strtof(p,&e); if(e==p) ok=0; else p=e; }
            if(!ok){ fprintf(stdout,"ERR bad_step\n"); fflush(stdout); continue; }
            /* compute value and logp for the stored transition */
            ForwardCache cache; actor_forward(&actor, obs, &cache);
            /* fill action and logp for that action */
            const float *probs_arr[6] = {cache.prob_move,cache.prob_strafe,cache.prob_turn,cache.prob_jump,cache.prob_sprint,cache.prob_attack};
            const int ns[6] = {ACT_MOVE_N, ACT_STRAFE_N, ACT_TURN_N, ACT_JUMP_N, ACT_SPRINT_N, ACT_ATTACK_N};
            float logp=0.f; for(int i=0;i<6;i++){ int aidx=action[i]; int n=ns[i]; if(aidx<0)aidx=0; if(aidx>=n)aidx=n-1; logp+=logf(fmaxf(probs_arr[i][aidx],1e-8f)); }
            float val=0.f, h1[H1],z1[H1],h2[H2],z2[H2]; critic_forward(&critic, obs, &val, h1,z1,h2,z2);
            rollout_add(&roll, obs, action, reward, done, val, logp);
            total_steps++;
            int did_update = 0; float pl=0,vl=0,ent=0;
            if(do_online_train && roll.count >= BRIDGE_ROLLOUT){
                /* bootstrap last value as 0 if done else estimate from last obs */
                float last_v = 0.f;
                if(done < 0.5f){
                    float h1b[H1],z1b[H1],h2b[H2],z2b[H2]; critic_forward(&critic, obs, &last_v, h1b,z1b,h2b,z2b);
                }
                rollout_compute_gae(&roll, last_v, cfg.gamma, cfg.lambda);
                ppo_update(&actor, &critic, &roll, &cfg, &seed, &pl, &vl, &ent);
                rollout_clear(&roll);
                updates++;
                did_update=1;
                if(out_path && out_path[0] && (updates % 10 == 0)){
                    actor_save(&actor, out_path);
                    char cpath[700]; snprintf(cpath,sizeof(cpath), "%s.critic", out_path);
                    critic_save(&critic, cpath);
                }
            }
            if(did_update) fprintf(stdout,"OK UPDATE %d pl=%.5f vl=%.5f ent=%.3f\n", updates, pl, vl, ent);
            else fprintf(stdout,"OK %d\n", roll.count);
            fflush(stdout); continue;
        }

        fprintf(stdout,"ERR unknown_command\n"); fflush(stdout);
    }

    if(out_path && out_path[0]){
        actor_save(&actor, out_path);
        char cpath[700]; snprintf(cpath,sizeof(cpath), "%s.critic", out_path);
        critic_save(&critic, cpath);
        fprintf(stderr,"[bridge] saved to %s\n", out_path);
    }
    rollout_free(&roll);
    return 0;
}
