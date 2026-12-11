#include "pool.h"
#include "util.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <dirent.h>

void pool_init(SnapshotPool *p, const char *dir){
    memset(p,0,sizeof(*p));
    strncpy(p->dir, dir, sizeof(p->dir)-1);
    mkdir(dir, 0755);
    /* try to load existing snapshots */
    DIR *d = opendir(dir);
    if(!d) return;
    struct dirent *e;
    char paths[POOL_MAX][600];
    int n=0;
    while((e=readdir(d))!=NULL && n<POOL_MAX){
        if(strstr(e->d_name, "actor_") && strstr(e->d_name, ".bin")){
            snprintf(paths[n], sizeof(paths[n]), "%s/%s", dir, e->d_name);
            n++;
        }
    }
    closedir(d);
    /* simple sort by name (names include step) */
    for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(strcmp(paths[i],paths[j])>0){ char tmp[600]; strcpy(tmp,paths[i]); strcpy(paths[i],paths[j]); strcpy(paths[j],tmp); }
    /* load last POOL_MAX */
    int start = n > POOL_MAX ? n-POOL_MAX : 0;
    for(int i=start;i<n;i++){
        Actor a;
        if(actor_load(&a, paths[i])==0){
            p->snapshots[p->count % POOL_MAX] = a;
            p->count++;
        }
    }
    if(p->count > POOL_MAX) { /* keep last POOL_MAX in order */
        /* rebuild: simple approach - shift */
        int keep = POOL_MAX;
        Actor tmp[POOL_MAX];
        int base = p->count - keep;
        for(int i=0;i<keep;i++) tmp[i]=p->snapshots[(base+i)%POOL_MAX];
        memcpy(p->snapshots,tmp,sizeof(tmp));
        p->next_slot = 0;
        p->count = keep;
    } else {
        p->next_slot = p->count % POOL_MAX;
    }
}

int pool_add(SnapshotPool *p, const Actor *a, long long step){
    char path[700];
    snprintf(path,sizeof(path), "%s/actor_%013lld.bin", p->dir, step);
    if(actor_save(a, path)!=0) return -1;
    p->snapshots[p->next_slot] = *a;
    p->next_slot = (p->next_slot + 1) % POOL_MAX;
    if(p->count < POOL_MAX) p->count++;
    return 0;
}

const Actor* pool_pick(const SnapshotPool *p, unsigned int *seed, float latest_prob){
    if(p->count <= 0) return NULL;
    int latest_idx = (p->next_slot - 1 + POOL_MAX) % POOL_MAX;
    if(p->count == 1) return &p->snapshots[latest_idx];
    float r = randf01(seed);
    if(r < latest_prob) return &p->snapshots[latest_idx];
    /* pick uniformly among older ones */
    int nolder = p->count - 1;
    int pick = (int)(rand_r(seed) % (unsigned int)nolder);
    /* map pick to slot excluding latest_idx */
    /* slots in order oldest..latest: */
    int oldest = (p->count < POOL_MAX) ? 0 : p->next_slot;
    /* build index of older */
    int idx = (oldest + pick) % POOL_MAX;
    if(idx == latest_idx) idx = (idx + 1) % POOL_MAX;
    return &p->snapshots[idx];
}

int pool_load_latest(SnapshotPool *p, Actor *out){
    if(p->count <= 0) return -1;
    int latest_idx = (p->next_slot - 1 + POOL_MAX) % POOL_MAX;
    *out = p->snapshots[latest_idx];
    return 0;
}
