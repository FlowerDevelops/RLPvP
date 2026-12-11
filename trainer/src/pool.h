#ifndef PVPRL_POOL_H
#define PVPRL_POOL_H
#include "net.h"

#define POOL_MAX 32

typedef struct {
    Actor snapshots[POOL_MAX];
    int count;
    int next_slot; /* ring */
    char dir[512];
} SnapshotPool;

void pool_init(SnapshotPool *p, const char *dir);
int pool_add(SnapshotPool *p, const Actor *a, long long step);
const Actor* pool_pick(const SnapshotPool *p, unsigned int *seed, float latest_prob);
int pool_load_latest(SnapshotPool *p, Actor *out); /* returns 0 if loaded */
#endif
