#ifndef PVPRL_METRICS_H
#define PVPRL_METRICS_H
#include <stdio.h>
typedef struct {
    int episodes;
    int wins;
    int losses;
    int draws;
    long total_ticks;
    double total_damage_dealt;
    double total_damage_taken;
} Metrics;
void metrics_reset(Metrics *m);
void metrics_add(Metrics *m, int win /*1 win, -1 loss, 0 draw*/, int ticks, float damage_dealt, float damage_taken);
void metrics_print(const Metrics *m, const char *label, FILE *out);
int metrics_save_csv(const char *path, int step, const char *label, const Metrics *m);
#endif
