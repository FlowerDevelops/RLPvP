#include "metrics.h"
#include <string.h>
void metrics_reset(Metrics *m){ memset(m,0,sizeof(*m)); }
void metrics_add(Metrics *m, int win, int ticks, float damage_dealt, float damage_taken){
    m->episodes++;
    if(win>0) m->wins++; else if(win<0) m->losses++; else m->draws++;
    m->total_ticks += ticks;
    m->total_damage_dealt += damage_dealt;
    m->total_damage_taken += damage_taken;
}
void metrics_print(const Metrics *m, const char *label, FILE *out){
    double n = m->episodes>0?m->episodes:1;
    fprintf(out, "[%s] episodes=%d win_rate=%.3f (W%d/L%d/D%d) avg_len=%.1f avg_dmg=%.2f avg_taken=%.2f\n",
        label, m->episodes, (double)m->wins/n, m->wins, m->losses, m->draws,
        (double)m->total_ticks/n, m->total_damage_dealt/n, m->total_damage_taken/n);
}
int metrics_save_csv(const char *path, int step, const char *label, const Metrics *m){
    FILE *f = fopen(path, "a");
    if(!f) return -1;
    /* if empty write header */
    fseek(f,0,SEEK_END);
    long sz = ftell(f);
    if(sz == 0) fprintf(f, "step,label,episodes,wins,losses,draws,win_rate,avg_len,avg_dmg,avg_taken\n");
    double n = m->episodes>0?m->episodes:1;
    fprintf(f, "%d,%s,%d,%d,%d,%d,%.4f,%.2f,%.3f,%.3f\n",
        step,label,m->episodes,m->wins,m->losses,m->draws,(double)m->wins/n,(double)m->total_ticks/n,
        m->total_damage_dealt/n, m->total_damage_taken/n);
    fclose(f); return 0;
}
