#ifndef PVPRL_SIM_H
#define PVPRL_SIM_H
#include "spec.h"
#include <stdint.h>

typedef struct {
    float x, z;
    float vx, vz;
    float yaw_deg; /* 0 faces +Z, 90 faces +X */
    float y;
    float vy;
    float health;
    int attack_cd;  /* ticks until can attack */
    int hurt_time;  /* invuln ticks */
    int on_ground;
    int post_hit_ticks;    /* >0: ticks left to exit opponent range untouched after a landed hit (disengage bonus) */
    float dmg_taken_total; /* cumulative damage taken this episode (flawless-win check) */
    int sprint_active;     /* effectively sprinting this tick (sprint input + forward move); blocks crits like vanilla */
    int combo;             /* current untouched hit-chain length */
    int combo_timer;       /* ticks left to continue the combo */
    int pressed_early;     /* pressed attack during cooldown since last swing */
    int has_swung;         /* has swung at least once this episode */
    int jump_setup_timer;  /* ticks left for a post-takeoff hit to pay the jump-setup bonus */
    int strafe_dir;        /* current held strafe direction (-1/0/+1) */
    int strafe_dir_ticks;  /* consecutive ticks holding that strafe direction (stuck penalty) */
    float last_yaw_step;   /* yaw step applied last tick, deg (aim-jitter penalty) */
    float prev_yaw_step;   /* yaw step applied the tick before last, deg */
} Fighter;

typedef struct {
    Fighter a;
    Fighter b;
    int tick;
    int done;
    int winner; /* 0=none/draw, 1=a, 2=b */
    unsigned int seed;
    unsigned int obs_seed; /* observation-noise rng (seeded deterministically in sim_reset) */
    float aim_dist_scale; /* faded over training */
} Sim;

void sim_reset(Sim *s, unsigned int *seed, float aim_dist_scale);
void sim_obs(const Sim *s, int who /*1=a,2=b*/, float out[OBS_DIM]);
/* Apply one tick. actions are int[6] per agent. Returns rewards for a and b. */
void sim_step(Sim *s, const int act_a[ACT_HEADS], const int act_b[ACT_HEADS], float *rew_a, float *rew_b);
/* Scripted baseline: simple chase/strafe/attack. */
void scripted_action(const Sim *s, int who, int out[ACT_HEADS]);
const char* action_name_move(int v);
#endif
