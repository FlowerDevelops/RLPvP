#ifndef PVPRL_SPEC_H
#define PVPRL_SPEC_H

/* Canonical spec shared by trainer and documented for the mod. */
#define OBS_DIM 18

#define ACT_MOVE   0  /* 0=back 1=none 2=forward */
#define ACT_STRAFE 1  /* 0=left 1=none 2=right */
#define ACT_TURN   2  /* 0=hard_left(-18) 1=left(-6) 2=none(0) 3=right(+6) 4=hard_right(+18) */
#define ACT_JUMP   3  /* 0=no 1=yes */
#define ACT_SPRINT 4  /* 0=no 1=yes */
#define ACT_ATTACK 5  /* 0=no 1=yes */
#define ACT_HEADS  6

#define ACT_MOVE_N   3
#define ACT_STRAFE_N 3
#define ACT_TURN_N   5  /* quantized mouse/aim yaw deltas per tick */
#define ACT_JUMP_N   2
#define ACT_SPRINT_N 2
#define ACT_ATTACK_N 2

/* Observation indices */
#define O_REL_FWD      0
#define O_REL_RIGHT    1
#define O_REL_VEL_FWD  2
#define O_REL_VEL_RIGHT 3
#define O_DISTANCE     4
#define O_SELF_HP      5
#define O_OPP_HP       6
#define O_SELF_CD      7
#define O_OPP_CD       8
#define O_SELF_HURT    9
#define O_OPP_HURT    10
#define O_SELF_GROUND 11
#define O_OPP_GROUND  12
#define O_WALL_FWD    13
#define O_WALL_BACK   14
#define O_WALL_LEFT   15
#define O_WALL_RIGHT  16
#define O_FACING_DOT  17

/* Simulator/game constants (must match mod) */
#define SIM_DT 0.05f
#define MAX_TICKS 600
#define ARENA_HALF_SIZE 7.0f
#define MAX_SPEED 4.3f
#define SPRINT_MULT 1.3f
#define ACCEL 40.0f
#define FRICTION_GROUND 0.8f
#define GRAVITY (-20.0f)
#define JUMP_VEL 7.0f
/* Turn action is quantized (see ACT_TURN_N). TURN_DEG_PER_TICK is the legacy
 * max-step name kept for compatibility; bins map to -18,-6,0,+6,+18 deg/tick. */
#define TURN_DEG_PER_TICK 18.0f
#define ATTACK_RANGE 3.0f
#define ATTACK_COOLDOWN_TICKS 10
#define ATTACK_DAMAGE 6.0f
#define MAX_HEALTH 20.0f
#define KNOCKBACK 0.4f
#define HURT_TICKS 10

/* Rewards */
#define REW_DAMAGE_DEALT 1.0f
#define REW_DAMAGE_TAKEN (-1.0f)
#define REW_WIN 5.0f
#define REW_LOSE (-5.0f)
#define REW_TIME_PENALTY (-0.001f)
#define REW_AIM_DIST_SCALE_INITIAL 0.01f
#define REW_AIM_DIST_FADE_STEPS 2000000
/* Shaping (small, to reduce spinning / encourage engagement) */
#define REW_FACING_SCALE 0.01f
#define REW_APPROACH_SCALE 0.02f

#endif
