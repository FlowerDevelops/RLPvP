#ifndef PVPRL_SPEC_H
#define PVPRL_SPEC_H

/* Canonical spec shared by trainer and documented for the mod. */
#define OBS_DIM 21

#define ACT_MOVE   0  /* 0=back 1=none 2=forward */
#define ACT_STRAFE 1  /* 0=left 1=none 2=right */
#define ACT_TURN   2  /* 9 bins: 0=-36 1=-18 2=-9 3=-3 4=none(0) 5=+3 6=+9 7=+18 8=+36 deg/tick */
#define ACT_JUMP   3  /* 0=no 1=yes */
#define ACT_SPRINT 4  /* 0=no 1=yes */
#define ACT_ATTACK 5  /* 0=no 1=yes */
#define ACT_HEADS  6

#define ACT_MOVE_N   3
#define ACT_STRAFE_N 3
#define ACT_TURN_N   9  /* quantized mouse/aim yaw deltas per tick (center index ACT_TURN_N/2 = 4) */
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
#define O_SELF_VEL_Y  18
#define O_OPP_VEL_Y   19
#define O_SELF_SPRINT 20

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
 * max-step name kept for compatibility; bins map to
 * -36,-18,-9,-3,0,+3,+9,+18,+36 deg/tick (fine track through snap flick). */
#define TURN_DEG_PER_TICK 36.0f
#define ATTACK_RANGE 3.0f
#define ATTACK_COOLDOWN_TICKS 10
#define ATTACK_DAMAGE 6.0f
#define ATTACK_MIN_FACING_DOT 0.90f /* attacker must face defender at least this much to hit (~26 deg cone, closer to crosshair-on-hitbox) */
#define PRECISE_HIT_DOT 0.94f /* facing dot at/above which a landed hit counts as precise */
#define ATTACK_CRIT_MULT 1.5f /* damage multiplier for a falling (crit) hit, mirrors vanilla crits */
#define MAX_HEALTH 20.0f
#define KNOCKBACK 0.4f
#define HURT_TICKS 10

/* Rewards */
#define REW_DAMAGE_DEALT 1.0f
#define REW_DAMAGE_TAKEN (-1.0f)
#define REW_WIN 5.0f
#define REW_LOSE (-5.0f)
#define REW_TIME_PENALTY (-0.001f)
/* Landing a hit (per landed hit, on top of REW_DAMAGE_DEALT * damage). */
#define REW_HIT_BONUS 1.0f
/* Precise hit: landed with facing dot >= PRECISE_HIT_DOT (crosshair-grade aim). */
#define REW_PRECISE_HIT_BONUS 0.5f
/* Landing a crit: a hit while falling (airborne, vy < 0) and not sprinting,
 * like vanilla crits (sprinting blocks crits). On top of the multiplied
 * damage reward, so jump-attacks pay to time. */
#define REW_CRIT_BONUS 0.0f /* no flat bonus: the crit payoff is the multiplied damage itself */
/* Jumping off while in striking range facing the opponent: crit setup. The
 * takeoff arms a short window -- but the bonus is only PAID if a CRIT lands
 * within the window (a non-crit or expired window is penalized). This makes
 * blind jump-spam unprofitable while still allowing a deliberate timed crit. */
#define REW_JUMP_ATTACK_BONUS 0.5f
#define REW_JUMP_SETUP_WINDOW_TICKS 15
#define REW_JUMP_RANGE_MARGIN 1.0f
/* Jumping without the setup conditions (out of range / not facing / sprinting) */
#define REW_JUMP_WASTE_PENALTY 0.4f
/* Every takeoff is charged: jumping must earn its keep. Grounded combos are
 * the default payoff path; a crit's +3 damage must outweigh this cost. */
#define REW_TAKEOFF_COST 1.0f
/* A setup that connects non-crit, or expires without connecting, is charged. */
#define REW_JUMP_FAIL_PENALTY 0.75f
/* Per-tick penalty while the opponent is out of striking range: closing
 * distance is always worth something (never fades), so a passive policy
 * cannot idle at range for free. */
#define REW_RANGE_PENALTY 0.01f
/* Sprint-closing: per tick spent sprinting toward the opponent while out of
 * striking range and actually closing -- sprinting to engage must pay, or
 * the greedy policy never sprints (its only effects in combat states are
 * blocking crits and rushing into damage). */
#define REW_SPRINT_CLOSE_BONUS 0.03f
/* Stuck strafing: holding one strafe direction while engaged is timed and
 * exploitable -- penalized per tick beyond a grace streak. */
#define REW_STRAFE_STUCK_PENALTY 0.02f
#define REW_STRAFE_STUCK_TICKS 30
/* Whiffed swing (cooldown consumed, no damage): aim/spacing discipline. */
#define REW_WHiff_PENALTY 0.5f
/* Attack pressed while still on cooldown (wasted press): learn to strike
 * only when ready instead of spamming attacks. */
#define REW_EARLY_PRESS_PENALTY 0.05f
/* Patient strike: landed a hit without pressing attack at any point during
 * the preceding cooldown (spacing discipline; first swing excluded). */
#define REW_PATIENT_HIT_BONUS 1.0f
/* Waiting ready: per tick spent on cooldown in striking range facing the
 * opponent without pressing attack (hold spacing until the hit is due). */
#define REW_WAIT_READY_BONUS 0.02f
/* Combo: consecutive grounded (non-crit) landed hits within
 * REW_COMBO_WINDOW_TICKS without taking damage; each level beyond the first
 * pays per-level (capped). Crits break the combo -- sustained grounded
 * pressure is its own payoff path, and it pays more than blind crit spam. */
#define REW_COMBO_BONUS_PER_LEVEL 3.0f
#define REW_COMBO_WINDOW_TICKS 60
#define REW_COMBO_MAX_LEVEL 6
/* Aim jitter: penalize yaw-step changes scaled by REW_TURN_JITTER_SCALE
 * (step change / max bin, clamped 0..1). Steady tracking costs ~0; rapid
 * direction flips (the jittery aim) cost per flip. */
#define REW_TURN_JITTER_SCALE 0.06f
/* Hitting while out of the opponent's reach: bonus when a landed hit cannot
 * be returned that same tick (opponent attack on cooldown, opponent facing
 * away outside the attack cone, or attacker in hurt i-frames). */
#define REW_SAFE_HIT_BONUS 3.5f
/* Hit-and-disengage: landed a hit, then moved out of opponent attack range
 * without taking damage within REW_DISENGAGE_WINDOW_TICKS ticks. */
#define REW_DISENGAGE_BONUS 3.0f
#define REW_DISENGAGE_WINDOW_TICKS 15
/* Not getting hit: opponent swung and missed while at near-striking range
 * (<= ATTACK_RANGE + REW_DODGE_RANGE_MARGIN), the defender was not in hurt
 * i-frames, and the defender had landed a hit recently (post-hit window).
 * The range + recent-hit gates stop pacifist farming it without fighting. */
#define REW_DODGE_BONUS 2.5f
#define REW_DODGE_RANGE_MARGIN 1.0f
/* Winning: on a kill win, up to this much extra scaled by the winner's
 * remaining health fraction, plus a flat bonus for a flawless win (no damage
 * taken at all during the episode). Timeout decisions get neither. */
#define REW_WIN_HEALTH_BONUS_MAX 2.0f
#define REW_FLAWLESS_WIN_BONUS 3.0f
#define REW_AIM_DIST_SCALE_INITIAL 0.01f
#define REW_AIM_DIST_FADE_STEPS 2000000
/* Shaping (small, to reduce spinning / encourage engagement). Facing shaping
 * is cubic in the facing dot (precise steady aim pays much more than swinging
 * through alignment) and only paid in striking range. */
#define REW_FACING_SCALE 0.02f
#define REW_APPROACH_SCALE 0.02f

#endif
