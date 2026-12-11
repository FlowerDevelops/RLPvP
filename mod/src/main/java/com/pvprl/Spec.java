package com.pvprl;

/**
 * Canonical observation/action/reward spec.
 * MUST match shared/spec.h and shared/spec.json (and the C trainer).
 */
public final class Spec {
    private Spec() {}

    public static final int OBS_DIM = 21;

    // Action heads: [move, strafe, turn, jump, sprint, attack]
    public static final int ACT_MOVE = 0;   // 0=back 1=none 2=forward
    public static final int ACT_STRAFE = 1; // 0=left 1=none 2=right
    public static final int ACT_TURN = 2;   // 9 bins: 0=-36 1=-18 2=-9 3=-3 4=none(0) 5=+3 6=+9 7=+18 8=+36 deg/tick
    public static final int ACT_JUMP = 3;   // 0=no 1=yes
    public static final int ACT_SPRINT = 4; // 0=no 1=yes
    public static final int ACT_ATTACK = 5; // 0=no 1=yes
    public static final int ACT_HEADS = 6;

    // Head sizes: move, strafe, turn, jump, sprint, attack
    public static final int[] HEAD_SIZES = {3, 3, 9, 2, 2, 2};
    public static final int ACT_TURN_CENTER = HEAD_SIZES[ACT_TURN] / 2; // "none" bin index (4)

    // Observation indices
    public static final int O_REL_FWD = 0;
    public static final int O_REL_RIGHT = 1;
    public static final int O_REL_VEL_FWD = 2;
    public static final int O_REL_VEL_RIGHT = 3;
    public static final int O_DISTANCE = 4;
    public static final int O_SELF_HP = 5;
    public static final int O_OPP_HP = 6;
    public static final int O_SELF_CD = 7;
    public static final int O_OPP_CD = 8;
    public static final int O_SELF_HURT = 9;
    public static final int O_OPP_HURT = 10;
    public static final int O_SELF_GROUND = 11;
    public static final int O_OPP_GROUND = 12;
    public static final int O_WALL_FWD = 13;
    public static final int O_WALL_BACK = 14;
    public static final int O_WALL_LEFT = 15;
    public static final int O_WALL_RIGHT = 16;
    public static final int O_FACING_DOT = 17;
    public static final int O_SELF_VEL_Y = 18;
    public static final int O_OPP_VEL_Y = 19;
    public static final int O_SELF_SPRINT = 20;

    // Sim/game constants (must match trainer)
    public static final float MAX_TICKS = 600f;
    public static final float ARENA_HALF_SIZE = 7.0f;
    // Quantized mouse/aim turn bins (deg/tick) for ACT_TURN: fine track
    // through snap flick, center index ACT_TURN_CENTER is 0.
    public static final float[] TURN_BINS_DEG = {-36.0f, -18.0f, -9.0f, -3.0f, 0.0f, 3.0f, 9.0f, 18.0f, 36.0f};
    public static final float TURN_DEG_PER_TICK = 36.0f; // legacy max magnitude
    public static final float ATTACK_RANGE = 3.0f;
    public static final int ATTACK_COOLDOWN_TICKS = 10;
    public static final float ATTACK_DAMAGE = 6.0f;
    public static final float MAX_HEALTH = 20.0f;
    // Movement (must match trainer sim: velocity in blocks/sec, DT=1/20)
    public static final float SIM_DT = 0.05f;
    public static final float MAX_SPEED = 4.3f;
    public static final float SPRINT_MULT = 1.3f;
    public static final float ACCEL = 40.0f;
    public static final float FRICTION_GROUND = 0.8f;
    public static final float KNOCKBACK_BPS = 4.0f; // sim: KNOCKBACK(0.4) * 10

    // Attack cone (must match trainer): attacker facing dot needed to hit
    public static final float ATTACK_MIN_FACING_DOT = 0.90f;
    public static final float PRECISE_HIT_DOT = 0.94f;
    public static final float ATTACK_CRIT_MULT = 1.5f; // falling-hit (vanilla crit) damage multiplier

    // Rewards (must match trainer)
    public static final float REW_DAMAGE_DEALT = 1.0f;
    public static final float REW_DAMAGE_TAKEN = -1.0f;
    public static final float REW_WIN = 5.0f;
    public static final float REW_LOSE = -5.0f;
    public static final float REW_TIME_PENALTY = -0.001f;
    public static final float REW_HIT_BONUS = 1.0f;          // per landed hit, on top of per-damage
    public static final float REW_PRECISE_HIT_BONUS = 0.5f;  // landed at facing dot >= PRECISE_HIT_DOT
    public static final float REW_CRIT_BONUS = 0.0f;         // no flat crit bonus: payoff is the multiplied damage itself
    public static final float REW_JUMP_ATTACK_BONUS = 0.0f;  // no flat setup bonus: a timed crit's damage is the payoff
    public static final float REW_JUMP_RANGE_MARGIN = 1.0f;
    public static final int REW_JUMP_SETUP_WINDOW_TICKS = 15; // paid only if a crit lands in window after takeoff
    public static final float REW_JUMP_WASTE_PENALTY = 0.5f;  // jump without setup conditions
    public static final float REW_TAKEOFF_COST = 2.0f;        // every takeoff: jumping must earn its keep
    public static final float REW_JUMP_FAIL_PENALTY = 1.0f;   // setup connected non-crit or expired unconnected
    public static final float REW_RANGE_PENALTY = 0.01f;      // per tick while opponent out of striking range
    public static final float REW_SPRINT_CLOSE_BONUS = 0.03f; // per tick sprinting toward opponent while closing out-of-range distance
    public static final float REW_STRAFE_STUCK_PENALTY = 0.02f; // per tick holding one strafe direction while engaged, past grace streak
    public static final int REW_STRAFE_STUCK_TICKS = 30;
    public static final float REW_WHiff_PENALTY = 0.5f;      // swing consumed cooldown but dealt no damage
    public static final float REW_EARLY_PRESS_PENALTY = 0.05f; // attack pressed while on cooldown (wasted)
    public static final float REW_TURN_JITTER_SCALE = 0.06f; // max penalty scaled by yaw-step change this tick
    public static final float REW_FACING_SCALE = 0.02f;      // cubic precise-aim shaping, in striking range only
    public static final float REW_APPROACH_SCALE = 0.02f;
    public static final float REW_SAFE_HIT_BONUS = 3.0f;     // hit opponent cannot return that tick (out of reach)
    public static final float REW_DISENGAGE_BONUS = 2.0f;    // hit, then leave opponent range untouched in window
    public static final int REW_DISENGAGE_WINDOW_TICKS = 12;
    public static final float REW_DODGE_BONUS = 2.0f;        // opponent swung and missed at near-striking range after your recent hit
    public static final float REW_PATIENT_HIT_BONUS = 1.0f;  // landed hit with no early presses during preceding cooldown
    public static final float REW_WAIT_READY_BONUS = 0.02f;  // per tick waiting on cooldown in range facing opponent, not pressing
    public static final float REW_COMBO_BONUS_PER_LEVEL = 3.0f; // consecutive grounded untouched hits within the combo window (crits break it)
    public static final int REW_COMBO_WINDOW_TICKS = 50;
    public static final int REW_COMBO_MAX_LEVEL = 6;
    public static final float REW_DODGE_RANGE_MARGIN = 1.0f;
    public static final float REW_WIN_HEALTH_BONUS_MAX = 2.0f; // kill-win bonus scaled by remaining health
    public static final float REW_FLAWLESS_WIN_BONUS = 3.0f;   // win having taken no damage all episode
}
