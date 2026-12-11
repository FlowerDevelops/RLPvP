package com.pvprl;

public final class ScriptedPolicy {
    private ScriptedPolicy() {}

    public static Action act(float[] obs, int tick) {
        // Simple baseline: turn toward target, approach if far, back off if too close, strafe, attack when aligned.
        double relFwd = obs[Spec.O_REL_FWD] * 10.0;
        double relRight = obs[Spec.O_REL_RIGHT] * 10.0;
        double dist = obs[Spec.O_DISTANCE] * 14.0;
        double facingDot = obs[Spec.O_FACING_DOT];
        float selfCd = obs[Spec.O_SELF_CD];

        // Quantized turn, 9 bins centered at Spec.ACT_TURN_CENTER (none):
        // offsets -4..+4 map to -36,-18,-9,-3,0,+3,+9,+18,+36 deg/tick.
        int turn = Spec.ACT_TURN_CENTER;
        if (relRight > 1.2) turn = Spec.ACT_TURN_CENTER + 4;
        else if (relRight > 0.6) turn = Spec.ACT_TURN_CENTER + 3;
        else if (relRight > 0.25) turn = Spec.ACT_TURN_CENTER + 2;
        else if (relRight > 0.08) turn = Spec.ACT_TURN_CENTER + 1;
        else if (relRight < -1.2) turn = Spec.ACT_TURN_CENTER - 4;
        else if (relRight < -0.6) turn = Spec.ACT_TURN_CENTER - 3;
        else if (relRight < -0.25) turn = Spec.ACT_TURN_CENTER - 2;
        else if (relRight < -0.08) turn = Spec.ACT_TURN_CENTER - 1;

        int move = 1;
        int sprint = 0;
        if (dist > 2.8) { move = 2; sprint = 1; }
        else if (dist < 1.6) { move = 0; sprint = 0; }

        int strafe = ((tick / 20) % 2 == 0) ? 2 : 0;
        int jump = (tick % 40 == 0) ? 1 : 0;
        int attack = (dist <= Spec.ATTACK_RANGE && facingDot > 0.7 && selfCd <= 0.01f) ? 1 : 0;

        return new Action(move, strafe, turn, jump, sprint, attack);
    }
}
