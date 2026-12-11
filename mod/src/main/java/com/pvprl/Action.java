package com.pvprl;

public record Action(int move, int strafe, int turn, int jump, int sprint, int attack) {
    public static Action neutral() {
        // turn=2 is "none" in 5-bin quantized yaw
        return new Action(1, 1, 2, 0, 0, 0);
    }

    public int[] toArray() {
        return new int[]{move, strafe, turn, jump, sprint, attack};
    }

    public static Action fromArray(int[] a) {
        if (a == null || a.length < 6) return neutral();
        return new Action(clamp(a[0], 2), clamp(a[1], 2), clamp(a[2], 4), clamp(a[3], 1), clamp(a[4], 1), clamp(a[5], 1));
    }

    private static int clamp(int v, int max) {
        if (v < 0) return 0;
        if (v > max) return max;
        return v;
    }
}
