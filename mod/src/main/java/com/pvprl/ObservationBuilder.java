package com.pvprl;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.Vec3;

public final class ObservationBuilder {
    private ObservationBuilder() {}

    /**
     * Build the canonical 18-dim observation for {@code self} looking at {@code opp}.
     * All values are normalized and relative to self's facing, matching the C simulator.
     */
    public static float[] build(LivingEntity self, LivingEntity opp, ServerLevel level, ArenaManager.ArenaBounds arena,
                                  double selfYawDeg, double selfVxBps, double selfVzBps,
                                  double oppVxBps, double oppVzBps) {
        float[] out = new float[Spec.OBS_DIM];

        double yawRad = Math.toRadians(selfYawDeg);
        // Match sim: fx=sin(yaw), fz=cos(yaw) where yaw 0 faces +Z, 90 faces +X (internal convention)
        double fx = Math.sin(yawRad);
        double fz = Math.cos(yawRad);
        double rx = fz;
        double rz = -fx;

        Vec3 sp = self.position();
        Vec3 op = opp.position();
        double dx = op.x - sp.x;
        double dz = op.z - sp.z;
        double dist = Math.sqrt(dx * dx + dz * dz);

        double relFwd = dx * fx + dz * fz;
        double relRight = dx * rx + dz * rz;

        // Velocities are sim units (blocks/sec), tracked by FighterAgent.
        double dvx = oppVxBps - selfVxBps;
        double dvz = oppVzBps - selfVzBps;
        double relVelFwd = dvx * fx + dvz * fz;
        double relVelRight = dvx * rx + dvz * rz;

        double facingDot = 0.0;
        if (dist > 1e-5) {
            facingDot = (dx / dist) * fx + (dz / dist) * fz;
        }

        out[Spec.O_REL_FWD] = clamp((float) (relFwd / 10.0), -1f, 1f);
        out[Spec.O_REL_RIGHT] = clamp((float) (relRight / 10.0), -1f, 1f);
        out[Spec.O_REL_VEL_FWD] = clamp((float) (relVelFwd / 8.0), -1f, 1f);
        out[Spec.O_REL_VEL_RIGHT] = clamp((float) (relVelRight / 8.0), -1f, 1f);
        out[Spec.O_DISTANCE] = clamp((float) (dist / 14.0), 0f, 1f);
        out[Spec.O_SELF_HP] = clamp(self.getHealth() / Spec.MAX_HEALTH, 0f, 1f);
        out[Spec.O_OPP_HP] = clamp(opp.getHealth() / Spec.MAX_HEALTH, 0f, 1f);
        // Cooldown is tracked by FighterAgent and filled via fillCooldowns().
        out[Spec.O_SELF_CD] = 0.0f;
        out[Spec.O_OPP_CD] = 0.0f;
        out[Spec.O_SELF_HURT] = clamp(self.hurtTime / 10.0f, 0f, 1f);
        out[Spec.O_OPP_HURT] = clamp(opp.hurtTime / 10.0f, 0f, 1f);
        out[Spec.O_SELF_GROUND] = self.onGround() ? 1f : 0f;
        out[Spec.O_OPP_GROUND] = opp.onGround() ? 1f : 0f;

        // Wall distances in local axes against arena bounds
        double cx = arena.centerX();
        double cz = arena.centerZ();
        double half = arena.halfSize();
        out[Spec.O_WALL_FWD] = clamp((float) (wallDistance(sp.x - cx, sp.z - cz, fx, fz, half) / 14.0), 0f, 1f);
        out[Spec.O_WALL_BACK] = clamp((float) (wallDistance(sp.x - cx, sp.z - cz, -fx, -fz, half) / 14.0), 0f, 1f);
        out[Spec.O_WALL_LEFT] = clamp((float) (wallDistance(sp.x - cx, sp.z - cz, -rx, -rz, half) / 14.0), 0f, 1f);
        out[Spec.O_WALL_RIGHT] = clamp((float) (wallDistance(sp.x - cx, sp.z - cz, rx, rz, half) / 14.0), 0f, 1f);
        out[Spec.O_FACING_DOT] = clamp((float) facingDot, -1f, 1f);

        return out;
    }

    public static void fillCooldowns(float[] obs, int selfCdTicks, int oppCdTicks) {
        obs[Spec.O_SELF_CD] = clamp(selfCdTicks / (float) Spec.ATTACK_COOLDOWN_TICKS, 0f, 1f);
        obs[Spec.O_OPP_CD] = clamp(oppCdTicks / (float) Spec.ATTACK_COOLDOWN_TICKS, 0f, 1f);
    }

    private static double wallDistance(double px, double pz, double dx, double dz, double half) {
        double best = 99.0;
        if (Math.abs(dx) > 1e-6) {
            double boundary = dx > 0 ? half : -half;
            double t = (boundary - px) / dx;
            if (t > 0 && t < best) best = t;
        }
        if (Math.abs(dz) > 1e-6) {
            double boundary = dz > 0 ? half : -half;
            double t = (boundary - pz) / dz;
            if (t > 0 && t < best) best = t;
        }
        return best;
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
