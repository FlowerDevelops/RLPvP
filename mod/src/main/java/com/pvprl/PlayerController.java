package com.pvprl;

import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.player.Input;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * Client-side controller: drives the local player using the trained policy.
 * Intended for use in your own single-player/local world only.
 */
public final class PlayerController {
    private boolean enabled = false;
    private MlpPolicy policy;
    private String loadedFrom = "(none)";
    private int attackCooldown = 0;
    private int tickCount = 0;
    private int targetId = -1;
    private String lastStatus = "stopped";

    public synchronized String start() {
        Minecraft mc = Minecraft.getInstance();
        if (mc.player == null || mc.level == null) {
            return "[pvprl] Join a world first.";
        }
        if (policy == null) {
            Path def = defaultCheckpoint();
            String r = load(def.toString());
            if (policy == null) {
                return "[pvprl] Could not auto-load model. " + r + " | gameDir=" + FabricLoader.getInstance().getGameDir();
            }
        }
        enabled = true;
        tickCount = 0;
        attackCooldown = 0;
        targetId = -1;
        lastStatus = "running";
        return "[pvprl] Player control started. model=" + loadedFrom + " (use /pvprlplay stop to stop)";
    }

    public synchronized void stop() {
        enabled = false;
        lastStatus = "stopped";
        // release inputs
        Minecraft mc = Minecraft.getInstance();
        if (mc.player != null) {
            mc.player.input.keyPresses = Input.EMPTY;
            mc.player.setSprinting(false);
        }
    }

    public synchronized String load(String pathStr) {
        try {
            Path p = Path.of(pathStr.trim());
            if (!p.isAbsolute()) p = FabricLoader.getInstance().getGameDir().resolve(p);
            p = p.normalize();
            if (!Files.exists(p)) {
                // also try common fallback
                Path alt = FabricLoader.getInstance().getGameDir().resolve("pvprl").resolve("checkpoints").resolve(pathStr.trim());
                if (Files.exists(alt)) p = alt.normalize();
                else return "[pvprl] Checkpoint not found: " + p;
            }
            policy = MlpPolicy.load(p);
            loadedFrom = p.toAbsolutePath().toString();
            System.out.println("[pvprl] Loaded model: " + loadedFrom);
            return "[pvprl] Loaded model: " + loadedFrom;
        } catch (Exception e) {
            e.printStackTrace();
            return "[pvprl] Failed to load model: " + e.getClass().getSimpleName() + ": " + e.getMessage();
        }
    }

    public synchronized String status() {
        return String.format(Locale.US, "[pvprl] enabled=%s model=%s targetId=%d cooldown=%d ticks=%d (%s)",
                enabled, loadedFrom, targetId, attackCooldown, tickCount, lastStatus);
    }

    public void tick(Minecraft mc) {
        if (!enabled) return;
        LocalPlayer player = mc.player;
        if (player == null || mc.level == null) return;
        if (mc.getDebugOverlay().showDebugScreen()) { /* allow debug */ }
        // no public screen field in this mapping; check via game mode/input focus heuristic
        // skip when a menu is open by detecting that mouse is released is not directly exposed here;
        // safest: if player input is not being used, just return when there is no active attack/look context.
        // Use reflection-free heuristic: menus set screen; in 26.3 field name differs. We guard by checking current overlay via isPaused() is not right.
        // Fallback: if the window has no mouse grab we should not fight menus.
        if (!mc.mouseHandler.isMouseGrabbed()) return;
        if (policy == null) { stop(); return; }

        // Safety: allow only own single-player/integrated server or localhost local server.
        if (!isAllowedServer(mc)) {
            lastStatus = "blocked (only single-player or localhost/local server allowed)";
            player.input.keyPresses = Input.EMPTY;
            player.setSprinting(false);
            return;
        }

        // Ensure model is loaded
        if (policy == null) {
            String r = load(defaultCheckpoint().toString());
            if (policy == null) {
                lastStatus = "no model: " + r;
                return;
            }
        }

        LivingEntity target = findTarget(mc, player);
        if (target == null) {
            player.input.keyPresses = Input.EMPTY;
            player.setSprinting(false);
            lastStatus = "running (no player/mob target in range, model loaded)";
            return;
        }
        targetId = target.getId();
        lastStatus = "running (target=" + target.getName().getString() + ")";

        float[] obs = buildObservation(player, target);
        Action action = policy.actGreedy(obs);
        applyAction(mc, player, target, action);
        tickCount++;
    }

    private LivingEntity findTarget(Minecraft mc, LocalPlayer player) {
        Vec3 p = player.position();
        AABB box = new AABB(p.x - 24, p.y - 8, p.z - 24, p.x + 24, p.y + 8, p.z + 24);
        List<LivingEntity> candidates = mc.level.getEntitiesOfClass(LivingEntity.class, box,
                e -> e != player && e.isAlive() && !e.isRemoved() && !e.isSpectator() && e.distanceTo(player) < 32.0f
                        && e instanceof net.minecraft.world.entity.player.Player);
        // Also allow any living entity if no player found? No: user asked to attack players.
        if (candidates.isEmpty()) {
            // Fallback: if in single-player world with no other players, target nearest mob so it still works.
            List<LivingEntity> mobs = mc.level.getEntitiesOfClass(LivingEntity.class, box,
                    e -> e != player && e.isAlive() && !e.isRemoved() && e.distanceTo(player) < 32.0f
                            && !(e instanceof net.minecraft.world.entity.player.Player));
            candidates = mobs;
        }
        if (candidates.isEmpty()) return null;
        // prefer current target if still valid
        for (LivingEntity e : candidates) {
            if (e.getId() == targetId) return e;
        }
        candidates.sort(Comparator.comparingDouble(player::distanceToSqr));
        return candidates.get(0);
    }

    private float[] buildObservation(LocalPlayer self, LivingEntity opp) {
        float[] out = new float[Spec.OBS_DIM];

        float yawDeg = self.getYRot();
        double yawRad = Math.toRadians(yawDeg);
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

        Vec3 sv = self.getDeltaMovement();
        Vec3 ov = opp.getDeltaMovement();
        double dvx = ov.x - sv.x;
        double dvz = ov.z - sv.z;
        double relVelFwd = dvx * fx + dvz * fz;
        double relVelRight = dvx * rx + dvz * rz;

        double facingDot = 0.0;
        if (dist > 1e-5) facingDot = (dx / dist) * fx + (dz / dist) * fz;

        out[Spec.O_REL_FWD] = clamp((float) (relFwd / 10.0), -1f, 1f);
        out[Spec.O_REL_RIGHT] = clamp((float) (relRight / 10.0), -1f, 1f);
        out[Spec.O_REL_VEL_FWD] = clamp((float) (relVelFwd / 8.0), -1f, 1f);
        out[Spec.O_REL_VEL_RIGHT] = clamp((float) (relVelRight / 8.0), -1f, 1f);
        out[Spec.O_DISTANCE] = clamp((float) (dist / 14.0), 0f, 1f);
        out[Spec.O_SELF_HP] = clamp(self.getHealth() / 20.0f, 0f, 1f);
        out[Spec.O_OPP_HP] = clamp(opp.getHealth() / Math.max(1.0f, opp.getMaxHealth()), 0f, 1f);
        out[Spec.O_SELF_CD] = clamp(attackCooldown / (float) Spec.ATTACK_COOLDOWN_TICKS, 0f, 1f);
        out[Spec.O_OPP_CD] = 0f; // unknown on client for mobs/players reliably
        out[Spec.O_SELF_HURT] = clamp(self.hurtTime / 10.0f, 0f, 1f);
        out[Spec.O_OPP_HURT] = clamp(opp.hurtTime / 10.0f, 0f, 1f);
        out[Spec.O_SELF_GROUND] = self.onGround() ? 1f : 0f;
        out[Spec.O_OPP_GROUND] = opp.onGround() ? 1f : 0f;
        // No arena walls known in normal world; report "far"
        out[Spec.O_WALL_FWD] = 1f;
        out[Spec.O_WALL_BACK] = 1f;
        out[Spec.O_WALL_LEFT] = 1f;
        out[Spec.O_WALL_RIGHT] = 1f;
        out[Spec.O_FACING_DOT] = clamp((float) facingDot, -1f, 1f);
        return out;
    }

    private void applyAction(Minecraft mc, LocalPlayer player, LivingEntity target, Action action) {
        // Turn (limit to human-like rate)
        float yaw = player.getYRot();
        if (action.turn() == 0) yaw -= Spec.TURN_DEG_PER_TICK;
        else if (action.turn() == 2) yaw += Spec.TURN_DEG_PER_TICK;
        player.setYRot(yaw);
        player.setYHeadRot(yaw);

        // Movement inputs
        boolean forward = action.move() == 2;
        boolean back = action.move() == 0;
        boolean left = action.strafe() == 0;
        boolean right = action.strafe() == 2;
        boolean jump = action.jump() == 1;
        boolean sprint = action.sprint() == 1 && forward;
        boolean shift = false;

        player.input.keyPresses = new Input(forward, back, left, right, jump, shift, sprint);
        player.setSprinting(sprint);

        // Attack (model-controlled; also allow when very close & facing enough)
        if (attackCooldown > 0) attackCooldown--;
        if (action.attack() == 1 && attackCooldown <= 0) {
            double dx = target.getX() - player.getX();
            double dz = target.getZ() - player.getZ();
            double dist = Math.sqrt(dx * dx + dz * dz);
            double yawRad = Math.toRadians(player.getYRot());
            double fx = Math.sin(yawRad);
            double fz = Math.cos(yawRad);
            double dot = dist > 1e-5 ? (dx / dist) * fx + (dz / dist) * fz : -1;
            if (dist <= Spec.ATTACK_RANGE + 0.6 && dot > 0.2 && mc.gameMode != null) {
                mc.gameMode.attack(player, target);
                player.swing(net.minecraft.world.InteractionHand.MAIN_HAND, net.minecraft.world.item.component.SwingAnimation.DEFAULT, false);
                attackCooldown = Spec.ATTACK_COOLDOWN_TICKS;
            }
        }
    }

    private static boolean isAllowedServer(Minecraft mc) {
        if (mc.getSingleplayerServer() != null) return true; // own integrated/single-player (including opened to LAN)
        if (mc.getConnection() == null) return false;
        try {
            net.minecraft.client.multiplayer.ServerData sd = mc.getCurrentServer();
            if (sd == null) {
                // Connected but no ServerData entry (e.g. direct connect). Check connection address.
                String addr = String.valueOf(mc.getConnection().getConnection().getRemoteAddress());
                return isLocalAddress(addr);
            }
            String ip = sd.ip == null ? "" : sd.ip.toLowerCase(Locale.ROOT).trim();
            return isLocalAddress(ip);
        } catch (Throwable t) {
            return false;
        }
    }

    private static boolean isLocalAddress(String addr) {
        if (addr == null) return false;
        String a = addr.toLowerCase(Locale.ROOT).trim();
        // Netty often formats as /127.0.0.1:25565
        a = a.replace("/", "");
        return a.startsWith("localhost")
                || a.startsWith("127.0.0.1")
                || a.startsWith("0.0.0.0")
                || a.startsWith("::1")
                || a.startsWith("[::1]");
    }

    private static Path defaultCheckpoint() {
        return FabricLoader.getInstance().getGameDir().resolve("pvprl").resolve("checkpoints").resolve("actor_latest.bin");
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
