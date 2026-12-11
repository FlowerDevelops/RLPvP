package com.pvprl;

import com.mojang.blaze3d.platform.InputConstants;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.KeyMapping;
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
 * Runs once per client tick (normal 20 ticks/sec game speed) and drives the
 * real key mappings, so movement uses vanilla physics/speeds. Works on any
 * server/world; no server restrictions. All inputs go through the same vanilla
 * paths a human's do: WASD/sprint/jump/attack key mappings, Entity.turn() for
 * mouse look, and the attack key gated by the actual crosshair raycast
 * (mc.hitResult) -- no direct gameMode.attack() calls, no hits while not
 * looking at the target.
 * Observation frame: MC is left-handed (x east, z south) while the trainer sim
 * uses a math frame (x right, z up). The sim frame maps onto MC via an X-mirror,
 * under which the training-consistent observation is the physical FPS-relative
 * one: forward=(-sin(mcYaw),cos(mcYaw)), right=(-fwd.z,fwd.x), and turn bins
 * ADD to MC yaw. (Using negated yaw flips rel_right/rel_vel_right signs and
 * makes the bot strafe wrong and oscillate when turning.)
 * NOTE: forgetting to set key mappings (e.g. only setting player.input.keyPresses
 * at END_CLIENT_TICK) does not move the player, because KeyboardInput.tick()
 * rebuilds keyPresses from the key mappings every tick.
 */
public final class PlayerController {
    private boolean enabled = false;
    private MlpPolicy policy;
    private String loadedFrom = "(none)";
    private int attackCooldown = 0;
    private int attackDelay = Spec.ATTACK_COOLDOWN_TICKS; // ticks until next full-charge swing (weapon-dependent)
    private int attackPulseTicks = 0; // attack key currently held down (release next tick)
    // Aim smoothing state (client obs are noisy: remote entity velocities spike
    // on interpolation/knockback, which made the aim floor jitter violently).
    private double smoothYawStep = 0.0;
    private double smoothPitchStep = 0.0;
    private double leadVx = 0.0, leadVy = 0.0, leadVz = 0.0;
    private boolean leadInit = false;
    private int smoothTargetId = -1;
    private int tickCount = 0;
    private int targetId = -1;
    private String lastStatus = "stopped";
    // Attack-path diagnostics (see /pvprlplay status): policy attack requests
    // that passed the internal cooldown vs pulses that passed the crosshair
    // gate and actually registered a key click. attackReq>0 but pulses=0 means
    // the aim/hitResult gate is dropping swings; pulses>0 means vanilla got them.
    private long attackReq = 0;
    private long attackPulses = 0;
    private static java.lang.reflect.Field attackKeyField = null;
    private static boolean attackKeyFieldTried = false;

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
        attackReq = 0;
        attackPulses = 0;
        attackCooldown = 0;
        attackDelay = Spec.ATTACK_COOLDOWN_TICKS;
        targetId = -1;
        lastStatus = "running";
        return "[pvprl] Player control started. model=" + loadedFrom + " (use /pvprlplay stop to stop)";
    }

    public synchronized void stop() {
        enabled = false;
        lastStatus = "stopped";
        releaseInputs(Minecraft.getInstance());
    }

    private void setMovementKeys(Minecraft mc, boolean forward, boolean back, boolean left,
                                 boolean right, boolean jump, boolean shift, boolean sprint) {
        mc.options.keyUp.setDown(forward);
        mc.options.keyDown.setDown(back);
        mc.options.keyLeft.setDown(left);
        mc.options.keyRight.setDown(right);
        mc.options.keyJump.setDown(jump);
        mc.options.keyShift.setDown(shift);
        mc.options.keySprint.setDown(sprint);
    }

    private void releaseInputs(Minecraft mc) {
        if (mc == null) return;
        setMovementKeys(mc, false, false, false, false, false, false, false);
        mc.options.keyAttack.setDown(false);
        attackPulseTicks = 0;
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
        return String.format(Locale.US, "[pvprl] enabled=%s model=%s targetId=%d cooldown=%d ticks=%d attackReq=%d pulses=%d (%s)",
                enabled, loadedFrom, targetId, attackCooldown, tickCount, attackReq, attackPulses, lastStatus);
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
        if (!mc.mouseHandler.isMouseGrabbed()) { releaseInputs(mc); return; }

        if (attackPulseTicks > 0) { mc.options.keyAttack.setDown(false); attackPulseTicks = 0; }
        if (attackCooldown > 0) attackCooldown--;

        // Ensure model is loaded (works on any server; no server restrictions)
        if (policy == null) {
            String r = load(defaultCheckpoint().toString());
            if (policy == null) {
                lastStatus = "no model: " + r;
                return;
            }
        }

        LivingEntity target = findTarget(mc, player);
        if (target == null) {
            releaseInputs(mc);
            lastStatus = "running (no player/mob target in range, model loaded)";
            return;
        }
        targetId = target.getId();
        if (smoothTargetId != targetId) { // reset smoothing on target switch
            smoothTargetId = targetId;
            smoothYawStep = 0.0; smoothPitchStep = 0.0; leadInit = false;
        }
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

        double yawRad = Math.toRadians(self.getYRot());
        double fx = -Math.sin(yawRad); // physical MC forward
        double fz = Math.cos(yawRad);
        double rx = -fz;               // physical MC right
        double rz = fx;

        Vec3 sp = self.position();
        Vec3 op = opp.position();
        double dx = op.x - sp.x;
        double dz = op.z - sp.z;
        double dist = Math.sqrt(dx * dx + dz * dz);

        double relFwd = dx * fx + dz * fz;
        double relRight = dx * rx + dz * rz;

        Vec3 sv = self.getDeltaMovement();
        Vec3 ov = opp.getDeltaMovement();
        double dvx = (ov.x - sv.x) * 20.0;
        double dvz = (ov.z - sv.z) * 20.0;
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
        out[Spec.O_SELF_CD] = clamp(attackCooldown / (float) Math.max(1, attackDelay), 0f, 1f);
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
        // Vertical velocity (blocks/sec, normalized) and sprint flag: needed so the
        // policy can time crits (falling, vy<0, not sprinting) instead of blind jump-spam.
        out[Spec.O_SELF_VEL_Y] = clamp((float) (sv.y * 20.0 / 10.0), -1f, 1f);
        out[Spec.O_OPP_VEL_Y] = clamp((float) (ov.y * 20.0 / 10.0), -1f, 1f);
        out[Spec.O_SELF_SPRINT] = self.isSprinting() ? 1f : 0f;
        return out;
    }

    private void applyAction(Minecraft mc, LocalPlayer player, LivingEntity target, Action action) {
        // --- Aim (legit mouse look via Entity.turn, the function real mouse
        // movement ultimately calls; turn() scales inputs by 0.15 internally,
        // so pass degrees/0.15). Yaw step is proportional to the actual angle
        // to the target, capped by the policy's chosen turn bin (3/9/18/36 deg):
        // full bins overshoot and oscillate (violent shaking) when nearly aligned.
        int t = Math.max(0, Math.min(Spec.TURN_BINS_DEG.length - 1, action.turn()));
        // Aim at the target's predicted position ~2 ticks ahead (input/network
        // latency), like a human leading a strafing opponent. Sim mirrors this.
        Vec3 tvRaw = target.getDeltaMovement().scale(20.0); // blocks/sec
        if (!leadInit) { leadVx = tvRaw.x; leadVy = tvRaw.y; leadVz = tvRaw.z; leadInit = true; }
        else { // EMA: remote velocities spike on interpolation corrections
            leadVx += (tvRaw.x - leadVx) * 0.35;
            leadVy += (tvRaw.y - leadVy) * 0.35;
            leadVz += (tvRaw.z - leadVz) * 0.35;
        }
        // Clamp the lead velocity: remote deltaMovement spikes on
        // interpolation/knockback corrections and would jerk the aim point
        // blocks away; real speeds are <= ~6 b/s horizontal.
        leadVx = Math.max(-8.0, Math.min(8.0, leadVx));
        leadVz = Math.max(-8.0, Math.min(8.0, leadVz));
        leadVy = Math.max(-12.0, Math.min(12.0, leadVy));
        Vec3 tv = new Vec3(leadVx, leadVy, leadVz);
        double aimX = target.getX() + tv.x * 0.10;
        double aimY = target.getY() + tv.y * 0.10;
        double aimZ = target.getZ() + tv.z * 0.10;
        double dxT = aimX - player.getX();
        double dzT = aimZ - player.getZ();
        double distH = Math.sqrt(dxT * dxT + dzT * dzT);
        double mcRad = Math.toRadians(player.getYRot());
        double fwdX = -Math.sin(mcRad), fwdZ = Math.cos(mcRad);
        double rightX = -fwdZ, rightZ = fwdX;
        double relFwd = dxT * fwdX + dzT * fwdZ;
        double relRight = dxT * rightX + dzT * rightZ;
        double yawStepDeg = 0.0;
        double aimAngleDeg = 0.0;
        if (distH > 1e-4) {
            double angleDeg = Math.toDegrees(Math.atan2(relRight, relFwd)); // + = target to the right
            aimAngleDeg = angleDeg;
            double binStep = Spec.TURN_BINS_DEG[t];
            if (Math.abs(angleDeg) < 1.0) yawStepDeg = 0.0;                    // precise deadzone
            // Aim servo (mirrors sim): whenever the policy is not deliberately
            // turning away, snap proportionally to the lead point up to the
            // hardest bin -- the chosen bin must not throttle cursor speed.
            else if (binStep == 0.0 || Math.signum(angleDeg) == Math.signum(binStep))
                yawStepDeg = Math.max(-Spec.TURN_DEG_PER_TICK, Math.min(Spec.TURN_DEG_PER_TICK, angleDeg));
            else yawStepDeg = binStep;                                        // policy wants to turn away: full bin
        }
        // Pitch servo toward target center (sim is yaw-only; legit crosshair
        // hits need pitch alignment when target height differs).
        double eyeDy = (aimY + target.getBbHeight() * 0.5) - (player.getY() + player.getEyeHeight());
        double desiredPitch = -Math.toDegrees(Math.atan2(eyeDy, Math.max(distH, 1e-4)));
        double pitchDiff = desiredPitch - player.getXRot();
        double pitchStepDeg = Math.abs(pitchDiff) < 0.3 ? 0.0 : Math.max(-9.0, Math.min(9.0, pitchDiff));
        // Smooth the applied steps (EMA): greedy policy + noisy client obs
        // otherwise flips direction each tick -> visible mouse jitter. Kept
        // light (0.7/0.6): the sim applies steps directly, and heavy smoothing
        // made snap turns lag seconds behind strafing targets.
        // Adaptive smoothing: snap immediately when far off-target (the lag
        // otherwise misses strafing targets), smooth only when nearly aligned.
        double yawAlpha = Math.abs(aimAngleDeg) > 15.0 ? 1.0 : 0.7;
        double pitchAlpha = Math.abs(pitchDiff) > 10.0 ? 1.0 : 0.6;
        smoothYawStep += (yawStepDeg - smoothYawStep) * yawAlpha;
        smoothPitchStep += (pitchStepDeg - smoothPitchStep) * pitchAlpha;
        double appliedYaw = Math.abs(smoothYawStep) < 0.05 ? 0.0 : smoothYawStep;
        double appliedPitch = Math.abs(smoothPitchStep) < 0.05 ? 0.0 : smoothPitchStep;
        if (appliedYaw != 0.0 || appliedPitch != 0.0) {
            player.turn(appliedYaw / 0.15, appliedPitch / 0.15);
        }

        // Movement inputs. Far-range backpedal override (mirrored in sim):
        // the trained policy learned to back away whenever far (exploiting the
        // sim arena clamp), which in open world = endless retreat. Beyond
        // striking range, a "back" output is executed as forward (approach);
        // close-range back/kiting is preserved.
        double distToTarget = Math.sqrt(dxT * dxT + dzT * dzT);
        boolean forward = action.move() == 2 || (action.move() == 0 && distToTarget > 3.25);
        boolean back = action.move() == 0 && distToTarget <= 3.25;
        boolean left = action.strafe() == 0;
        boolean right = action.strafe() == 2;
        boolean jump = action.jump() == 1;
        boolean sprint = action.sprint() == 1 && forward;
        boolean shift = false;

        // Drive real key mappings: KeyboardInput.tick() reads these each tick
        // (it overwrites player.input.keyPresses, so setting that field alone
        // would never move the player). Vanilla physics then applies normal
        // walk/sprint/jump speeds at standard game speed.
        setMovementKeys(mc, forward, back, left, right, jump, shift, sprint);
        player.setSprinting(sprint);

        // Attack (fully legit): pulse the real attack key for one tick, but
        // only when vanilla's own crosshair raycast (mc.hitResult, updated by
        // the game every frame from actual aim) is on the target entity.
        // No direct gameMode.attack() -- hits happen exactly like a human's:
        // crosshair on target, attack-speed cooldown and miss penalty apply.
        if (action.attack() == 1 && attackCooldown <= 0) {
            attackReq++;
            if (mc.hitResult instanceof net.minecraft.world.phys.EntityHitResult ehr
                    && ehr.getType() == net.minecraft.world.phys.HitResult.Type.ENTITY
                    && ehr.getEntity() == target) {
                mc.options.keyAttack.setDown(true);
                registerAttackClick(mc);
                attackPulseTicks = 1;
                // Space hits to the held weapon's real full-charge delay
                // (sword ~12.5t, axe ~20t) instead of the sim's flat 10t:
                // swinging earlier in vanilla deals scaled-down damage, so
                // waiting for full charge lands full-damage (and full crit) hits.
                attackDelay = Math.max(Spec.ATTACK_COOLDOWN_TICKS,
                        Math.round(player.getCurrentItemAttackStrengthDelay()));
                attackCooldown = attackDelay;
                attackPulses++;
            }
        }
    }

    /**
     * Register an actual attack-key click with vanilla's input system.
     * In MC 26.3, KeyMapping.setDown() ONLY sets the held state -- it does
     * not increment clickCount (verified in the mapped jar bytecode). Held
     * state is what movement keys need (KeyboardInput reads it every tick,
     * which is why WASD/sprint/jump always worked), but attacking goes
     * through Minecraft.handleKeybinds() -> keyAttack.consumeClick() ->
     * startAttack(). With setDown alone the clickCount stays 0 forever and
     * the bot can never swing, no matter what the policy outputs. Real key
     * presses increment clickCount via KeyMapping.click(Key) (the GLFW
     * handler's entry point); do the same for the attack mapping's currently
     * bound key. Falls back to the default key if the bound-key field cannot
     * be read reflectively.
     */
    private void registerAttackClick(Minecraft mc) {
        try {
            KeyMapping km = mc.options.keyAttack;
            InputConstants.Key key = null;
            if (!attackKeyFieldTried) {
                attackKeyFieldTried = true;
                try {
                    attackKeyField = KeyMapping.class.getDeclaredField("key");
                    attackKeyField.setAccessible(true);
                } catch (Exception ignored) {
                    attackKeyField = null;
                }
            }
            if (attackKeyField != null) {
                Object v = attackKeyField.get(km);
                if (v instanceof InputConstants.Key k) key = k;
            }
            if (key == null) key = km.getDefaultKey();
            if (key != null) KeyMapping.click(key);
        } catch (Exception e) {
            System.out.println("[pvprl] registerAttackClick failed: " + e);
        }
    }
    
    private static Path defaultCheckpoint() {
        return FabricLoader.getInstance().getGameDir().resolve("pvprl").resolve("checkpoints").resolve("actor_latest.bin");
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
