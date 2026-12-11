package com.pvprl;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.phys.Vec3;

public final class FighterAgent {
    private final String name;
    private LivingEntity mob;
    private int attackCooldown = 0;
    private int lastHurtTimeSeen = 0;
    private float lastHealth = Spec.MAX_HEALTH;
    private float cumulativeDamageDealt = 0f;
    private float cumulativeDamageTaken = 0f;
    private Action lastAction = Action.neutral();

    public FighterAgent(String name) {
        this.name = name;
    }

    public String name() { return name; }
    public LivingEntity mob() { return mob; }
    // Internal sim-convention yaw (fx=sin, fz=cos); MC entity yaw is its negation.
    private double yawDeg = 0.0;
    // Velocity state in blocks/sec (matches C sim units).
    private double velX = 0.0;
    private double velZ = 0.0;

    public void setMob(LivingEntity mob) {
        this.mob = mob;
        this.yawDeg = mob != null ? normalizeYaw(-mob.getYRot()) : 0.0;
        this.velX = 0.0;
        this.velZ = 0.0;
        this.attackCooldown = 0;
        this.lastHurtTimeSeen = 0;
        this.lastHealth = mob != null ? mob.getHealth() : Spec.MAX_HEALTH;
        this.cumulativeDamageDealt = 0f;
        this.cumulativeDamageTaken = 0f;
        this.lastAction = Action.neutral();
    }

    public boolean isAlive() {
        return mob != null && mob.isAlive() && !mob.isRemoved();
    }

    public int attackCooldown() { return attackCooldown; }
    public float cumulativeDamageDealt() { return cumulativeDamageDealt; }
    public float cumulativeDamageTaken() { return cumulativeDamageTaken; }
    public Action lastAction() { return lastAction; }

    public void addDamageDealt(float d) { cumulativeDamageDealt += d; }
    public void addDamageTaken(float d) { cumulativeDamageTaken += d; }

    public void tickCooldown() {
        if (attackCooldown > 0) attackCooldown--;
    }

    public float[] observe(ServerLevel level, FighterAgent opponent, ArenaManager.ArenaBounds arena) {
        float[] obs = ObservationBuilder.build(this.mob, opponent.mob, level, arena,
                this.yawDeg, this.velX, this.velZ, opponent.velX, opponent.velZ);
        ObservationBuilder.fillCooldowns(obs, this.attackCooldown, opponent.attackCooldown);
        return obs;
    }

    void addVelocityBps(double vx, double vz) { this.velX += vx; this.velZ += vz; }

    static double normalizeYaw(double yaw) {
        while (yaw > 180.0) yaw -= 360.0;
        while (yaw < -180.0) yaw += 360.0;
        return yaw;
    }

    public void applyAction(Action action, ServerLevel level, FighterAgent opponent, ArenaManager.ArenaBounds arena) {
        this.lastAction = action;
        if (!isAlive()) return;
        LivingEntity self = this.mob;

        self.clearFire();

        // Turn (quantized mouse/aim yaw deltas) in internal sim yaw; entity yaw is negated.
        int t = Math.max(0, Math.min(4, action.turn()));
        this.yawDeg = normalizeYaw(this.yawDeg + Spec.TURN_BINS_DEG[t]);
        float mcYaw = (float) -this.yawDeg;
        self.setYRot(mcYaw);
        self.setYHeadRot(mcYaw);
        self.setYBodyRot(mcYaw);

        double yawRad = Math.toRadians(this.yawDeg);
        double fx = Math.sin(yawRad);
        double fz = Math.cos(yawRad);
        double rx = fz;
        double rz = -fx;

        double wishX = 0;
        double wishZ = 0;
        if (action.move() == 2) { wishX += fx; wishZ += fz; }
        else if (action.move() == 0) { wishX -= fx; wishZ -= fz; }
        if (action.strafe() == 2) { wishX += rx; wishZ += rz; }
        else if (action.strafe() == 0) { wishX -= rx; wishZ -= rz; }

        double len = Math.sqrt(wishX * wishX + wishZ * wishZ);
        if (len > 1e-5) { wishX /= len; wishZ /= len; }

        boolean sprinting = action.sprint() == 1 && action.move() == 2;
        self.setSprinting(sprinting);

        // Match C sim: accel-limited velocity (blocks/sec) toward wish*MAX_SPEED, then displace by v*DT.
        // NOTE: relying on setDeltaMovement alone did not move NoAI mobs in-game, so move explicitly.
        double maxSpd = Spec.MAX_SPEED * (sprinting ? Spec.SPRINT_MULT : 1.0f);
        double targetVx = wishX * maxSpd;
        double targetVz = wishZ * maxSpd;
        double dvx = targetVx - this.velX;
        double dvz = targetVz - this.velZ;
        double maxDv = Spec.ACCEL * Spec.SIM_DT;
        double dlen = Math.sqrt(dvx * dvx + dvz * dvz);
        if (dlen > maxDv && dlen > 1e-6) { dvx = dvx / dlen * maxDv; dvz = dvz / dlen * maxDv; }
        this.velX += dvx;
        this.velZ += dvz;
        if (len < 1e-5 && self.onGround()) {
            this.velX *= Spec.FRICTION_GROUND;
            this.velZ *= Spec.FRICTION_GROUND;
        }

        double vy = self.getDeltaMovement().y;
        if (action.jump() == 1 && self.onGround()) {
            vy = 0.42; // vanilla jump impulse (blocks/tick)
        }

        self.move(MoverType.SELF, new Vec3(this.velX * Spec.SIM_DT, 0.0, this.velZ * Spec.SIM_DT));
        // Keep horizontal delta zero so entity travel does not double-apply movement next tick.
        self.setDeltaMovement(0.0, vy, 0.0);
        self.needsSync = true;
        self.fallDistance = 0;

        // Clamp to arena
        double x = self.getX();
        double z = self.getZ();
        double minX = arena.centerX() - arena.halfSize();
        double maxX = arena.centerX() + arena.halfSize();
        double minZ = arena.centerZ() - arena.halfSize();
        double maxZ = arena.centerZ() + arena.halfSize();
        double clampedX = Math.max(minX, Math.min(maxX, x));
        double clampedZ = Math.max(minZ, Math.min(maxZ, z));
        if (clampedX != x || clampedZ != z) {
            self.teleportTo(level, clampedX, self.getY(), clampedZ, java.util.Set.of(), mcYaw, self.getXRot(), false);
            this.velX = 0.0;
            this.velZ = 0.0;
            self.setDeltaMovement(0, self.getDeltaMovement().y, 0);
        }

        // Attack (server-side, with range/facing/cooldown checks matching spec)
        if (action.attack() == 1 && attackCooldown <= 0) {
            attackCooldown = Spec.ATTACK_COOLDOWN_TICKS;
            tryAttack(opponent);
        }

        tickCooldown();
        updateDamageTracking();
    }

    private void tryAttack(FighterAgent opponent) {
        if (opponent == null || !opponent.isAlive()) return;
        LivingEntity self = this.mob;
        LivingEntity opp = opponent.mob;
        double dx = opp.getX() - self.getX();
        double dz = opp.getZ() - self.getZ();
        double dist = Math.sqrt(dx * dx + dz * dz);
        if (dist > Spec.ATTACK_RANGE || dist < 1e-5) return;
        double yawRad = Math.toRadians(this.yawDeg);
        double fx = Math.sin(yawRad);
        double fz = Math.cos(yawRad);
        double dot = (dx / dist) * fx + (dz / dist) * fz;
        if (dot < 0.5) return; // ~60 deg cone
        if (opp.hurtTime > 0) return; // i-frames

        boolean didDamage = opp.hurtServer((ServerLevel) self.level(), self.damageSources().mobAttack(self), Spec.ATTACK_DAMAGE);
        if (didDamage) {
            this.cumulativeDamageDealt += Spec.ATTACK_DAMAGE;
            opponent.cumulativeDamageTaken += Spec.ATTACK_DAMAGE;
            // knockback folded into opponent velocity state (sim: KNOCKBACK*10 blocks/sec)
            opponent.addVelocityBps((dx / dist) * Spec.KNOCKBACK_BPS, (dz / dist) * Spec.KNOCKBACK_BPS);
        }
        self.swing(net.minecraft.world.InteractionHand.MAIN_HAND, net.minecraft.world.item.component.SwingAnimation.DEFAULT, false);
    }

    private void updateDamageTracking() {
        if (mob == null) return;
        lastHealth = mob.getHealth();
        lastHurtTimeSeen = mob.hurtTime;
    }
}
