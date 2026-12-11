package com.pvprl;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.LivingEntity;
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
    public void setMob(LivingEntity mob) {
        this.mob = mob;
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
        float[] obs = ObservationBuilder.build(this.mob, opponent.mob, level, arena);
        ObservationBuilder.fillCooldowns(obs, this.attackCooldown, opponent.attackCooldown);
        return obs;
    }

    public void applyAction(Action action, ServerLevel level, FighterAgent opponent, ArenaManager.ArenaBounds arena) {
        this.lastAction = action;
        if (!isAlive()) return;
        LivingEntity self = this.mob;

        // Turn (quantized mouse/aim yaw deltas)
        float yaw = self.getYRot();
        int t = Math.max(0, Math.min(4, action.turn()));
        yaw += Spec.TURN_BINS_DEG[t];
        self.setYRot(yaw);
        self.setYHeadRot(yaw);
        self.setYBodyRot(yaw);

        double yawRad = Math.toRadians(yaw);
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

        double speed = 0.12; // blocks/tick base, roughly comparable to sim
        boolean sprinting = action.sprint() == 1 && action.move() == 2;
        if (sprinting) speed *= 1.3;
        self.setSprinting(sprinting);

        Vec3 vel = self.getDeltaMovement();
        double targetVx = wishX * speed * 5.0; // scale to motion units
        double targetVz = wishZ * speed * 5.0;
        // smooth toward target
        double newVx = vel.x * 0.5 + targetVx * 0.5;
        double newVz = vel.z * 0.5 + targetVz * 0.5;

        double newVy = vel.y;
        if (action.jump() == 1 && self.onGround()) {
            newVy = 0.42; // vanilla jump
        }

        self.setDeltaMovement(newVx, newVy, newVz);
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
            self.teleportTo(level, clampedX, self.getY(), clampedZ, java.util.Set.of(), yaw, self.getXRot(), false);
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
        double yawRad = Math.toRadians(self.getYRot());
        double fx = Math.sin(yawRad);
        double fz = Math.cos(yawRad);
        double dot = (dx / dist) * fx + (dz / dist) * fz;
        if (dot < 0.5) return; // ~60 deg cone
        if (opp.hurtTime > 0) return; // i-frames

        boolean didDamage = opp.hurtServer((ServerLevel) self.level(), self.damageSources().mobAttack(self), Spec.ATTACK_DAMAGE);
        if (didDamage) {
            this.cumulativeDamageDealt += Spec.ATTACK_DAMAGE;
            opponent.cumulativeDamageTaken += Spec.ATTACK_DAMAGE;
            // small knockback
            opp.push((dx / dist) * 0.4, 0.1, (dz / dist) * 0.4);
        }
        self.swing(net.minecraft.world.InteractionHand.MAIN_HAND, net.minecraft.world.item.component.SwingAnimation.DEFAULT, false);
    }

    private void updateDamageTracking() {
        if (mob == null) return;
        lastHealth = mob.getHealth();
        lastHurtTimeSeen = mob.hurtTime;
    }
}
