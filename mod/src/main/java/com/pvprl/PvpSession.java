package com.pvprl;

import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.phys.Vec3;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Locale;

public final class PvpSession {
    public enum OpponentMode { SELF_PLAY, SCRIPTED, BRIDGE, PLAYER_BOT }

    private final MinecraftServer server;
    private final ServerLevel level;
    private final ArenaManager.ArenaBounds arena;
    private final FighterAgent a = new FighterAgent("A");
    private final FighterAgent b = new FighterAgent("B");
    private final MatchLogger logger;

    private OpponentMode mode = OpponentMode.SELF_PLAY;
    private MlpPolicy policy; // for in-mod inference
    private TrainerBridge bridge; // optional (stdin/stdout)
    private TcpTrainerBridge tcpBridge; // optional (TCP to trainer serve)

    private boolean running = false;
    private int matchTicks = 0;
    private int matchId = 0;
    private int winsA = 0, winsB = 0, draws = 0;
    private long totalTicks = 0;
    private double totalDamage = 0;
    private float lastRewardA = 0f;
    private float prevDist = 0f;

    private Path checkpointPath;

    public PvpSession(MinecraftServer server, ServerLevel level, ArenaManager.ArenaBounds arena, Path checkpointPath) {
        this.server = server;
        this.level = level;
        this.arena = arena;
        this.checkpointPath = checkpointPath;
        this.logger = new MatchLogger(checkpointPath.getParent().resolve("mod_matches.csv"));
    }

    public boolean isRunning() { return running; }
    public ArenaManager.ArenaBounds arena() { return arena; }

    public void setMode(OpponentMode mode) { this.mode = mode; }
    public OpponentMode mode() { return mode; }

    public void setPolicy(MlpPolicy policy) { this.policy = policy; }
    public MlpPolicy policy() { return policy; }

    public void setBridge(TrainerBridge bridge) { this.bridge = bridge; }
    public TrainerBridge bridge() { return bridge; }
    public void setTcpBridge(TcpTrainerBridge b) { this.tcpBridge = b; }
    public TcpTrainerBridge tcpBridge() { return tcpBridge; }

    public void start(ServerPlayer caller) {
        if (mode == OpponentMode.PLAYER_BOT) {
            spawnBotOnly();
        } else {
            spawnFighters();
        }
        running = true;
        matchTicks = 0;
        prevDist = distanceAB();
        broadcast("Started PvP RL session. mode=" + mode + " checkpoint=" + checkpointPath);
    }

    public void stop(String reason) {
        running = false;
        if (bridge != null) {
            try { bridge.save(); } catch (IOException ignored) {}
            bridge.close();
            bridge = null;
        }
        if (tcpBridge != null) {
            try { tcpBridge.save(); } catch (IOException ignored) {}
            tcpBridge.close();
            tcpBridge = null;
        }
        despawnFighters();
        broadcast("Stopped PvP RL session (" + reason + ").");
    }

    public void resetStats() {
        winsA = winsB = draws = 0;
        totalTicks = 0;
        totalDamage = 0;
        matchId = 0;
        broadcast("Stats reset.");
    }

    public void statusTo(ServerPlayer player) {
        int total = winsA + winsB + draws;
        double winRate = total > 0 ? (double) winsA / total : 0.0;
        double avgLen = total > 0 ? (double) totalTicks / total : 0.0;
        double avgDmg = total > 0 ? totalDamage / total : 0.0;
        player.sendSystemMessage(Component.literal(String.format(Locale.US,
                "[pvprl] running=%s mode=%s matches=%d A_wins=%d B_wins=%d draws=%d A_win_rate=%.3f avg_len=%.1f avg_dmg(A)=%.2f last_reward_a=%.3f",
                running, mode, total, winsA, winsB, draws, winRate, avgLen, avgDmg, lastRewardA)));
        player.sendSystemMessage(Component.literal(String.format(Locale.US,
                "[pvprl] checkpoint=%s arena=(%.0f,%.0f,%.0f r=%.0f) A_alive=%s B_alive=%s",
                checkpointPath, arena.centerX(), arena.centerY(), arena.centerZ(), arena.halfSize(), a.isAlive(), b.isAlive())));
    }

    public void spawnFighters() {
        despawnFighters();
        Mob ma = ArenaManager.spawnFighter(level, arena, -3.0, 0.0, 90f, "RL-A");
        Mob mb = ArenaManager.spawnFighter(level, arena, 3.0, 0.0, -90f, "RL-B");
        a.setMob(ma);
        b.setMob(mb);
        matchTicks = 0;
        prevDist = distanceAB();
    }

    public void despawnFighters() {
        if (a.mob() != null) a.mob().discard();
        if (b.mob() != null) b.mob().discard();
    }

    public void tick() {
        if (!running) return;
        if (mode == OpponentMode.PLAYER_BOT) { tickPlayerBot(); return; }
        if (!a.isAlive() || !b.isAlive()) {
            endMatch();
            spawnFighters();
            return;
        }

        float[] obsA = a.observe(level, b, arena);
        float[] obsB = b.observe(level, a, arena);

        Action actA;
        Action actB;
        try {
            if ((mode == OpponentMode.BRIDGE) && bridge != null) {
                actA = bridge.act(obsA, true);
            } else if ((mode == OpponentMode.BRIDGE) && tcpBridge != null) {
                actA = tcpBridge.act(obsA, true);
            } else if (policy != null) {
                actA = policy.actGreedy(obsA);
            } else {
                actA = ScriptedPolicy.act(obsA, matchTicks);
            }
        } catch (Exception e) {
            actA = ScriptedPolicy.act(obsA, matchTicks);
        }

        if (mode == OpponentMode.SCRIPTED) {
            actB = ScriptedPolicy.act(obsB, matchTicks);
        } else {
            try {
                if (policy != null) actB = policy.actGreedy(obsB);
                else actB = ScriptedPolicy.act(obsB, matchTicks);
            } catch (Exception e) {
                actB = ScriptedPolicy.act(obsB, matchTicks);
            }
        }

        float hpABefore = a.mob().getHealth();
        float hpBBefore = b.mob().getHealth();
        float distBefore = distanceAB();

        a.applyAction(actA, level, b, arena);
        b.applyAction(actB, level, a, arena);

        float hpAAfter = a.isAlive() ? a.mob().getHealth() : 0f;
        float hpBAfter = b.isAlive() ? b.mob().getHealth() : 0f;
        float dmgDealtA = Math.max(0f, hpBBefore - hpBAfter);
        float dmgDealtB = Math.max(0f, hpABefore - hpAAfter);

        float rewardA = 0f;
        rewardA += dmgDealtA * Spec.REW_DAMAGE_DEALT;
        rewardA += dmgDealtB * Spec.REW_DAMAGE_TAKEN;
        rewardA += Spec.REW_TIME_PENALTY;
        float distAfter = distanceAB();
        float delta = distBefore - distAfter;
        rewardA += clamp(delta, -0.2f, 0.2f) * 0.02f;
        // facing shaping
        {
            double dx = (b.mob() != null ? b.mob().getX() : 0) - (a.mob() != null ? a.mob().getX() : 0);
            double dz = (b.mob() != null ? b.mob().getZ() : 0) - (a.mob() != null ? a.mob().getZ() : 0);
            double d = Math.sqrt(dx*dx+dz*dz);
            if (d > 1e-5 && a.mob() != null) {
                double yaw = Math.toRadians(a.mob().getYRot());
                double fx=Math.sin(yaw), fz=Math.cos(yaw);
                rewardA += (float)((dx/d)*fx + (dz/d)*fz) * 0.01f;
            }
        }
        lastRewardA = rewardA;

        matchTicks++;
        prevDist = distAfter;

        boolean done = !a.isAlive() || !b.isAlive() || matchTicks >= (int) Spec.MAX_TICKS;
        if (done) {
            if (b.isAlive() && !a.isAlive()) rewardA += Spec.REW_LOSE;
            else if (a.isAlive() && !b.isAlive()) rewardA += Spec.REW_WIN;
            else if (hpAAfter > hpBAfter) rewardA += Spec.REW_WIN * 0.25f;
            else if (hpBAfter > hpAAfter) rewardA += Spec.REW_LOSE * 0.25f;
        }

        // Online training step (local bridge or TCP serve)
        try {
            if (bridge != null) bridge.step(obsA, actA, rewardA, done);
            else if (tcpBridge != null) tcpBridge.step(obsA, actA, rewardA, done);
        } catch (Exception e) {
            broadcast("Bridge error: " + e.getMessage());
            try { if (bridge != null) bridge.close(); } catch (Exception ignored) {}
            try { if (tcpBridge != null) tcpBridge.close(); } catch (Exception ignored) {}
            bridge = null; tcpBridge = null;
        }

        if (done) {
            endMatch();
            spawnFighters();
        }
    }

    private void tickPlayerBot() {
        // Bot (A) fights nearest real player. This provides "learn from players" data.
        if (!a.isAlive()) { spawnBotOnly(); return; }
        ServerPlayer target = nearestPlayer();
        if (target == null) {
            // idle
            return;
        }
        // Represent player as opponent agent shell for observation/reward.
        b.setMob(target);
        float[] obsA = a.observe(level, b, arena);
        Action actA;
        try {
            if (tcpBridge != null) actA = tcpBridge.act(obsA, true);
            else if (bridge != null) actA = bridge.act(obsA, true);
            else if (policy != null) actA = policy.actGreedy(obsA);
            else actA = ScriptedPolicy.act(obsA, matchTicks);
        } catch (Exception e) { actA = ScriptedPolicy.act(obsA, matchTicks); }

        float hpABefore = a.mob().getHealth();
        float hpBBefore = target.getHealth();
        float distBefore = distanceAB();
        a.applyAction(actA, level, b, arena);

        float hpAAfter = a.isAlive() ? a.mob().getHealth() : 0f;
        float hpBAfter = target.isAlive() ? target.getHealth() : 0f;
        float dmgDealtA = Math.max(0f, hpBBefore - hpBAfter);
        float dmgDealtB = Math.max(0f, hpABefore - hpAAfter);
        float rewardA = dmgDealtA * Spec.REW_DAMAGE_DEALT + dmgDealtB * Spec.REW_DAMAGE_TAKEN + Spec.REW_TIME_PENALTY;
        float distAfter = distanceAB();
        float delta = distBefore - distAfter;
        rewardA += clamp(delta, -0.2f, 0.2f) * 0.02f;
        // facing
        double dx = target.getX() - a.mob().getX(); double dz = target.getZ() - a.mob().getZ(); double d=Math.sqrt(dx*dx+dz*dz);
        if (d>1e-5) { double yaw=Math.toRadians(a.mob().getYRot()); rewardA += (float)(((dx/d)*Math.sin(yaw) + (dz/d)*Math.cos(yaw)) * 0.01f); }
        lastRewardA = rewardA;
        matchTicks++;

        boolean done = !a.isAlive() || !target.isAlive() || matchTicks >= (int) Spec.MAX_TICKS;
        if (done) {
            if (!target.isAlive() && a.isAlive()) rewardA += Spec.REW_WIN;
            else if (!a.isAlive() && target.isAlive()) rewardA += Spec.REW_LOSE;
            else if (hpAAfter > hpBAfter) rewardA += Spec.REW_WIN * 0.25f;
            else if (hpBAfter > hpAAfter) rewardA += Spec.REW_LOSE * 0.25f;
        }

        try {
            if (tcpBridge != null) tcpBridge.step(obsA, actA, rewardA, done);
            else if (bridge != null) bridge.step(obsA, actA, rewardA, done);
        } catch (Exception e) {
            broadcast("Training server error: " + e.getMessage());
            try { if (tcpBridge != null) tcpBridge.close(); } catch (Exception ignored) {}
            try { if (bridge != null) bridge.close(); } catch (Exception ignored) {}
            tcpBridge = null; bridge = null;
        }

        if (done) {
            endMatch();
            spawnBotOnly();
            // respawn player target health for next round if dead (local training convenience)
            if (!target.isAlive()) {
                // do not force respawn; player can respawn naturally
            }
        }
    }

    private ServerPlayer nearestPlayer() {
        ServerPlayer best = null;
        double bestD = Double.MAX_VALUE;
        for (ServerPlayer p : level.players()) {
            if (p.isSpectator() || !p.isAlive()) continue;
            double d = p.distanceToSqr(arena.centerX(), arena.centerY(), arena.centerZ());
            if (d < bestD) { bestD = d; best = p; }
        }
        return best;
    }

    public void spawnBotOnly() {
        if (a.mob() != null) a.mob().discard();
        Mob ma = ArenaManager.spawnFighter(level, arena, 0.0, 0.0, 0f, "RL-BOT");
        a.setMob(ma);
        b.setMob(null);
        matchTicks = 0;
        prevDist = 0f;
    }

    private void endMatch() {
        if (a.mob() == null && b.mob() == null) return;
        int winner = 0;
        float hpA = a.isAlive() ? a.mob().getHealth() : 0f;
        float hpB = b.isAlive() ? b.mob().getHealth() : 0f;
        if (hpA > 0f && hpB <= 0f) { winner = 1; winsA++; }
        else if (hpB > 0f && hpA <= 0f) { winner = 2; winsB++; }
        else if (hpA > hpB) { winner = 1; winsA++; }
        else if (hpB > hpA) { winner = 2; winsB++; }
        else { draws++; }

        matchId++;
        totalTicks += matchTicks;
        totalDamage += a.cumulativeDamageDealt();

        try {
            logger.logMatch(matchId, mode.name().toLowerCase(Locale.ROOT), winner, matchTicks,
                    a.cumulativeDamageDealt(), a.cumulativeDamageTaken(),
                    (b.mob()!=null?b.cumulativeDamageDealt():0f), (b.mob()!=null?b.cumulativeDamageTaken():0f));
        } catch (IOException e) {
            System.err.println("[pvprl] Failed to log match: " + e.getMessage());
        }

        float bDmg = b.mob() != null ? b.cumulativeDamageDealt() : 0f;
        broadcast(String.format(Locale.US,
                "Match %d ended. winner=%s ticks=%d A_hp=%.1f B_hp=%.1f A_dmg=%.1f B_dmg=%.1f",
                matchId, winner == 1 ? "A" : winner == 2 ? "B" : "draw", matchTicks, hpA, hpB,
                a.cumulativeDamageDealt(), bDmg));

        matchTicks = 0;
    }

    private float distanceAB() {
        if (a.mob() == null || b.mob() == null) return 0f;
        double dx = a.mob().getX() - b.mob().getX();
        double dz = a.mob().getZ() - b.mob().getZ();
        return (float) Math.sqrt(dx * dx + dz * dz);
    }

    private static float clamp(float v, float lo, float hi) { return Math.max(lo, Math.min(hi, v)); }

    private void broadcast(String msg) {
        Component c = Component.literal("[pvprl] " + msg);
        for (ServerPlayer p : server.getPlayerList().getPlayers()) {
            p.sendSystemMessage(c);
        }
        System.out.println("[pvprl] " + msg);
    }
}
