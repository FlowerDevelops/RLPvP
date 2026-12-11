package com.pvprl;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.StringArgumentType;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

public final class PvpRlMod implements ModInitializer {
    public static final String MOD_ID = "pvprl";

    private static PvpSession session;

    @Override
    public void onInitialize() {
        CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) -> registerCommands(dispatcher));

        ServerTickEvents.END_SERVER_TICK.register(server -> {
            if (session != null && session.isRunning()) {
                session.tick();
            }
        });

        System.out.println("[pvprl] PVP RL mod initialized. Use /pvprl start|stop|stats|reset");
    }

    private static void registerCommands(CommandDispatcher<CommandSourceStack> dispatcher) {
        dispatcher.register(Commands.literal("pvprl")
                .requires(src -> {
                    MinecraftServer server = src.getServer();
                    return server == null || server.isSingleplayer() || Commands.LEVEL_GAMEMASTERS.check(src.permissions());
                })
                .then(Commands.literal("start")
                        .executes(ctx -> start(ctx.getSource(), "self"))
                        .then(Commands.argument("mode", StringArgumentType.word())
                                .executes(ctx -> start(ctx.getSource(), StringArgumentType.getString(ctx, "mode")))))
                .then(Commands.literal("stop")
                        .executes(ctx -> stop(ctx.getSource())))
                .then(Commands.literal("stats")
                        .executes(ctx -> stats(ctx.getSource())))
                .then(Commands.literal("reset")
                        .executes(ctx -> reset(ctx.getSource())))
                .then(Commands.literal("load")
                        .then(Commands.argument("path", StringArgumentType.greedyString())
                                .executes(ctx -> load(ctx.getSource(), StringArgumentType.getString(ctx, "path")))))
                .then(Commands.literal("connect")
                        .then(Commands.argument("host", StringArgumentType.word())
                                .then(Commands.argument("port", StringArgumentType.word())
                                        .executes(ctx -> connect(ctx.getSource(),
                                                StringArgumentType.getString(ctx, "host"),
                                                Integer.parseInt(StringArgumentType.getString(ctx, "port")))))))
        );
    }

    private static int start(CommandSourceStack src, String modeStr) {
        ServerPlayer player;
        try {
            player = src.getPlayerOrException();
        } catch (Exception e) {
            src.sendFailure(Component.literal("[pvprl] Must be run by a player."));
            return 0;
        }
        ServerLevel level = src.getLevel();
        MinecraftServer server = src.getServer();

        if (session != null && session.isRunning()) {
            src.sendFailure(Component.literal("[pvprl] Session already running. Use /pvprl stop first."));
            return 0;
        }

        Path gameDir = FabricLoader.getInstance().getGameDir();
        Path runDir = gameDir.resolve("pvprl");
        Path checkpointDir = runDir.resolve("checkpoints");
        try {
            Files.createDirectories(checkpointDir);
        } catch (IOException e) {
            src.sendFailure(Component.literal("[pvprl] Could not create run dir: " + e.getMessage()));
            return 0;
        }
        Path defaultCheckpoint = checkpointDir.resolve("actor_latest.bin");

        ArenaManager.ArenaBounds arena = ArenaManager.setupArena(level, player);
        session = new PvpSession(server, level, arena, defaultCheckpoint);

        String ms = modeStr.toLowerCase();
        PvpSession.OpponentMode mode = switch (ms) {
            case "scripted" -> PvpSession.OpponentMode.SCRIPTED;
            case "bridge" -> PvpSession.OpponentMode.BRIDGE;
            case "player", "pvp", "players" -> PvpSession.OpponentMode.PLAYER_BOT;
            default -> PvpSession.OpponentMode.SELF_PLAY;
        };
        session.setMode(mode);

        // Try to load policy for in-mod inference
        if (Files.exists(defaultCheckpoint)) {
            try {
                MlpPolicy policy = MlpPolicy.load(defaultCheckpoint);
                session.setPolicy(policy);
                src.sendSuccess(() -> Component.literal("[pvprl] Loaded policy: " + defaultCheckpoint), false);
            } catch (Exception e) {
                src.sendFailure(Component.literal("[pvprl] Could not load policy (" + e.getMessage() + "). Falling back to scripted."));
                session.setMode(PvpSession.OpponentMode.SCRIPTED);
            }
        } else {
            src.sendSuccess(() -> Component.literal("[pvprl] No checkpoint found at " + defaultCheckpoint + ". Using scripted policy. Train with the C trainer first or use /pvprl load <path>."), false);
            if (mode != PvpSession.OpponentMode.BRIDGE) session.setMode(PvpSession.OpponentMode.SCRIPTED);
        }

        // Bridge mode: start trainer process if available
        if (session.mode() == PvpSession.OpponentMode.BRIDGE) {
            Path trainerBin = findTrainerBinary(gameDir);
            if (trainerBin == null) {
                src.sendFailure(Component.literal("[pvprl] Bridge mode requested but trainer binary not found. Build trainer/ and place pvprl_trainer in PATH or ./trainer/build/. Falling back to scripted."));
                session.setMode(PvpSession.OpponentMode.SCRIPTED);
            } else {
                try {
                    TrainerBridge bridge = new TrainerBridge(trainerBin, defaultCheckpoint, defaultCheckpoint, true);
                    session.setBridge(bridge);
                    src.sendSuccess(() -> Component.literal("[pvprl] Bridge started: " + trainerBin), false);
                } catch (Exception e) {
                    src.sendFailure(Component.literal("[pvprl] Failed to start bridge: " + e.getMessage()));
                    session.setMode(session.policy() != null ? PvpSession.OpponentMode.SELF_PLAY : PvpSession.OpponentMode.SCRIPTED);
                }
            }
        }

        session.start(player);
        src.sendSuccess(() -> Component.literal("[pvprl] Running. mode=" + session.mode()), false);
        return 1;
    }

    private static Path findTrainerBinary(Path gameDir) {
        // Look in common locations relative to game dir / project
        Path[] candidates = new Path[] {
                gameDir.resolve("pvprl").resolve("pvprl_trainer"),
                gameDir.resolve("trainer").resolve("build").resolve("pvprl_trainer"),
                gameDir.resolve("../trainer/build/pvprl_trainer"),
                Path.of("pvprl_trainer")
        };
        for (Path c : candidates) {
            if (Files.isRegularFile(c) && Files.isExecutable(c)) return c.normalize();
        }
        // try PATH
        String pathEnv = System.getenv("PATH");
        if (pathEnv != null) {
            for (String part : pathEnv.split(":")) {
                Path p = Path.of(part, "pvprl_trainer");
                if (Files.isRegularFile(p) && Files.isExecutable(p)) return p;
            }
        }
        return null;
    }

    private static int stop(CommandSourceStack src) {
        if (session == null || !session.isRunning()) {
            src.sendFailure(Component.literal("[pvprl] No session running."));
            return 0;
        }
        session.stop("command");
        src.sendSuccess(() -> Component.literal("[pvprl] Stopped."), false);
        return 1;
    }

    private static int stats(CommandSourceStack src) {
        if (session == null) {
            src.sendFailure(Component.literal("[pvprl] No session. Use /pvprl start."));
            return 0;
        }
        try {
            ServerPlayer player = src.getPlayerOrException();
            session.statusTo(player);
        } catch (Exception e) {
            src.sendSuccess(() -> Component.literal("[pvprl] (no player context)"), false);
        }
        return 1;
    }

    private static int reset(CommandSourceStack src) {
        if (session == null) {
            src.sendFailure(Component.literal("[pvprl] No session."));
            return 0;
        }
        session.resetStats();
        src.sendSuccess(() -> Component.literal("[pvprl] Stats reset."), false);
        return 1;
    }

    private static int connect(CommandSourceStack src, String host, int port) {
        if (session == null) {
            src.sendFailure(Component.literal("[pvprl] Start a session first (/pvprl start player)."));
            return 0;
        }
        try {
            TcpTrainerBridge b = new TcpTrainerBridge(host, port, 3000);
            session.setTcpBridge(b);
            src.sendSuccess(() -> Component.literal("[pvprl] Connected to trainer server " + host + ":" + port + " (online training enabled)"), false);
            return 1;
        } catch (Exception e) {
            src.sendFailure(Component.literal("[pvprl] Connect failed: " + e.getMessage()));
            return 0;
        }
    }

    private static int load(CommandSourceStack src, String pathStr) {
        Path p = Path.of(pathStr);
        if (!p.isAbsolute()) {
            p = FabricLoader.getInstance().getGameDir().resolve(p);
        }
        final Path resolved = p;
        if (!Files.exists(resolved)) {
            src.sendFailure(Component.literal("[pvprl] Checkpoint not found: " + resolved));
            return 0;
        }
        try {
            MlpPolicy policy = MlpPolicy.load(resolved);
            if (session == null) {
                src.sendFailure(Component.literal("[pvprl] Start a session first (/pvprl start), then load."));
                return 0;
            }
            session.setPolicy(policy);
            session.setMode(PvpSession.OpponentMode.SELF_PLAY);
            src.sendSuccess(() -> Component.literal("[pvprl] Loaded policy: " + resolved), false);
            return 1;
        } catch (Exception e) {
            src.sendFailure(Component.literal("[pvprl] Failed to load policy: " + e.getMessage()));
            return 0;
        }
    }
}
