package com.pvprl;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.ClientCommands;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.minecraft.network.chat.Component;

public final class PvpRlClientMod implements ClientModInitializer {
    public static final PlayerController CONTROLLER = new PlayerController();

    @Override
    public void onInitializeClient() {
        // START of each client tick (20/s at normal game speed): policy inputs are
        // set on the real key mappings before vanilla reads them this same tick.
        ClientTickEvents.START_CLIENT_TICK.register(client -> CONTROLLER.tick(client));

        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(ClientCommands.literal("pvprlplay")
                    .then(ClientCommands.literal("start")
                            .executes(ctx -> {
                                String msg = CONTROLLER.start();
                                ctx.getSource().sendFeedback(Component.literal(msg));
                                return 1;
                            }))
                    .then(ClientCommands.literal("stop")
                            .executes(ctx -> {
                                CONTROLLER.stop();
                                ctx.getSource().sendFeedback(Component.literal("[pvprl] Player control stopped."));
                                return 1;
                            }))
                    .then(ClientCommands.literal("status")
                            .executes(ctx -> {
                                ctx.getSource().sendFeedback(Component.literal(CONTROLLER.status()));
                                return 1;
                            }))
                    .then(ClientCommands.literal("load")
                            .then(ClientCommands.argument("path", com.mojang.brigadier.arguments.StringArgumentType.greedyString())
                                    .executes(ctx -> {
                                        String path = com.mojang.brigadier.arguments.StringArgumentType.getString(ctx, "path");
                                        String msg = CONTROLLER.load(path);
                                        ctx.getSource().sendFeedback(Component.literal(msg));
                                        return 1;
                                    })))
            );
        });

        System.out.println("[pvprl] Client player-controller initialized (/pvprlplay start|stop|status|load).");
    }
}
