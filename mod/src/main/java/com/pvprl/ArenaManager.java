package com.pvprl;

import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntityTypes;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.monster.zombie.Zombie;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.block.Blocks;

import java.util.Set;

public final class ArenaManager {
    public record ArenaBounds(double centerX, double centerY, double centerZ, double halfSize) {
        public boolean contains(double x, double z) {
            return Math.abs(x - centerX) <= halfSize && Math.abs(z - centerZ) <= halfSize;
        }
    }

    private ArenaManager() {}

    public static ArenaBounds setupArena(ServerLevel level, ServerPlayer player) {
        BlockPos base = player.blockPosition();
        int y = base.getY();
        double cx = base.getX() + 0.5;
        double cz = base.getZ() + 0.5;
        double half = Spec.ARENA_HALF_SIZE;

        // Flat enclosed arena: floor + walls, clear interior.
        int min = (int) Math.floor(-half - 2);
        int max = (int) Math.ceil(half + 2);
        for (int dx = min; dx <= max; dx++) {
            for (int dz = min; dz <= max; dz++) {
                BlockPos floor = BlockPos.containing(cx + dx, y - 1, cz + dz);
                level.setBlock(floor, Blocks.SMOOTH_STONE.defaultBlockState(), 3);
                for (int dy = 0; dy <= 4; dy++) {
                    BlockPos p = BlockPos.containing(cx + dx, y + dy, cz + dz);
                    boolean wall = Math.abs(dx) >= (int) half + 1 || Math.abs(dz) >= (int) half + 1;
                    if (wall) {
                        if (dy == 0 || dy == 1 || dy == 2) {
                            level.setBlock(p, Blocks.IRON_BARS.defaultBlockState(), 3);
                        } else {
                            level.setBlock(p, Blocks.AIR.defaultBlockState(), 3);
                        }
                    } else {
                        level.setBlock(p, Blocks.AIR.defaultBlockState(), 3);
                    }
                }
            }
        }

        // Place player safely to the side (spectator-like position)
        player.teleportTo(level, cx, y, cz + half + 4, Set.of(), 180f, 15f, false);
        player.sendSystemMessage(Component.literal("[pvprl] Arena built at " + (int) cx + " " + y + " " + (int) cz + " (half-size " + (int) half + ")."));

        return new ArenaBounds(cx, y, cz, half);
    }

    /** @param yaw internal sim yaw (fx=sin(yaw), fz=cos(yaw)); converted to MC yaw (-yaw) here. */
    public static Zombie spawnFighter(ServerLevel level, ArenaBounds arena, double xOff, double zOff, float yaw, String name) {
        // Husk: Zombie subclass that does NOT burn in daylight (not in BURN_IN_DAYLIGHT tag).
        Zombie z = EntityTypes.HUSK.create(level, EntitySpawnReason.COMMAND);
        if (z == null) return null;
        float mcYaw = -yaw; // MC facing dir is (-sin(mcYaw), cos(mcYaw)); negate to match internal (sin,cos)
        z.setPos(arena.centerX() + xOff, arena.centerY(), arena.centerZ() + zOff);
        z.setYRot(mcYaw);
        z.setYHeadRot(mcYaw);
        z.setYBodyRot(mcYaw);
        z.setNoAi(true);
        z.setPersistenceRequired();
        z.setCustomName(Component.literal(name));
        z.setCustomNameVisible(true);
        if (z.getAttribute(Attributes.MAX_HEALTH) != null) {
            z.getAttribute(Attributes.MAX_HEALTH).setBaseValue(Spec.MAX_HEALTH);
        }
        z.setHealth(Spec.MAX_HEALTH);
        z.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.IRON_SWORD));
        z.setItemSlot(EquipmentSlot.HEAD, ItemStack.EMPTY);
        z.setItemSlot(EquipmentSlot.CHEST, ItemStack.EMPTY);
        z.setItemSlot(EquipmentSlot.LEGS, ItemStack.EMPTY);
        z.setItemSlot(EquipmentSlot.FEET, ItemStack.EMPTY);
        z.setDropChance(EquipmentSlot.MAINHAND, 0.0f);
        level.addFreshEntity(z);
        return z;
    }
}
