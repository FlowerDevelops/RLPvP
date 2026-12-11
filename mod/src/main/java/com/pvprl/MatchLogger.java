package com.pvprl;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.Locale;

public final class MatchLogger {
    private final Path csvPath;

    public MatchLogger(Path csvPath) {
        this.csvPath = csvPath;
    }

    public synchronized void logMatch(int matchId, String opponentType, int winner, int ticks,
                                      float aDamageDealt, float aDamageTaken, float bDamageDealt, float bDamageTaken) throws IOException {
        Files.createDirectories(csvPath.getParent());
        boolean exists = Files.exists(csvPath);
        StringBuilder sb = new StringBuilder();
        if (!exists) {
            sb.append("time,match_id,opponent_type,winner,ticks,a_damage_dealt,a_damage_taken,b_damage_dealt,b_damage_taken\n");
        }
        sb.append(String.format(Locale.US, "%s,%d,%s,%d,%d,%.2f,%.2f,%.2f,%.2f%n",
                Instant.now().toString(), matchId, opponentType, winner, ticks,
                aDamageDealt, aDamageTaken, bDamageDealt, bDamageTaken));
        Files.writeString(csvPath, sb.toString(),
                StandardOpenOption.CREATE, StandardOpenOption.APPEND);
    }
}
