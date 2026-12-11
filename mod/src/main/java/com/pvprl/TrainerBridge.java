package com.pvprl;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Locale;
import java.util.concurrent.TimeUnit;

/**
 * Spawns the C trainer in `bridge` mode and communicates via stdin/stdout lines.
 *
 * Protocol:
 *   -> ACT <18 floats>
 *   <- A <6 ints>
 *   -> ACTSAMPLE <18 floats>
 *   <- A <6 ints>
 *   -> STEP <18 floats> <6 ints action> <reward> <done>
 *   <- OK ... / OK UPDATE ...
 *   -> SAVE / LOAD / CLOSE
 */
public final class TrainerBridge implements Closeable {
    private final Process process;
    private final BufferedWriter in;
    private final BufferedReader out;
    private final BufferedReader err;
    private final Thread errDrainer;

    public TrainerBridge(Path trainerBinary, Path checkpointPath, Path savePath, boolean onlineTrain) throws IOException {
        ProcessBuilder pb = new ProcessBuilder(
                trainerBinary.toAbsolutePath().toString(),
                "bridge",
                "--checkpoint", checkpointPath.toAbsolutePath().toString(),
                "--save", savePath.toAbsolutePath().toString(),
                onlineTrain ? "--online-train" : "--online-train-off"
        );
        // Note: our C bridge treats presence of --online-train as on; absence as off.
        // So for off, don't pass the flag.
        if (!onlineTrain) {
            pb = new ProcessBuilder(
                    trainerBinary.toAbsolutePath().toString(),
                    "bridge",
                    "--checkpoint", checkpointPath.toAbsolutePath().toString(),
                    "--save", savePath.toAbsolutePath().toString()
            );
        }
        pb.redirectErrorStream(false);
        pb.directory(trainerBinary.getParent() != null ? trainerBinary.getParent().toFile() : new File("."));
        this.process = pb.start();
        this.in = new BufferedWriter(new OutputStreamWriter(process.getOutputStream(), StandardCharsets.UTF_8));
        this.out = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));
        this.err = new BufferedReader(new InputStreamReader(process.getErrorStream(), StandardCharsets.UTF_8));
        this.errDrainer = new Thread(() -> {
            try {
                String line;
                while ((line = err.readLine()) != null) {
                    System.out.println("[pvprl-trainer] " + line);
                }
            } catch (IOException ignored) {}
        }, "pvprl-trainer-stderr");
        this.errDrainer.setDaemon(true);
        this.errDrainer.start();

        String ready = out.readLine();
        if (ready == null || !ready.startsWith("READY")) {
            close();
            throw new IOException("Trainer bridge did not become ready, got: " + ready);
        }
    }

    public synchronized Action act(float[] obs, boolean sample) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append(sample ? "ACTSAMPLE " : "ACT ");
        for (int i = 0; i < obs.length; i++) {
            if (i > 0) sb.append(' ');
            sb.append(String.format(Locale.US, "%.6f", obs[i]));
        }
        sb.append('\n');
        in.write(sb.toString());
        in.flush();
        String line = out.readLine();
        if (line == null) throw new IOException("Trainer bridge closed");
        if (!line.startsWith("A ")) throw new IOException("Unexpected bridge response: " + line);
        String[] parts = line.trim().split("\\s+");
        int[] a = new int[6];
        for (int i = 0; i < 6 && i + 1 < parts.length; i++) {
            a[i] = Integer.parseInt(parts[i + 1]);
        }
        return Action.fromArray(a);
    }

    public synchronized String step(float[] obs, Action action, float reward, boolean done) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("STEP ");
        for (int i = 0; i < obs.length; i++) {
            sb.append(String.format(Locale.US, "%.6f", obs[i]));
            sb.append(' ');
        }
        int[] a = action.toArray();
        for (int i = 0; i < a.length; i++) {
            sb.append(a[i]).append(' ');
        }
        sb.append(String.format(Locale.US, "%.6f", reward)).append(' ');
        sb.append(done ? "1" : "0").append('\n');
        in.write(sb.toString());
        in.flush();
        String line = out.readLine();
        if (line == null) throw new IOException("Trainer bridge closed");
        return line;
    }

    public synchronized String save() throws IOException {
        in.write("SAVE\n");
        in.flush();
        return out.readLine();
    }

    @Override
    public synchronized void close() {
        try {
            if (in != null) {
                try { in.write("CLOSE\n"); in.flush(); } catch (IOException ignored) {}
            }
        } finally {
            try { if (in != null) in.close(); } catch (IOException ignored) {}
            try { if (out != null) out.close(); } catch (IOException ignored) {}
            try { if (err != null) err.close(); } catch (IOException ignored) {}
            if (process != null) {
                try {
                    if (!process.waitFor(2, TimeUnit.SECONDS)) {
                        process.destroyForcibly();
                    }
                } catch (InterruptedException e) {
                    process.destroyForcibly();
                    Thread.currentThread().interrupt();
                }
            }
        }
    }
}
