package com.pvprl;

import java.io.*;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/**
 * TCP client for `pvprl_trainer serve --port ...`.
 * Same line protocol as TrainerBridge.
 */
public final class TcpTrainerBridge implements Closeable {
    private final Socket socket;
    private final BufferedWriter in;
    private final BufferedReader out;

    public TcpTrainerBridge(String host, int port, int timeoutMs) throws IOException {
        this.socket = new Socket();
        this.socket.connect(new InetSocketAddress(host, port), timeoutMs);
        this.socket.setTcpNoDelay(true);
        this.in = new BufferedWriter(new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8));
        this.out = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));
        String ready = out.readLine();
        if (ready == null || !ready.startsWith("READY")) {
            close();
            throw new IOException("Trainer server did not become ready, got: " + ready);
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
        if (line == null) throw new IOException("Trainer server closed");
        if (!line.startsWith("A ")) throw new IOException("Unexpected response: " + line);
        String[] parts = line.trim().split("\\s+");
        int[] a = new int[6];
        for (int i = 0; i < 6 && i + 1 < parts.length; i++) a[i] = Integer.parseInt(parts[i + 1]);
        return Action.fromArray(a);
    }

    public synchronized String step(float[] obs, Action action, float reward, boolean done) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("STEP ");
        for (int i = 0; i < obs.length; i++) {
            sb.append(String.format(Locale.US, "%.6f", obs[i])).append(' ');
        }
        int[] a = action.toArray();
        for (int v : a) sb.append(v).append(' ');
        sb.append(String.format(Locale.US, "%.6f", reward)).append(' ');
        sb.append(done ? "1" : "0").append('\n');
        in.write(sb.toString());
        in.flush();
        String line = out.readLine();
        if (line == null) throw new IOException("Trainer server closed");
        return line;
    }

    public synchronized String save() throws IOException {
        in.write("SAVE\n"); in.flush();
        return out.readLine();
    }

    @Override
    public synchronized void close() {
        try { try { in.write("CLOSE\n"); in.flush(); } catch (Exception ignored) {} } finally {
            try { in.close(); } catch (Exception ignored) {}
            try { out.close(); } catch (Exception ignored) {}
            try { socket.close(); } catch (Exception ignored) {}
        }
    }
}
