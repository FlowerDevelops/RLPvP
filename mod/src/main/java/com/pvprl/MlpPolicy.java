package com.pvprl;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

/**
 * Java-side inference for the C trainer's actor network.
 *
 * Binary format (little-endian), matching trainer/src/net.h Actor struct:
 *   uint32 magic = 0x5056524C ('PVRL')
 *   uint32 version = 1
 *   float[H1][OBS_DIM] w1
 *   float[H1] b1
 *   float[H2][H1] w2
 *   float[H2] b2
 *   float[3][H2] wm, float[3] bm
 *   float[3][H2] ws, float[3] bs
 *   float[9][H2] wt, float[9] bt   (quantized yaw bins -36,-18,-9,-3,0,3,9,18,36 deg/tick)
 * Legacy 5-bin checkpoints (-18,-6,0,6,18) are migrated on load: each new
 * turn row takes the nearest old row (see migrateTurnHead), matching the C loader.
 *   float[2][H2] wj, float[2] bj
 *   float[2][H2] wsp, float[2] bsp
 *   float[2][H2] wa, float[2] ba
 *
 * This is a raw struct dump from the C side; it is portable across runs on the
 * same platform (linux x86_64, same compiler). The mod and trainer are intended
 * to run on the same machine.
 */
public final class MlpPolicy {
    public static final int H1 = 64;
    public static final int H2 = 64;

    private static final int MAGIC = 0x5056524C;
    private static final int VERSION = 1;

    public final float[][] w1 = new float[H1][Spec.OBS_DIM];
    public final float[] b1 = new float[H1];
    public final float[][] w2 = new float[H2][H1];
    public final float[] b2 = new float[H2];
    public final float[][] wm = new float[3][H2];
    public final float[] bm = new float[3];
    public final float[][] ws = new float[3][H2];
    public final float[] bs = new float[3];
    public final float[][] wt = new float[Spec.HEAD_SIZES[2]][H2];
    public final float[] bt = new float[Spec.HEAD_SIZES[2]];
    public final float[][] wj = new float[2][H2];
    public final float[] bj = new float[2];
    public final float[][] wsp = new float[2][H2];
    public final float[] bsp = new float[2];
    public final float[][] wa = new float[2][H2];
    public final float[] ba = new float[2];

    private final Random rng = new Random();

    public static MlpPolicy load(Path path) throws IOException {
        byte[] bytes = Files.readAllBytes(path);
        ByteBuffer bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        int magic = bb.getInt();
        int ver = bb.getInt();
        if (magic != MAGIC || ver != VERSION) {
            throw new IOException("Bad actor file (magic/ver): " + Integer.toHexString(magic) + " v" + ver);
        }
        int expectedFloats = (H1*Spec.OBS_DIM) + H1 + (H2*H1) + H2
                + (3*H2) + 3 + (3*H2) + 3 + (Spec.HEAD_SIZES[2]*H2) + Spec.HEAD_SIZES[2]
                + (2*H2) + 2 + (2*H2) + 2 + (2*H2) + 2;
        int expectedBytes = 8 + expectedFloats * 4;
        int oldTurnN = 5; // legacy 5-bin turn head
        int oldBytes = expectedBytes - ((Spec.HEAD_SIZES[2] - oldTurnN) * H2 + (Spec.HEAD_SIZES[2] - oldTurnN)) * 4;
        boolean oldFormat;
        if (bytes.length == expectedBytes) oldFormat = false;
        else if (bytes.length == oldBytes) oldFormat = true;
        else {
            throw new IOException("Actor file size mismatch (unknown checkpoint format). expected=" + expectedBytes + " (or legacy " + oldBytes + ") got=" + bytes.length + " path=" + path);
        }
        MlpPolicy p = new MlpPolicy();
        readMat(bb, p.w1, H1, Spec.OBS_DIM);
        readVec(bb, p.b1, H1);
        readMat(bb, p.w2, H2, H1);
        readVec(bb, p.b2, H2);
        readMat(bb, p.wm, 3, H2); readVec(bb, p.bm, 3);
        readMat(bb, p.ws, 3, H2); readVec(bb, p.bs, 3);
        if (!oldFormat) {
            readMat(bb, p.wt, Spec.HEAD_SIZES[2], H2); readVec(bb, p.bt, Spec.HEAD_SIZES[2]);
        } else {
            float[][] oldWt = new float[oldTurnN][H2];
            float[] oldBt = new float[oldTurnN];
            readMat(bb, oldWt, oldTurnN, H2); readVec(bb, oldBt, oldTurnN);
            migrateTurnHead(oldWt, oldBt, p.wt, p.bt);
        }
        readMat(bb, p.wj, 2, H2); readVec(bb, p.bj, 2);
        readMat(bb, p.wsp, 2, H2); readVec(bb, p.bsp, 2);
        readMat(bb, p.wa, 2, H2); readVec(bb, p.ba, 2);
        return p;
    }

    /** Map legacy 5-bin turn rows (-18,-6,0,6,18) into the 9-bin head
     *  (-36,-18,-9,-3,0,3,9,18,36): each new row takes the nearest old row.
     *  Mirrors the C loader in trainer/src/net.c. */
    private static void migrateTurnHead(float[][] oldWt, float[] oldBt, float[][] newWt, float[] newBt) {
        int[] fromOld = {0, 0, 1, 1, 2, 3, 3, 4, 4};
        for (int i = 0; i < newWt.length; i++) {
            int src = i < fromOld.length ? fromOld[i] : oldWt.length - 1;
            if (src < 0) src = 0;
            if (src >= oldWt.length) src = oldWt.length - 1;
            System.arraycopy(oldWt[src], 0, newWt[i], 0, H2);
            newBt[i] = oldBt[src];
        }
    }

    private static void readMat(ByteBuffer bb, float[][] m, int rows, int cols) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                m[i][j] = bb.getFloat();
            }
        }
    }
    private static void readVec(ByteBuffer bb, float[] v, int n) {
        for (int i = 0; i < n; i++) v[i] = bb.getFloat();
    }

    public Action actGreedy(float[] obs) {
        float[] h1 = new float[H1];
        float[] h2 = new float[H2];
        forwardTrunk(obs, h1, h2);
        int move = argmax(logits(h2, wm, bm, 3));
        int strafe = argmax(logits(h2, ws, bs, 3));
        int turn = argmax(logits(h2, wt, bt, Spec.HEAD_SIZES[2]));
        int jump = argmax(logits(h2, wj, bj, 2));
        int sprint = argmax(logits(h2, wsp, bsp, 2));
        int attack = argmax(logits(h2, wa, ba, 2));
        return new Action(move, strafe, turn, jump, sprint, attack);
    }

    public Action actSample(float[] obs) {
        float[] h1 = new float[H1];
        float[] h2 = new float[H2];
        forwardTrunk(obs, h1, h2);
        int move = sample(softmax(logits(h2, wm, bm, 3)));
        int strafe = sample(softmax(logits(h2, ws, bs, 3)));
        int turn = sample(softmax(logits(h2, wt, bt, Spec.HEAD_SIZES[2])));
        int jump = sample(softmax(logits(h2, wj, bj, 2)));
        int sprint = sample(softmax(logits(h2, wsp, bsp, 2)));
        int attack = sample(softmax(logits(h2, wa, ba, 2)));
        return new Action(move, strafe, turn, jump, sprint, attack);
    }

    private void forwardTrunk(float[] obs, float[] h1, float[] h2) {
        for (int i = 0; i < H1; i++) {
            float s = b1[i];
            float[] w = w1[i];
            for (int j = 0; j < Spec.OBS_DIM; j++) s += w[j] * obs[j];
            h1[i] = Math.max(0f, s);
        }
        for (int i = 0; i < H2; i++) {
            float s = b2[i];
            float[] w = w2[i];
            for (int j = 0; j < H1; j++) s += w[j] * h1[j];
            h2[i] = Math.max(0f, s);
        }
    }

    private static float[] logits(float[] h2, float[][] w, float[] b, int n) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            float s = b[i];
            float[] row = w[i];
            for (int j = 0; j < H2; j++) s += row[j] * h2[j];
            out[i] = s;
        }
        return out;
    }

    private static float[] softmax(float[] logits) {
        float m = logits[0];
        for (int i = 1; i < logits.length; i++) if (logits[i] > m) m = logits[i];
        float sum = 0f;
        float[] p = new float[logits.length];
        for (int i = 0; i < logits.length; i++) { p[i] = (float) Math.exp(logits[i] - m); sum += p[i]; }
        if (sum <= 0f) { float inv = 1f / logits.length; for (int i=0;i<p.length;i++) p[i]=inv; return p; }
        for (int i = 0; i < p.length; i++) p[i] /= sum;
        return p;
    }

    private static int argmax(float[] v) {
        int b = 0; for (int i = 1; i < v.length; i++) if (v[i] > v[b]) b = i; return b;
    }

    private int sample(float[] p) {
        float r = rng.nextFloat();
        float cum = 0f;
        for (int i = 0; i < p.length; i++) { cum += p[i]; if (r <= cum) return i; }
        return p.length - 1;
    }
}
