import java.io.*;
import java.math.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.stream.*;

/** Independent recursion for the certificate cells D_t(1,j), 1 <= t <= T, |j| <= T-t (Supplementary Lemma 19.4).
 *
 *  Every cell is mantissa * 2^exponent (double mantissa, int exponent), so rounding errors are about 1e-16 relative at
 *  any magnitude and nothing can underflow.  Only the diamond |i-1| + |j| <= T-t, the cells that can reach row 1, is
 *  computed.  Starting values use powers from 45-digit decimal arithmetic.
 *  Optionally the log-domain algorithm of gpu_search_log.py is run alongside and compared cell by cell on row 1.
 *
 *  usage: java -Xmx1200m Check18ExponentReference.java <in.csv> <out.csv> <threads> [rowdump.csv]
 *  in.csv lines: id,T,p,q,e,withLog   (withLog 0/1)     rowdump: every row-1 cell "id,t,j,rel" (rel empty if zero)
 */
public class Check18ExponentReference {
    static final int NONE = Integer.MIN_VALUE / 4;
    static final double[] P2 = new double[1075];
    static { for (int s = 0; s < P2.length; s++) P2[s] = Math.scalb(1.0, -s); }
    static double sh(int d) { return d < P2.length ? P2[d] : 0.0; }          // 2^-d
    static final double NEG = Double.NEGATIVE_INFINITY, LN2 = Math.log(2);

    static void powers(BigDecimal base, int m, double[] man, int[] ex) {     // base^k = man * 2^ex, k = -m..m
        MathContext mc = new MathContext(45);
        BigDecimal two = BigDecimal.valueOf(2), inv = BigDecimal.ONE.divide(base, mc);
        BigDecimal up = BigDecimal.ONE, dn = BigDecimal.ONE;
        for (int k = 0; k <= m; k++) {
            for (int s = 0; s < 2; s++) {
                BigDecimal v = s == 0 ? up : dn;
                int n = (int) Math.floor((v.precision() - v.scale()) * 3.321928094887362);
                double d = (n >= 0 ? v.divide(two.pow(n, mc), mc) : v.multiply(two.pow(-n, mc), mc)).doubleValue();
                int g = Math.getExponent(d);
                man[s == 0 ? m + k : m - k] = Math.scalb(d, -g);
                ex[s == 0 ? m + k : m - k] = n + g;
            }
            up = up.multiply(base, mc);
            dn = dn.multiply(inv, mc);
        }
    }

    static double lae(double a, double b) {                                  // logaddexp
        if (a == NEG) return b;
        if (b == NEG) return a;
        double x = Math.max(a, b);
        return x + Math.log1p(Math.exp(-Math.abs(a - b)));
    }

    static String run(String id, int T, double p, double q, double e, boolean lg, PrintWriter dump, ForkJoinPool pool)
            throws Exception {
        long t0 = System.nanoTime();
        final int W = 2 * T + 1, N = T;                                      // index (i-1+N) * W + (j+N)
        final double r = 1 - p, qe = q * e, q1e = q * (1 - e), q0 = 1 - q, onee = 1 - e;
        double[][] M = {new double[W * W], new double[W * W]};
        int[][] K = {new int[W * W], new int[W * W]};
        double[][] LP = lg ? new double[][]{new double[W * W], new double[W * W]} : null;
        double[][] LN = lg ? new double[][]{new double[W * W], new double[W * W]} : null;
        BigDecimal bp = new BigDecimal(p), be = new BigDecimal(e), one = BigDecimal.ONE;
        MathContext mc = new MathContext(45);
        double[] lm = new double[2 * T + 5], um = new double[2 * T + 5];
        int[] lk = new int[2 * T + 5], uk = new int[2 * T + 5];
        final int O = T + 2;
        powers(bp.divide(one.subtract(bp), mc), O, lm, lk);
        powers(one.subtract(be).divide(be, mc), O, um, uk);
        final double lu = Math.log(p / r), lv = Math.log((1 - e) / e);
        final double lqe = Math.log(q * e), lq1 = Math.log(q * (1 - e)), lq0 = Math.log(1 - q), lr = Math.log(r), lp = Math.log(p);
        long zeros = 0, judged = 0, neg = 0, zdiff = 0, sdiff = 0, negLog = 0;
        double minRel = 9, minLog = 1e300, maxDiff = 0, minLogL = 1e300, devAtMin = 0;
        int mt = 0, mj = 0;
        for (int t = 1; t <= T; t++) {
            final int R = T - t, tt = t;
            final double[] m0 = M[(t + 1) & 1], m1 = M[t & 1];
            final int[] k0 = K[(t + 1) & 1], k1 = K[t & 1];
            final double[] a0 = lg ? LP[(t + 1) & 1] : null, a1 = lg ? LP[t & 1] : null;
            final double[] b0 = lg ? LN[(t + 1) & 1] : null, b1 = lg ? LN[t & 1] : null;
            final double[] rel = new double[2 * R + 1], bigL = new double[2 * R + 1], relL = new double[2 * R + 1];
            final boolean[] nz = new boolean[2 * R + 1], nzL = new boolean[2 * R + 1];
            pool.submit(() -> IntStream.rangeClosed(-R, R).parallel().forEach(di -> {
                int J = R - Math.abs(di), i = di + 1;
                for (int j = -J; j <= J; j++) {
                    int c = (di + N) * W + j + N;
                    double A, B;
                    int G;
                    if (tt == 1) {
                        double xm = lm[O + i] * um[O + j];
                        int xk = lk[O + i] + uk[O + j];
                        double gE = 0, gN = 0;
                        G = 0;
                        if (Math.abs(xk) < 1000) {
                            double x = Math.scalb(xm, xk), rho = Math.max(x, 1 / x), sc = Math.min(x, 1);
                            if (!(i == 0 && Math.abs(j) == 1)) gE = sc * q * Math.max(onee - e * rho, 0);   // x = mu^+-1: exact zero
                            if (!(j == 0 && Math.abs(i) == 1)) gN = sc * Math.max(p - r * rho, 0);          // x = lam^+-1: exact zero
                        }
                        A = gE;
                        B = gN;
                    } else {
                        double v0 = m0[c], v1 = m0[c + 1], v2 = m0[c - 1], w1 = m0[c + W], w2 = m0[c - W];
                        int KA = NONE, KB = NONE;
                        if (v0 > 0) KA = k0[c];
                        if (v1 > 0) KA = Math.max(KA, k0[c + 1]);
                        if (v2 > 0) KA = Math.max(KA, k0[c - 1]);
                        if (w1 < 0) KB = k0[c + W];
                        if (w2 < 0) KB = Math.max(KB, k0[c - W]);
                        G = Math.max(KA, KB);
                        A = 0;
                        B = 0;
                        if (KA != NONE) {
                            if (v1 > 0) A += qe * v1 * sh(KA - k0[c + 1]);
                            if (v2 > 0) A += q1e * v2 * sh(KA - k0[c - 1]);
                            if (v0 > 0) A += q0 * v0 * sh(KA - k0[c]);
                            A *= sh(G - KA);
                        }
                        if (KB != NONE) {
                            if (w1 < 0) B -= r * w1 * sh(KB - k0[c + W]);
                            if (w2 < 0) B -= p * w2 * sh(KB - k0[c - W]);
                            B *= sh(G - KB);
                        }
                    }
                    double D = A - B, big = Math.max(A, B);
                    if (D == 0) { m1[c] = 0; k1[c] = NONE; }
                    else { int g = Math.getExponent(D); m1[c] = Math.scalb(D, -g); k1[c] = G + g; }
                    if (di == 0) {
                        nz[j + R] = big > 0;
                        if (big > 0) { rel[j + R] = D / big; bigL[j + R] = Math.log(big) + G * LN2; }
                    }
                    if (!lg) continue;
                    double la, lb;                                           // log-domain algorithm of gpu_search_log.py
                    if (tt == 1) {
                        double s = i * lu + j * lv, a = Math.abs(s), rho = Math.exp(Math.min(a, lv)), ls = Math.min(s, 0);
                        double bE = onee - e * rho, bN = p - r * rho;
                        la = a < lv && bE > 0 ? ls + Math.log(q) + Math.log(bE) : NEG;
                        lb = a < lu && bN > 0 ? ls + Math.log(bN) : NEG;
                    } else {
                        la = lae(lae(a0[c + 1] + lqe, a0[c - 1] + lq1), a0[c] + lq0);
                        lb = lae(b0[c + W] + lr, b0[c - W] + lp);
                    }
                    double d = la - lb;
                    if (la == NEG && lb == NEG) { a1[c] = NEG; b1[c] = NEG; }
                    else {
                        double L = Math.max(la, lb) + Math.log(-Math.expm1(-Math.abs(d)));
                        a1[c] = d > 0 ? L : NEG;
                        b1[c] = d < 0 ? L : NEG;
                        if (di == 0) { nzL[j + R] = true; relL[j + R] = d > 0 ? -Math.expm1(-d) : d < 0 ? Math.expm1(d) : 0; }
                    }
                }
            })).get();
            for (int j = -R; j <= R; j++) {
                int c = j + R;
                if (dump != null) dump.println(id + "," + t + "," + j + "," + (nz[c] ? Double.toString(rel[c]) : ""));
                if (lg && nz[c] != nzL[c]) zdiff++;
                if (!nz[c]) { zeros++; continue; }
                judged++;
                if (rel[c] < 0) neg++;
                if (rel[c] < minRel) { minRel = rel[c]; mt = t; mj = j; }
                minLog = Math.min(minLog, bigL[c]);
                if (lg && nzL[c]) {
                    maxDiff = Math.max(maxDiff, Math.abs(rel[c] - relL[c]));
                    if (Math.signum(rel[c]) != Math.signum(relL[c])) sdiff++;
                    if (relL[c] < 0) negLog++;
                }
            }
        }
        // zero cells of the full certificate row set: all |j| <= T-t are in the diamond (i = 1), so the counts are complete
        return id + "," + T + "," + zeros + "," + judged + "," + neg + "," + minRel + "," + mt + "," + mj + "," + minLog + ","
             + (lg ? maxDiff + "," + zdiff + "," + sdiff + "," + negLog : ",,,") + "," + String.format(Locale.ROOT, "%.1f", (System.nanoTime() - t0) / 1e9);
    }

    public static void main(String[] a) throws Exception {
        ForkJoinPool pool = new ForkJoinPool(Integer.parseInt(a[2]));
        try (PrintWriter out = new PrintWriter(a[1]); PrintWriter dump = a.length > 3 ? new PrintWriter(a[3]) : null) {
            out.println("id,T,zero_cells,judged_cells,negative_cells,min_rel,min_t,min_j,min_log_scale,"
                      + "log_max_abs_diff,log_zero_diff,log_sign_diff,log_negative_cells,seconds");
            for (String line : Files.readAllLines(Path.of(a[0]))) {
                if (line.isBlank()) continue;
                String[] f = line.split(",");
                String res = run(f[0], Integer.parseInt(f[1]), Double.parseDouble(f[2]), Double.parseDouble(f[3]),
                                 Double.parseDouble(f[4]), f[5].equals("1"), dump, pool);
                out.println(res);
                out.flush();
                System.out.println(res);
            }
        }
        pool.shutdown();
    }
}
