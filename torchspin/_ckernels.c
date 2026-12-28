/* Compiled kernels of torchspin (loaded by torchspin/_native.py; every one has a torch
 * fallback that is also its reference in the tests).
 *
 * Built as a stable-ABI extension module, but the kernels are plain C functions called
 * through ctypes, which releases the GIL.  Only doubles, no C99 complex (MSVC); compile
 * without fused multiply-add contraction or fast-math, so results do not depend on the
 * compiler's choices.  Complex arrays are interleaved (re, im), as in torch and NumPy. */
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

typedef int64_t i64;

/* ------------------------------------------------------------------ projection
 * Conventions of torchspin/_projection.py: spec[k] = sum_i int L_i(u) hat(u - k) du. */

/* Part [p, q] of cell [k, k+1]; density lp at p, lq at q.  Simpson, exact here. */
static inline void cell(double *spec, i64 n, i64 k, double p, double q, double lp, double lq)
{
    double L6 = (q - p) / 6.0, wp = p - (double)k, wq = q - (double)k, vp = 1.0 - wp, vq = 1.0 - wq;
    if (k >= 0 && k < n) spec[k] += L6 * (lp * (2.0 * vp + vq) + lq * (2.0 * vq + vp));
    if (k + 1 >= 0 && k + 1 < n) spec[k + 1] += L6 * (lp * (2.0 * wp + wq) + lq * (2.0 * wq + wp));
}

static void segment(double *spec, i64 n, double a, double b, double va, double vb)
{
    double s, fa, fb, lo, hi;
    i64 ja, jb, k, k0, k1;
    if (!(b > a) || b <= -1.0 || a >= (double)n) return;
    s = (vb - va) / (b - a);
    fa = floor(a); fb = floor(b);
    if (fa == fb) { cell(spec, n, (i64)fa, a, b, va, vb); return; }
    lo = ceil(a); hi = fb;                          /* whole cells lo .. hi */
    if (lo > a && a > -1.0) cell(spec, n, (i64)fa, a, lo, va, va + s * (lo - a));
    if (b > hi && hi < (double)n) cell(spec, n, (i64)fb, hi, b, va + s * (hi - a), vb);
    if (hi <= lo) return;
    /* whole cells: an interior node gets L(k), the two end nodes one half-hat each */
    if (lo >= 0.0 && lo < (double)n) spec[(i64)lo] += (va + s * (lo - a)) / 3.0 + (va + s * (lo + 1.0 - a)) / 6.0;
    if (hi >= 0.0 && hi < (double)n) spec[(i64)hi] += (va + s * (hi - 1.0 - a)) / 6.0 + (va + s * (hi - a)) / 3.0;
    ja = lo + 1.0 < 0.0 ? 0 : (i64)lo + 1;
    jb = hi > (double)n ? n : (i64)hi;
    k0 = ja; k1 = jb;
    for (k = k0; k < k1; k++) spec[k] += va + s * ((double)k - a);
}

static inline void point(double *spec, i64 n, double u, double m)
{
    double f = floor(u), t = u - f;
    if (f < -1.0 || f >= (double)n) return;
    if (f >= 0.0) spec[(i64)f] += m * (1.0 - t);
    if (f + 1.0 < (double)n) spec[(i64)f + 1] += m * t;
}

/* Backward: G(u) = sum_k g[k] hat(u - k), linear in every cell. */
static inline double g_at(const double *g, i64 n, double f)
{
    return (f >= 0.0 && f < (double)n) ? g[(i64)f] : 0.0;
}
static inline double G_of(const double *g, i64 n, double u)
{
    double f = floor(u), t = u - f;
    return g_at(g, n, f) * (1.0 - t) + g_at(g, n, f + 1.0) * t;
}

/* Gradient of int_a^b L G for L from va at a to vb at b; I0 = int (1-t) G, I1 = int t G. */
static void segment_vjp(const double *g, i64 n, double a, double b, double va, double vb,
                        double *da, double *db, double *I0, double *I1)
{
    double w = b - a, i0 = 0.0, i1 = 0.0, k, kend, r;
    *I0 = *I1 = 0.0;
    if (!(w > 0.0)) {                 /* point mass (va + vb)/2 w at a, value 0 */
        double G = 0.5 * (va + vb) * G_of(g, n, a);
        *da = -G; *db = G;
        return;
    }
    k = floor(a); if (k < -1.0) k = -1.0;
    kend = floor(b); if (kend > (double)n - 1.0) kend = (double)n - 1.0;
    for (; k <= kend; k += 1.0) {
        double p = a > k ? a : k, q = b < k + 1.0 ? b : k + 1.0, L6, gp, gq, tp, tq, g0, g1;
        if (!(q > p)) continue;
        g0 = g_at(g, n, k); g1 = g_at(g, n, k + 1.0);
        gp = g0 + (g1 - g0) * (p - k); gq = g0 + (g1 - g0) * (q - k);
        tp = (p - a) / w; tq = (q - a) / w; L6 = (q - p) / 6.0;
        i1 += L6 * (gp * (2.0 * tp + tq) + gq * (2.0 * tq + tp));
        i0 += L6 * (gp * (3.0 - 2.0 * tp - tq) + gq * (3.0 - 2.0 * tq - tp));
    }
    r = (vb - va) / w;
    *da = -va * G_of(g, n, a) - r * i0;
    *db = vb * G_of(g, n, b) - r * i1;
    *I0 = i0; *I1 = i1;
}

static inline void sort3(double *p, int *o)
{
    double t; int i;
#define SW(x, y) if (p[x] > p[y]) { t = p[x]; p[x] = p[y]; p[y] = t; i = o[x]; o[x] = o[y]; o[y] = i; }
    SW(0, 1) SW(1, 2) SW(0, 1)
#undef SW
}

/* fun, amp: (S, K); tri: (T, 3); areas: (T,).  Adds to spec (n,). */
API void ts_triangles(i64 T, const i64 *tri, const double *areas, i64 S, i64 K, const double *fun,
                      const double *amp, double x0, double delta, i64 n, double *spec)
{
    i64 s, t;
    for (s = 0; s < S; s++) {
        const double *F = fun + s * K, *A = amp + s * K;
        for (t = 0; t < T; t++) {
            const i64 *v = tri + 3 * t;
            double p[3], m, h; int o[3] = {0, 1, 2};
            p[0] = F[v[0]]; p[1] = F[v[1]]; p[2] = F[v[2]];
            if (p[0] != p[0] || p[1] != p[1] || p[2] != p[2]) continue;
            m = (A[v[0]] + A[v[1]] + A[v[2]]) / 3.0 * areas[t] / delta;
            p[0] = (p[0] - x0) / delta; p[1] = (p[1] - x0) / delta; p[2] = (p[2] - x0) / delta;
            sort3(p, o);
            if (floor(p[0]) == floor(p[2])) { point(spec, n, (p[0] + p[1] + p[2]) / 3.0, m); continue; }
            h = 2.0 * m / (p[2] - p[0]);
            segment(spec, n, p[0], p[1], 0.0, h);
            segment(spec, n, p[1], p[2], h, 0.0);
        }
    }
}

/* Vector-Jacobian product: g = d(loss)/d(spec); adds to gfun, gamp (S, K), gareas (T,). */
API void ts_triangles_vjp(i64 T, const i64 *tri, const double *areas, i64 S, i64 K, const double *fun,
                          const double *amp, double x0, double delta, i64 n, const double *g,
                          double *gfun, double *gamp, double *gareas)
{
    i64 s, t; int c;
    for (s = 0; s < S; s++) {
        const double *F = fun + s * K, *A = amp + s * K;
        for (t = 0; t < T; t++) {
            const i64 *v = tri + 3 * t;
            double p[3], d[3], m, am, dm; int o[3] = {0, 1, 2};
            p[0] = F[v[0]]; p[1] = F[v[1]]; p[2] = F[v[2]];
            if (p[0] != p[0] || p[1] != p[1] || p[2] != p[2]) continue;
            am = (A[v[0]] + A[v[1]] + A[v[2]]) / 3.0;
            m = am * areas[t] / delta;
            p[0] = (p[0] - x0) / delta; p[1] = (p[1] - x0) / delta; p[2] = (p[2] - x0) / delta;
            sort3(p, o);
            if (floor(p[0]) == floor(p[2])) {
                double u = (p[0] + p[1] + p[2]) / 3.0, f = floor(u);
                dm = G_of(g, n, u);
                d[0] = d[1] = d[2] = m * (g_at(g, n, f + 1.0) - g_at(g, n, f)) / 3.0;
            } else {
                double W = p[2] - p[0], h = 2.0 * m / W, a1, b1, a2, b2, i0, i1, j0, j1, dh;
                segment_vjp(g, n, p[0], p[1], 0.0, h, &a1, &b1, &i0, &i1);
                segment_vjp(g, n, p[1], p[2], h, 0.0, &a2, &b2, &j0, &j1);
                dh = i1 + j0;
                dm = 2.0 * dh / W;
                d[0] = a1 + dh * h / W; d[1] = b1 + a2; d[2] = b2 - dh * h / W;
            }
            for (c = 0; c < 3; c++) {
                gfun[s * K + v[o[c]]] += d[c] / delta;
                gamp[s * K + v[c]] += dm * areas[t] / delta / 3.0;
            }
            gareas[t] += dm * am / delta;
        }
    }
}

/* Forward derivative of a segment: the density changes linearly in between and mass enters
 * at a (density va moving by da) and leaves at b. */
static void segment_jvp(double *spec, i64 n, double a, double b, double va, double vb,
                        double da, double db, double dva, double dvb)
{
    double w = b - a, r;
    if (!(w > 0.0)) { point(spec, n, a, 0.5 * (va + vb) * (db - da)); return; }
    r = (vb - va) / w;
    segment(spec, n, a, b, dva - r * da, dvb - r * db);
    point(spec, n, a, -va * da);
    point(spec, n, b, vb * db);
}

static inline void point_jvp(double *spec, i64 n, double u, double m, double du, double dm)
{
    double f = floor(u);
    point(spec, n, u, dm);
    if (f >= 0.0 && f < (double)n) spec[(i64)f] -= m * du;
    if (f + 1.0 >= 0.0 && f + 1.0 < (double)n) spec[(i64)f + 1] += m * du;
}

/* Jacobian-vector product: tangents dfun, damp (S, K), dareas (T,); adds to dspec (n,). */
API void ts_triangles_jvp(i64 T, const i64 *tri, const double *areas, i64 S, i64 K, const double *fun,
                          const double *amp, double x0, double delta, i64 n, const double *dfun,
                          const double *damp, const double *dareas, double *dspec)
{
    i64 s, t;
    for (s = 0; s < S; s++) {
        const double *F = fun + s * K, *A = amp + s * K, *dF = dfun + s * K, *dA = damp + s * K;
        for (t = 0; t < T; t++) {
            const i64 *v = tri + 3 * t;
            double p[3], d0, d1, d2, m, dm, am, W, h, dh; int o[3] = {0, 1, 2};
            p[0] = F[v[0]]; p[1] = F[v[1]]; p[2] = F[v[2]];
            if (p[0] != p[0] || p[1] != p[1] || p[2] != p[2]) continue;
            am = (A[v[0]] + A[v[1]] + A[v[2]]) / 3.0;
            m = am * areas[t] / delta;
            dm = ((dA[v[0]] + dA[v[1]] + dA[v[2]]) / 3.0 * areas[t] + am * dareas[t]) / delta;
            p[0] = (p[0] - x0) / delta; p[1] = (p[1] - x0) / delta; p[2] = (p[2] - x0) / delta;
            sort3(p, o);
            d0 = dF[v[o[0]]] / delta; d1 = dF[v[o[1]]] / delta; d2 = dF[v[o[2]]] / delta;
            if (floor(p[0]) == floor(p[2])) {
                point_jvp(dspec, n, (p[0] + p[1] + p[2]) / 3.0, m, (d0 + d1 + d2) / 3.0, dm);
                continue;
            }
            W = p[2] - p[0]; h = 2.0 * m / W; dh = (2.0 * dm - h * (d2 - d0)) / W;
            segment_jvp(dspec, n, p[0], p[1], 0.0, h, d0, d1, 0.0, dh);
            segment_jvp(dspec, n, p[1], p[2], h, 0.0, d1, d2, dh, 0.0);
        }
    }
}

API void ts_zones_jvp(i64 S, i64 K, i64 KA, i64 Z, const double *pos, const double *amp, const double *w,
                      double x0, double delta, i64 n, const double *dpos, const double *damp, const double *dw,
                      double *dspec)
{
    i64 s, z;
    for (s = 0; s < S; s++) for (z = 0; z < Z; z++) {
        i64 ip = s * K + z, iq = ip + 1, t;
        double p = pos[ip], q = pos[iq], am, dam, m, dm, a, b, da, db, h, dh;
        if (p != p || q != q) continue;
        if (p > q) { t = ip; ip = iq; iq = t; }
        am = KA == 1 ? amp[s] : (amp[s * K + z] + amp[s * K + z + 1]) / 2.0;
        dam = KA == 1 ? damp[s] : (damp[s * K + z] + damp[s * K + z + 1]) / 2.0;
        m = am * w[z] / delta; dm = (dam * w[z] + am * dw[z]) / delta;
        a = (pos[ip] - x0) / delta; b = (pos[iq] - x0) / delta;
        da = dpos[ip] / delta; db = dpos[iq] / delta;
        if (floor(a) == floor(b)) { point_jvp(dspec, n, 0.5 * (a + b), m, 0.5 * (da + db), dm); continue; }
        h = m / (b - a); dh = (dm - h * (db - da)) / (b - a);
        segment_jvp(dspec, n, a, b, h, h, da, db, dh, dh);
    }
}

/* pos: (S, K); amp: (S, K) or (S, 1) (KA = 1); w: (Z,), Z <= K - 1. */
API void ts_zones(i64 S, i64 K, i64 KA, i64 Z, const double *pos, const double *amp, const double *w,
                  double x0, double delta, i64 n, double *spec)
{
    i64 s, z;
    for (s = 0; s < S; s++) for (z = 0; z < Z; z++) {
        double p = pos[s * K + z], q = pos[s * K + z + 1], m, a, b;
        if (p != p || q != q) continue;
        m = (KA == 1 ? amp[s] : (amp[s * K + z] + amp[s * K + z + 1]) / 2.0) * w[z] / delta;
        a = ((p < q ? p : q) - x0) / delta; b = ((p < q ? q : p) - x0) / delta;
        if (floor(a) == floor(b)) point(spec, n, 0.5 * (a + b), m);
        else segment(spec, n, a, b, m / (b - a), m / (b - a));
    }
}

API void ts_zones_vjp(i64 S, i64 K, i64 KA, i64 Z, const double *pos, const double *amp, const double *w,
                      double x0, double delta, i64 n, const double *g, double *gpos, double *gamp, double *gw)
{
    i64 s, z;
    for (s = 0; s < S; s++) for (z = 0; z < Z; z++) {
        i64 ip = s * K + z, iq = ip + 1, t;
        double p = pos[ip], q = pos[iq], m, am, a, b, da, db, dm;
        if (p != p || q != q) continue;
        if (p > q) { t = ip; ip = iq; iq = t; }
        am = KA == 1 ? amp[s] : (amp[s * K + z] + amp[s * K + z + 1]) / 2.0;
        m = am * w[z] / delta;
        a = (pos[ip] - x0) / delta; b = (pos[iq] - x0) / delta;
        if (floor(a) == floor(b)) {
            double u = 0.5 * (a + b), f = floor(u);
            dm = G_of(g, n, u);
            da = db = 0.5 * m * (g_at(g, n, f + 1.0) - g_at(g, n, f));
        } else {
            double W = b - a, h = m / W, i0, i1;
            segment_vjp(g, n, a, b, h, h, &da, &db, &i0, &i1);
            dm = (i0 + i1) / W;
            da += dm * h; db -= dm * h;
        }
        gpos[ip] += da / delta; gpos[iq] += db / delta;
        if (KA == 1) gamp[s] += dm * w[z] / delta;
        else { gamp[s * K + z] += 0.5 * dm * w[z] / delta; gamp[s * K + z + 1] += 0.5 * dm * w[z] / delta; }
        gw[z] += dm * am / delta;
    }
}

/* ------------------------------------------------------------- Hermitian eigenproblem
 * Householder reduction to a real tridiagonal matrix and implicit QL.  A: (n, n)
 * interleaved, row-major, overwritten.  d: ascending eigenvalues.  U: (n, 2n) row j =
 * eigenvector j, real parts then imaginary parts.  wk: 8n doubles.  Returns 0, or 1 without
 * convergence (also for NaN/Inf input): the caller then uses LAPACK. */
static int heev(int n, double *A, double *d, double *U, double *wk)
{
    double *e = wk, *tau = wk + n, *pr = wk + 2 * n, *pi = wk + 3 * n, *vr = wk + 4 * n, *vi = wk + 5 * n;
    double *er = wk + 6 * n, *ei = wk + 7 * n;
    int i, j, k, l, m;
#define AR(i, j) A[2 * ((i) * n + (j))]
#define AI(i, j) A[2 * ((i) * n + (j)) + 1]
    for (k = 0; k < n - 1; k++) {
        double tail = 0.0, x0r = AR(k + 1, k), x0i = AI(k + 1, k), a0, nrm, vv, kr;
        for (i = k + 2; i < n; i++) tail += AR(i, k) * AR(i, k) + AI(i, k) * AI(i, k);
        tau[k] = 0.0; er[k] = x0r; ei[k] = x0i;
        if (tail == 0.0) continue;
        a0 = sqrt(x0r * x0r + x0i * x0i);
        nrm = sqrt(a0 * a0 + tail);
        if (a0 > 0.0) { er[k] = -x0r / a0 * nrm; ei[k] = -x0i / a0 * nrm; } else { er[k] = -nrm; ei[k] = 0.0; }
        for (i = k + 1; i < n; i++) { vr[i] = AR(i, k); vi[i] = AI(i, k); }
        vr[k + 1] -= er[k]; vi[k + 1] -= ei[k];
        vv = tail + vr[k + 1] * vr[k + 1] + vi[k + 1] * vi[k + 1];
        tau[k] = 2.0 / vv;
        kr = 0.0;
        for (i = k + 1; i < n; i++) {               /* p = tau A v */
            double sr = 0.0, si = 0.0;
            for (j = k + 1; j < n; j++) {
                sr += AR(i, j) * vr[j] - AI(i, j) * vi[j];
                si += AR(i, j) * vi[j] + AI(i, j) * vr[j];
            }
            pr[i] = tau[k] * sr; pi[i] = tau[k] * si;
            kr += vr[i] * pr[i] + vi[i] * pi[i];    /* v^H p is real */
        }
        kr *= 0.5 * tau[k];
        for (i = k + 1; i < n; i++) { pr[i] -= kr * vr[i]; pi[i] -= kr * vi[i]; }
        for (i = k + 1; i < n; i++)                 /* A -= v p^H + p v^H */
            for (j = k + 1; j < n; j++) {
                AR(i, j) -= vr[i] * pr[j] + vi[i] * pi[j] + pr[i] * vr[j] + pi[i] * vi[j];
                AI(i, j) -= vi[i] * pr[j] - vr[i] * pi[j] + pi[i] * vr[j] - pr[i] * vi[j];
            }
        for (i = k + 1; i < n; i++) { AR(i, k) = vr[i]; AI(i, k) = vi[i]; }
    }
    for (i = 0; i < n; i++) d[i] = AR(i, i);
    /* T = D (real tridiagonal) D^H with unit phases; U starts as Q D (columns as rows) */
    memset(U, 0, (size_t)(2 * n * n) * sizeof(double));
    U[0] = 1.0;
    {
        double cr = 1.0, ci = 0.0;
        for (k = 0; k < n - 1; k++) {
            double r = sqrt(er[k] * er[k] + ei[k] * ei[k]), tr, ti;
            e[k] = r;
            if (r > 0.0) { tr = (er[k] * cr - ei[k] * ci) / r; ti = (er[k] * ci + ei[k] * cr) / r; cr = tr; ci = ti; }
            U[(k + 1) * 2 * n + k + 1] = cr; U[(k + 1) * 2 * n + n + k + 1] = ci;
        }
        e[n - 1] = 0.0;
    }
    for (k = n - 2; k >= 0; k--) {
        if (tau[k] == 0.0) continue;
        for (i = k + 1; i < n; i++) { vr[i] = AR(i, k); vi[i] = AI(i, k); }
        for (j = k + 1; j < n; j++) {
            double *ur = U + j * 2 * n, *ui = ur + n, sr = 0.0, si = 0.0;
            for (i = k + 1; i < n; i++) { sr += vr[i] * ur[i] + vi[i] * ui[i]; si += vr[i] * ui[i] - vi[i] * ur[i]; }
            sr *= tau[k]; si *= tau[k];
            for (i = k + 1; i < n; i++) { ur[i] -= sr * vr[i] - si * vi[i]; ui[i] -= sr * vi[i] + si * vr[i]; }
        }
    }
#undef AR
#undef AI
    for (l = 0; l < n; l++) {                       /* implicit QL with Wilkinson shift */
        int iter = 0;
        for (;;) {
            double g, r, s, c, p, f, b;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1.1102230246251565e-16 * dd) break;
            }
            if (m == l) break;
            if (iter++ == 60) return 1;
            g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            r = sqrt(g * g + 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            s = c = 1.0; p = 0.0;
            for (i = m - 1; i >= l; i--) {
                double *a0 = U + i * 2 * n, *a1 = a0 + 2 * n;
                f = s * e[i]; b = c * e[i];
                r = sqrt(f * f + g * g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (k = 0; k < 2 * n; k++) {
                    double x = a1[k], y = a0[k];
                    a1[k] = s * y + c * x; a0[k] = c * y - s * x;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
        if (!(fabs(d[l]) <= 1.7976931348623157e308)) return 1;
    }
    for (i = 0; i < n - 1; i++) {                   /* ascending order */
        k = i;
        for (j = i + 1; j < n; j++) if (d[j] < d[k]) k = j;
        if (k != i) {
            double t = d[i]; d[i] = d[k]; d[k] = t;
            for (j = 0; j < 2 * n; j++) { t = U[i * 2 * n + j]; U[i * 2 * n + j] = U[k * 2 * n + j]; U[k * 2 * n + j] = t; }
        }
    }
    return 0;
}

/* Batch: H (nb, n, n) complex -> E (nb, n), V (nb, n, n) complex, eigenvectors in columns.
 * Returns 0, or 1 + the index of the first matrix that failed, or -1 without memory. */
API i64 ts_eigh(i64 nb, i64 n, const double *H, double *E, double *V)
{
    i64 b, i, j, nn = n * n, rc = 0;
    double *A = (double *)malloc((size_t)(4 * nn + 8 * n) * sizeof(double)), *U, *wk;
    if (!A) return -1;
    U = A + 2 * nn; wk = U + 2 * nn;
    for (b = 0; b < nb; b++) {
        double *v = V + 2 * nn * b;
        const double *h = H + 2 * nn * b;
        for (i = 0; i < n; i++) {                   /* from the lower triangle, as LAPACK here */
            for (j = 0; j < i; j++) {
                double re = h[2 * (i * n + j)], im = h[2 * (i * n + j) + 1];
                A[2 * (i * n + j)] = re; A[2 * (i * n + j) + 1] = im;
                A[2 * (j * n + i)] = re; A[2 * (j * n + i) + 1] = -im;
            }
            A[2 * (i * n + i)] = h[2 * (i * n + i)]; A[2 * (i * n + i) + 1] = 0.0;
        }
        if (heev((int)n, A, E + n * b, U, wk)) { rc = b + 1; break; }
        for (j = 0; j < n; j++) for (i = 0; i < n; i++) {
            v[2 * (i * n + j)] = U[j * 2 * n + i]; v[2 * (i * n + j) + 1] = U[j * 2 * n + n + i];
        }
    }
    free(A);
    return rc;
}

/* Levels and slopes of H(B) = H0 - B mu_m for M orientations at nB shared fields:
 * E, D (M, nB, n) with D = dE/dB = -<v|mu_m|v>, mu_m = n_m . (mux, muy, muz) (mu: (3, n, n)). */
API i64 ts_levels(i64 M, i64 nB, i64 n, const double *H0, const double *mu, const double *nv,
                  const double *B, double *E, double *D)
{
    i64 m, b, i, j, k, nn = n * n, rc = 0;
    double *A = (double *)malloc((size_t)(6 * nn + 8 * n) * sizeof(double)), *U, *wk, *L;
    if (!A) return -1;
    U = A + 2 * nn; wk = U + 2 * nn; L = wk + 8 * n;
    for (m = 0; m < M && !rc; m++) {
        double x = nv[3 * m], y = nv[3 * m + 1], z = nv[3 * m + 2];
        for (k = 0; k < 2 * nn; k++) L[k] = x * mu[k] + y * mu[2 * nn + k] + z * mu[4 * nn + k];
        for (b = 0; b < nB; b++) {
            double *e = E + n * (m * nB + b), *dd = D + n * (m * nB + b);
            for (k = 0; k < 2 * nn; k++) A[k] = H0[k] - B[b] * L[k];
            if (heev((int)n, A, e, U, wk)) { rc = m * nB + b + 1; break; }
            for (j = 0; j < n; j++) {
                const double *ur = U + j * 2 * n, *ui = ur + n;
                double s = 0.0;
                for (i = 0; i < n; i++) {           /* v^H L v, L Hermitian: lower triangle */
                    double sr = 0.0, si = 0.0;
                    const double *r = L + 2 * i * n;
                    for (k = 0; k < i; k++) {
                        sr += r[2 * k] * ur[k] - r[2 * k + 1] * ui[k];
                        si += r[2 * k] * ui[k] + r[2 * k + 1] * ur[k];
                    }
                    s += 2.0 * (ur[i] * sr + ui[i] * si) + r[2 * i] * (ur[i] * ur[i] + ui[i] * ui[i]);
                }
                dd[j] = -s;
            }
        }
    }
    free(A);
    return rc;
}

static struct PyModuleDef moduledef = {PyModuleDef_HEAD_INIT, "_ckernels", NULL, -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__ckernels(void) { return PyModule_Create(&moduledef); }
