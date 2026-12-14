/*
 * gcmc_planar.c -- grand-canonical Monte Carlo of the Lennard-Jones fluid in a
 * planar external potential V_ext(z), for training data of cdft.neural.
 *
 * Box Lx x Ly x Lz, periodic in x, y and z. V_ext is tabulated (in K) on the
 * same grid as cdft.dft1d (planar): nz cells of width dz = Lz/nz, cell j holds
 * z in [j dz, (j+1) dz) and its centre (j+1/2) dz is dft1d.z[j]. A particle in
 * cell j feels V_ext[j]; "inf" in the table excludes the cell. The density
 * profile is histogrammed on the same cells.
 *
 * Interactions: LJ truncated (not shifted) at rc, plus a planar long-range
 * correction (Janecek, J. Phys. Chem. B 110, 6264 (2006)): a particle at z
 * feels U_tail(z) = sum_j rho_j w(z - z_j) dz, with
 *     w(dz) = 2 pi int_{max(|dz|, rc)}^inf r u_LJ(r) dr
 *           = 8 pi eps [ s^12/(10 a^10) - s^6/(4 a^4) ],  a = max(|dz|, rc),
 * computed from the running average of the profile and refreshed every
 * tail_update cycles. With it the system approximates the full (untruncated)
 * LJ fluid, which is the fluid the LJS functional (two-Yukawa fit of the full
 * attraction + MBWR) describes. tail=0 switches it off (truncated LJ).
 *
 * Chemical potential: LJS-cDFT convention, Lambda = 1 Angstrom, densities in
 * 1/A^3, so the activity is z = exp(beta mu) A^-3 and the ideal gas has
 * rho = exp(beta mu - beta V_ext). Equivalently beta mu = ln(f/(kB T) * 1e-30)
 * for a fugacity f in Pa (cdft.neural.beta_mu_from_fugacity).
 *
 * Moves: displacement (50 %), insertion (25 %), deletion (25 %). One cycle is
 * max(20, N) moves. The maximum displacement is tuned to ~40 % acceptance
 * during equilibration only.
 *
 * Usage (key=value, any order):
 *   gcmc_planar sigma=3.73 epsilon=148 T=180 Lx=37.3 Ly=37.3 Lz=74.6 nz=400 \
 *       beta_mu=-9.2 vext=vext.txt out=profile.txt seed=1 \
 *       [rc=3*sigma] [equil=20000] [prod=200000] [blocks=10] [tail=1] [tail_update=50]
 *       [init_rho=0] [init_profile=file] [init_lattice=sc]
 *       [order_every=500] [q6_rc=min(1.5*sigma,rc)] [q6_dot=0.7] [q6_bonds=6]
 *
 * Initial configuration (default: empty box):
 *   init_rho (1/A^3): lattice of at least this density (sites in excluded cells
 *     skipped). Use it for liquid states: from an empty box a state between
 *     liquid-vapour coexistence and the vapour spinodal stays a supersaturated
 *     vapour for the whole run.
 *   init_profile: nz densities (1/A^3), e.g. the local-density approximation
 *     of the equilibrium profile. A lattice at the maximum of the profile is
 *     thinned: a site at z is kept with probability rho(z)/max(rho). Liquid
 *     starts where the profile is liquid and vapour where it is vapour, which
 *     avoids metastable states in both directions.
 *   init_lattice: sc (default; mechanically unstable for LJ, melts at once) or
 *     fcc (only for tests of the crystal detector).
 *
 * Crystal detector (Steinhardt q6 with the ten Wolde-Frenkel bond criterion):
 * every order_every production cycles, q6m(i) is averaged over the neighbours
 * within q6_rc; i and j are "solid bonded" if the normalised q6(i).q6(j)* >
 * q6_dot, and i is solid-like with at least q6_bonds such bonds. Output: the
 * solid-like fraction per z cell (column 5), its overall value (solid_frac) and
 * the largest value over sigma-wide windows that hold on average >= 2 particles
 * (solid_max). A fluid functional cannot describe a frozen layer: discard
 * profiles with a large solid_max from the training set.
 *
 * vext.txt: nz numbers (K), whitespace separated; "inf" allowed.
 * Output: comment header (# key = value) with the inputs and averages, the
 * block averages of N (N_blocks, to detect a phase change during production),
 * then columns z(A) rho(1/A^3) rho_err(1/A^3) vext(K) solid; rho_err is the
 * standard error over the production blocks.
 *
 * Build: gcc -O3 -march=native -o gcmc_planar gcmc_planar.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ RNG */
static uint64_t rng_s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t xoshiro_next(void) {
    const uint64_t result = rotl(rng_s[1] * 5, 7) * 9;
    const uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl(rng_s[3], 45);
    return result;
}
static void rng_seed(uint64_t seed) {
    for (int i = 0; i < 4; i++) {           /* splitmix64 */
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rng_s[i] = z ^ (z >> 31);
    }
}
static inline double urand(void) { return (xoshiro_next() >> 11) * 0x1.0p-53; }

/* --------------------------------------------------------------- system */
static double sigma, epsilon, T, beta, Lx, Ly, Lz, rc, rc2, volume, zz;
static double s6, s12;                       /* sigma^6, sigma^12 */
static int nz; static double dz;
static double *vext;                         /* K, per z cell (INFINITY = excluded) */
static double *utail;                        /* K, per z cell */
static int use_tail = 1;

static int N = 0, Ncap = 0;
static double *px, *py, *pz;
static int *pcell, *pslot;                   /* cell of particle, slot inside the cell */

/* cell list */
static int ncx, ncy, ncz, ncell, use_cells, ccap;
static double cwx, cwy, cwz;
static int *cell_n, *cell_list;

static void die(const char *msg) { fprintf(stderr, "gcmc_planar: %s\n", msg); exit(1); }

static inline int zbin(double z) {
    int j = (int)(z / dz);
    if (j >= nz) j = nz - 1;
    if (j < 0) j = 0;
    return j;
}

static inline int cell_of(double x, double y, double z) {
    int ix = (int)(x / cwx), iy = (int)(y / cwy), iz = (int)(z / cwz);
    if (ix >= ncx) ix = ncx - 1;
    if (iy >= ncy) iy = ncy - 1;
    if (iz >= ncz) iz = ncz - 1;
    return (ix * ncy + iy) * ncz + iz;
}

static void grow_cells(void);

static void cell_add(int i, int c) {
    if (cell_n[c] >= ccap) { grow_cells(); }
    pcell[i] = c; pslot[i] = cell_n[c];
    cell_list[c * ccap + cell_n[c]++] = i;
}
static void cell_remove(int i) {
    int c = pcell[i], k = pslot[i], last = cell_list[c * ccap + cell_n[c] - 1];
    cell_list[c * ccap + k] = last; pslot[last] = k; cell_n[c]--;
}
static void grow_cells(void) {
    int newcap = 2 * ccap;
    int *nl = malloc(sizeof(int) * (size_t)ncell * newcap);
    if (!nl) die("out of memory (cells)");
    for (int c = 0; c < ncell; c++)
        memcpy(nl + (size_t)c * newcap, cell_list + (size_t)c * ccap, sizeof(int) * cell_n[c]);
    free(cell_list); cell_list = nl; ccap = newcap;
}

static void ensure_particle_capacity(void) {
    if (N < Ncap) return;
    Ncap = Ncap ? 2 * Ncap : 1024;
    px = realloc(px, sizeof(double) * Ncap); py = realloc(py, sizeof(double) * Ncap);
    pz = realloc(pz, sizeof(double) * Ncap);
    pcell = realloc(pcell, sizeof(int) * Ncap); pslot = realloc(pslot, sizeof(int) * Ncap);
    if (!px || !py || !pz || !pcell || !pslot) die("out of memory (particles)");
}

static inline double lj_pair(double dx, double dy, double dz_) {
    dx -= Lx * nearbyint(dx / Lx);
    dy -= Ly * nearbyint(dy / Ly);
    dz_ -= Lz * nearbyint(dz_ / Lz);
    double r2 = dx * dx + dy * dy + dz_ * dz_;
    if (r2 >= rc2) return 0.0;
    if (r2 < 1e-12) return 1e30;
    double ir6 = 1.0 / (r2 * r2 * r2);
    return 4.0 * epsilon * (s12 * ir6 * ir6 - s6 * ir6);
}

/* LJ energy (K) of a particle at (x,y,z) with all particles except `skip` */
static double pair_energy(double x, double y, double z, int skip) {
    double u = 0.0;
    if (!use_cells) {
        for (int j = 0; j < N; j++) if (j != skip) u += lj_pair(x - px[j], y - py[j], z - pz[j]);
        return u;
    }
    int ix = (int)(x / cwx), iy = (int)(y / cwy), iz = (int)(z / cwz);
    if (ix >= ncx) ix = ncx - 1;
    if (iy >= ncy) iy = ncy - 1;
    if (iz >= ncz) iz = ncz - 1;
    /* neighbour cells along each axis, without repeats when the axis has < 3 cells */
    int cxs[3], cys[3], czs[3], nxs = 0, nys = 0, nzs = 0;
    for (int a = -1; a <= 1; a++) {
        int c = (ix + a + ncx) % ncx, dup = 0;
        for (int q = 0; q < nxs; q++) dup |= cxs[q] == c;
        if (!dup) cxs[nxs++] = c;
        c = (iy + a + ncy) % ncy; dup = 0;
        for (int q = 0; q < nys; q++) dup |= cys[q] == c;
        if (!dup) cys[nys++] = c;
        c = (iz + a + ncz) % ncz; dup = 0;
        for (int q = 0; q < nzs; q++) dup |= czs[q] == c;
        if (!dup) czs[nzs++] = c;
    }
    for (int a = 0; a < nxs; a++)
        for (int b = 0; b < nys; b++)
            for (int c = 0; c < nzs; c++) {
                int cell = (cxs[a] * ncy + cys[b]) * ncz + czs[c];
                const int *lst = cell_list + (size_t)cell * ccap;
                for (int k = 0; k < cell_n[cell]; k++) {
                    int j = lst[k];
                    if (j != skip) u += lj_pair(x - px[j], y - py[j], z - pz[j]);
                }
            }
    return u;
}

static inline double one_body(double z) { int j = zbin(z); return vext[j] + utail[j]; }

/* ---------------------------------------------------------- tail field */
static double *wtail;                        /* w(k dz), k = 0..nz-1, periodic images summed */
static void build_wtail(void) {
    wtail = calloc(nz, sizeof(double));
    for (int k = 0; k < nz; k++) {
        double sum = 0.0;
        for (int img = -50; img <= 50; img++) {
            double d = fabs(k * dz + img * Lz);
            double a = d > rc ? d : rc;
            double a2 = a * a, a4 = a2 * a2, a10 = a4 * a4 * a2;
            sum += 8.0 * M_PI * epsilon * (s12 / (10.0 * a10) - s6 / (4.0 * a4));
        }
        wtail[k] = sum;
    }
}
static void update_tail(const double *rho) {   /* rho per z cell (1/A^3) */
    for (int i = 0; i < nz; i++) {
        double u = 0.0;
        for (int j = 0; j < nz; j++) {
            int k = i - j; if (k < 0) k += nz;
            k = k <= nz - k ? k : nz - k;          /* |z_i - z_j| up to periodicity */
            u += rho[j] * wtail[k];
        }
        utail[i] = u * dz;
    }
}

/* ----------------------------------------------------------------- moves */
static long n_disp, a_disp, n_ins, a_ins, n_del, a_del;
static double dmax;

static void try_displace(void) {
    if (N == 0) return;
    n_disp++;
    int i = (int)(urand() * N);
    double x = px[i] + (2.0 * urand() - 1.0) * dmax;
    double y = py[i] + (2.0 * urand() - 1.0) * dmax;
    double z = pz[i] + (2.0 * urand() - 1.0) * dmax;
    x -= Lx * floor(x / Lx); y -= Ly * floor(y / Ly); z -= Lz * floor(z / Lz);
    double vnew = one_body(z);
    if (!isfinite(vnew)) return;
    double du = pair_energy(x, y, z, i) + vnew - pair_energy(px[i], py[i], pz[i], i) - one_body(pz[i]);
    double la = -beta * du;
    if (la >= 0.0 || urand() < exp(la)) {
        a_disp++;
        int c = cell_of(x, y, z);
        px[i] = x; py[i] = y; pz[i] = z;
        if (c != pcell[i]) { cell_remove(i); cell_add(i, c); }
    }
}

static void try_insert(void) {
    n_ins++;
    double x = urand() * Lx, y = urand() * Ly, z = urand() * Lz;
    double v = one_body(z);
    if (!isfinite(v)) return;
    double u = pair_energy(x, y, z, -1) + v;
    double la = log(zz * volume / (N + 1.0)) - beta * u;
    if (la >= 0.0 || urand() < exp(la)) {
        a_ins++;
        ensure_particle_capacity();
        px[N] = x; py[N] = y; pz[N] = z;
        cell_add(N, cell_of(x, y, z));
        N++;
    }
}

static void try_delete(void) {
    n_del++;
    if (N == 0) return;
    int i = (int)(urand() * N);
    double u = pair_energy(px[i], py[i], pz[i], i) + one_body(pz[i]);
    double la = log(N / (zz * volume)) + beta * u;
    if (la >= 0.0 || urand() < exp(la)) {
        a_del++;
        cell_remove(i);
        int last = N - 1;
        if (i != last) {                      /* move the last particle into slot i */
            px[i] = px[last]; py[i] = py[last]; pz[i] = pz[last];
            pcell[i] = pcell[last]; pslot[i] = pslot[last];
            cell_list[(size_t)pcell[i] * ccap + pslot[i]] = i;
        }
        N--;
    }
}

static void mc_cycle(void) {
    int nmoves = N > 20 ? N : 20;
    for (int m = 0; m < nmoves; m++) {
        double r = urand();
        if (r < 0.5) try_displace();
        else if (r < 0.75) try_insert();
        else try_delete();
    }
}

/* ------------------------------------------------- crystal order parameter */
#define QL 6
#define MAXNB 64
static double q6_rc2, q6_dot; static int q6_bonds;
static double ylm_norm[QL + 1];
static double *qre, *qim; static int *nbn, *nbl, qcap;

static void init_q6(void) {
    for (int m = 0; m <= QL; m++) {               /* sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!) */
        double r = 1.0;
        for (int k = QL - m + 1; k <= QL + m; k++) r *= k;
        ylm_norm[m] = sqrt((2.0 * QL + 1.0) / (4.0 * M_PI) / r);
    }
}
static double plgndr(int l, int m, double x) {    /* associated Legendre P_l^m(x) */
    double pmm = 1.0;
    if (m > 0) {
        double somx2 = sqrt((1.0 - x) * (1.0 + x)), fact = 1.0;
        for (int i = 1; i <= m; i++) { pmm *= -fact * somx2; fact += 2.0; }
    }
    if (l == m) return pmm;
    double pmmp1 = x * (2 * m + 1) * pmm;
    if (l == m + 1) return pmmp1;
    double pll = 0.0;
    for (int ll = m + 2; ll <= l; ll++) {
        pll = (x * (2 * ll - 1) * pmmp1 - (ll + m - 1) * pmm) / (ll - m);
        pmm = pmmp1; pmmp1 = pll;
    }
    return pll;
}
static void q6_add_bond(int i, double dx, double dy, double dz_) {
    double r = sqrt(dx * dx + dy * dy + dz_ * dz_), rxy = sqrt(dx * dx + dy * dy);
    double ct = dz_ / r, c1 = rxy > 0 ? dx / rxy : 1.0, s1 = rxy > 0 ? dy / rxy : 0.0;
    double cm = 1.0, sm = 0.0;                    /* cos(m phi), sin(m phi) */
    for (int m = 0; m <= QL; m++) {
        double y = ylm_norm[m] * plgndr(QL, m, ct);
        qre[(size_t)i * (QL + 1) + m] += y * cm; qim[(size_t)i * (QL + 1) + m] += y * sm;
        double t = cm * c1 - sm * s1; sm = sm * c1 + cm * s1; cm = t;
    }
}
static inline double q6_prod(int i, int j) {     /* sum_{m=-l..l} q_lm(i) q_lm(j)^* */
    const double *ar = qre + (size_t)i * (QL + 1), *ai = qim + (size_t)i * (QL + 1);
    const double *br = qre + (size_t)j * (QL + 1), *bi = qim + (size_t)j * (QL + 1);
    double s = ar[0] * br[0] + ai[0] * bi[0];
    for (int m = 1; m <= QL; m++) s += 2.0 * (ar[m] * br[m] + ai[m] * bi[m]);
    return s;
}
/* adds the solid-like particles per z cell to solid_z and all particles to all_z */
static void q6_sample(double *solid_z, double *all_z) {
    if (N > qcap) {
        qcap = 2 * N;
        qre = realloc(qre, sizeof(double) * qcap * (QL + 1)); qim = realloc(qim, sizeof(double) * qcap * (QL + 1));
        nbn = realloc(nbn, sizeof(int) * qcap); nbl = realloc(nbl, sizeof(int) * (size_t)qcap * MAXNB);
        if (!qre || !qim || !nbn || !nbl) die("out of memory (q6)");
    }
    memset(qre, 0, sizeof(double) * N * (QL + 1)); memset(qim, 0, sizeof(double) * N * (QL + 1));
    memset(nbn, 0, sizeof(int) * N);
    for (int i = 0; i < N; i++) {
        /* neighbours j > i through the cell list (or all pairs) */
        int ix = (int)(px[i] / cwx), iy = (int)(py[i] / cwy), iz = (int)(pz[i] / cwz);
        if (ix >= ncx) ix = ncx - 1;
        if (iy >= ncy) iy = ncy - 1;
        if (iz >= ncz) iz = ncz - 1;
        int cxs[3], cys[3], czs[3], nxs = 0, nys = 0, nzs = 0;
        for (int a = -1; a <= 1; a++) {
            int c = (ix + a + ncx) % ncx, dup = 0;
            for (int q = 0; q < nxs; q++) dup |= cxs[q] == c;
            if (!dup) cxs[nxs++] = c;
            c = (iy + a + ncy) % ncy; dup = 0;
            for (int q = 0; q < nys; q++) dup |= cys[q] == c;
            if (!dup) cys[nys++] = c;
            c = (iz + a + ncz) % ncz; dup = 0;
            for (int q = 0; q < nzs; q++) dup |= czs[q] == c;
            if (!dup) czs[nzs++] = c;
        }
        for (int a = 0; a < nxs; a++)
            for (int b = 0; b < nys; b++)
                for (int c = 0; c < nzs; c++) {
                    int cell = (cxs[a] * ncy + cys[b]) * ncz + czs[c];
                    const int *lst = cell_list + (size_t)cell * ccap;
                    for (int k = 0; k < cell_n[cell]; k++) {
                        int j = lst[k];
                        if (j <= i) continue;
                        double dx = px[j] - px[i], dy = py[j] - py[i], dzz = pz[j] - pz[i];
                        dx -= Lx * nearbyint(dx / Lx); dy -= Ly * nearbyint(dy / Ly); dzz -= Lz * nearbyint(dzz / Lz);
                        if (dx * dx + dy * dy + dzz * dzz >= q6_rc2) continue;
                        q6_add_bond(i, dx, dy, dzz); q6_add_bond(j, -dx, -dy, -dzz);
                        if (nbn[i] < MAXNB) nbl[(size_t)i * MAXNB + nbn[i]++] = j;
                        if (nbn[j] < MAXNB) nbl[(size_t)j * MAXNB + nbn[j]++] = i;
                    }
                }
    }
    /* normalise q6(i) to unit length (the 1/Nb factor cancels) */
    for (int i = 0; i < N; i++) {
        double nrm = sqrt(q6_prod(i, i));
        if (nrm > 0)
            for (int m = 0; m <= QL; m++) { qre[(size_t)i * (QL + 1) + m] /= nrm; qim[(size_t)i * (QL + 1) + m] /= nrm; }
    }
    for (int i = 0; i < N; i++) {
        int bonds = 0;
        for (int k = 0; k < nbn[i]; k++) if (q6_prod(i, nbl[(size_t)i * MAXNB + k]) > q6_dot) bonds++;
        int j = zbin(pz[i]);
        all_z[j] += 1.0;
        if (bonds >= q6_bonds) solid_z[j] += 1.0;
    }
}

/* ------------------------------------------------------------------ main */
static const char *getarg(int argc, char **argv, const char *key) {
    size_t n = strlen(key);
    for (int i = 1; i < argc; i++)
        if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return argv[i] + n + 1;
    return NULL;
}
static double need_d(int argc, char **argv, const char *key) {
    const char *v = getarg(argc, argv, key);
    if (!v) { fprintf(stderr, "gcmc_planar: missing %s=\n", key); exit(1); }
    return atof(v);
}
static double opt_d(int argc, char **argv, const char *key, double def) {
    const char *v = getarg(argc, argv, key); return v ? atof(v) : def;
}

int main(int argc, char **argv) {
    sigma = need_d(argc, argv, "sigma"); epsilon = need_d(argc, argv, "epsilon");
    T = need_d(argc, argv, "T"); beta = 1.0 / T;
    Lx = need_d(argc, argv, "Lx"); Ly = need_d(argc, argv, "Ly"); Lz = need_d(argc, argv, "Lz");
    nz = (int)need_d(argc, argv, "nz");
    double beta_mu = need_d(argc, argv, "beta_mu");
    rc = opt_d(argc, argv, "rc", 3.0 * sigma);
    long equil = (long)opt_d(argc, argv, "equil", 20000);
    long prod = (long)opt_d(argc, argv, "prod", 200000);
    int nblocks = (int)opt_d(argc, argv, "blocks", 10);
    use_tail = (int)opt_d(argc, argv, "tail", 1);
    double init_rho = opt_d(argc, argv, "init_rho", 0.0);
    const char *ipath = getarg(argc, argv, "init_profile");
    const char *lattice = getarg(argc, argv, "init_lattice");
    int fcc = lattice && !strcmp(lattice, "fcc");
    if (lattice && !fcc && strcmp(lattice, "sc")) die("init_lattice must be sc or fcc");
    long order_every = (long)opt_d(argc, argv, "order_every", 500);
    double q6_rc = opt_d(argc, argv, "q6_rc", -1.0);
    q6_dot = opt_d(argc, argv, "q6_dot", 0.7);
    q6_bonds = (int)opt_d(argc, argv, "q6_bonds", 6);
    long tail_update = (long)opt_d(argc, argv, "tail_update", 50);
    uint64_t seed = (uint64_t)opt_d(argc, argv, "seed", 1);
    const char *vpath = getarg(argc, argv, "vext");
    const char *opath = getarg(argc, argv, "out");
    if (!vpath || !opath) die("vext= and out= are required");
    if (Lx < 2 * rc || Ly < 2 * rc || Lz < 2 * rc) die("every box length must be >= 2 rc");
    if (nblocks < 2 || prod < nblocks) die("need blocks >= 2 and prod >= blocks");

    rc2 = rc * rc; volume = Lx * Ly * Lz; zz = exp(beta_mu);
    s6 = pow(sigma, 6); s12 = s6 * s6;
    if (q6_rc <= 0) q6_rc = 1.5 * sigma < rc ? 1.5 * sigma : rc;   /* default: 1.5 sigma */
    else if (q6_rc > rc) die("q6_rc must be <= rc (cell list)");
    q6_rc2 = q6_rc * q6_rc; init_q6();
    dz = Lz / nz;
    rng_seed(seed);

    vext = malloc(sizeof(double) * nz); utail = calloc(nz, sizeof(double));
    FILE *fv = fopen(vpath, "r"); if (!fv) die("cannot open vext file");
    for (int j = 0; j < nz; j++) {
        char tok[64];
        if (fscanf(fv, "%63s", tok) != 1) die("vext file has fewer than nz values");
        vext[j] = strtod(tok, NULL);
        if (isnan(vext[j])) die("NaN in vext");
    }
    fclose(fv);

    ncx = (int)(Lx / rc); ncy = (int)(Ly / rc); ncz = (int)(Lz / rc);
    if (ncx < 1) ncx = 1;
    if (ncy < 1) ncy = 1;
    if (ncz < 1) ncz = 1;
    use_cells = ncx * ncy * ncz > 1;
    cwx = Lx / ncx; cwy = Ly / ncy; cwz = Lz / ncz;
    ncell = ncx * ncy * ncz;
    ccap = (int)(1.5 * cwx * cwy * cwz / (sigma * sigma * sigma)) + 16;
    cell_n = calloc(ncell, sizeof(int));
    cell_list = malloc(sizeof(int) * (size_t)ncell * ccap);
    if (!cell_n || !cell_list) die("out of memory (cells)");
    if (use_tail) build_wtail();

    double *iprof = NULL;
    if (ipath) {
        if (init_rho > 0.0) die("give init_rho or init_profile, not both");
        iprof = malloc(sizeof(double) * nz);
        FILE *fi = fopen(ipath, "r"); if (!fi) die("cannot open init_profile file");
        for (int j = 0; j < nz; j++) {
            if (fscanf(fi, "%lf", &iprof[j]) != 1) die("init_profile file has fewer than nz values");
            if (!(iprof[j] >= 0.0)) die("negative or NaN density in init_profile");
            if (iprof[j] > init_rho) init_rho = iprof[j];
        }
        fclose(fi);
    }
    if (init_rho > 0.0) {                     /* lattice of density >= init_rho */
        int nb = fcc ? 4 : 1;
        static const double bas[4][3] = {{0.25, 0.25, 0.25}, {0.75, 0.75, 0.25}, {0.75, 0.25, 0.75}, {0.25, 0.75, 0.75}};
        static const double bsc[1][3] = {{0.5, 0.5, 0.5}};
        double a = cbrt(nb / init_rho);
        int mx = (int)ceil(Lx / a - 1e-6), my = (int)ceil(Ly / a - 1e-6), mz = (int)ceil(Lz / a - 1e-6);
        if (mx < 1) mx = 1;
        if (my < 1) my = 1;
        if (mz < 1) mz = 1;
        for (int ix = 0; ix < mx; ix++)
            for (int iy = 0; iy < my; iy++)
                for (int iz = 0; iz < mz; iz++)
                    for (int q = 0; q < nb; q++) {
                        const double *f = fcc ? bas[q] : bsc[q];
                        double x = (ix + f[0]) * Lx / mx, y = (iy + f[1]) * Ly / my, z = (iz + f[2]) * Lz / mz;
                        int j = zbin(z);
                        if (!isfinite(vext[j])) continue;
                        if (iprof && urand() * init_rho >= iprof[j]) continue;
                        ensure_particle_capacity();
                        px[N] = x; py[N] = y; pz[N] = z;
                        cell_add(N, cell_of(x, y, z));
                        N++;
                    }
    }
    int N_init = N;

    dmax = 0.3 * sigma;
    double *hist_win = calloc(nz, sizeof(double)); long win_samples = 0;
    double *hist_blk = calloc((size_t)nblocks * nz, sizeof(double));
    double *rho_tmp = calloc(nz, sizeof(double));
    double *Nblk = calloc(nblocks, sizeof(double));
    double area_dz = Lx * Ly * dz;
    clock_t t0 = clock();

    /* ---- equilibration: tune dmax, tail field from the last window */
    for (long c = 1; c <= equil; c++) {
        mc_cycle();
        for (int i = 0; i < N; i++) hist_win[zbin(pz[i])] += 1.0;
        win_samples++;
        if (c % 100 == 0 && n_disp > 0) {
            double acc = (double)a_disp / n_disp;
            dmax *= acc > 0.4 ? 1.1 : 0.9;
            if (dmax > 0.5 * sigma) dmax = 0.5 * sigma;
            if (dmax < 0.01 * sigma) dmax = 0.01 * sigma;
            n_disp = a_disp = 0;
        }
        if (use_tail && c % tail_update == 0) {
            for (int j = 0; j < nz; j++) rho_tmp[j] = hist_win[j] / (win_samples * area_dz);
            update_tail(rho_tmp);
            memset(hist_win, 0, sizeof(double) * nz); win_samples = 0;
        }
    }
    n_disp = a_disp = n_ins = a_ins = n_del = a_del = 0;

    /* ---- production: cumulative average, tail field refreshed from it */
    long per_block = prod / nblocks, done = 0;
    double *cum = calloc(nz, sizeof(double));
    double *solid_z = calloc(nz, sizeof(double)), *all_z = calloc(nz, sizeof(double));
    long n_order = 0;
    for (int b = 0; b < nblocks; b++) {
        double *hb = hist_blk + (size_t)b * nz;
        for (long c = 0; c < per_block; c++) {
            mc_cycle();
            for (int i = 0; i < N; i++) { int j = zbin(pz[i]); hb[j] += 1.0; cum[j] += 1.0; }
            Nblk[b] += N;
            done++;
            if (order_every > 0 && done % order_every == 0) { q6_sample(solid_z, all_z); n_order++; }
            if (use_tail && done % tail_update == 0) {
                for (int j = 0; j < nz; j++) rho_tmp[j] = cum[j] / (done * area_dz);
                update_tail(rho_tmp);
            }
        }
        Nblk[b] /= per_block;
    }
    double secs = (double)(clock() - t0) / CLOCKS_PER_SEC;

    /* ---- averages and block errors */
    double Nmean = 0, Nvar = 0;
    for (int b = 0; b < nblocks; b++) Nmean += Nblk[b] / nblocks;
    for (int b = 0; b < nblocks; b++) Nvar += (Nblk[b] - Nmean) * (Nblk[b] - Nmean);
    double Nerr = sqrt(Nvar / (nblocks * (nblocks - 1.0)));

    /* solid-like fraction: overall and the largest over sigma-wide windows */
    double s_tot = 0, a_tot = 0, s_max = 0;
    int w = (int)lround(sigma / dz); if (w < 1) w = 1;
    for (int j = 0; j < nz; j++) { s_tot += solid_z[j]; a_tot += all_z[j]; }
    for (int j = 0; j < nz; j++) {
        double ss = 0, aa = 0;
        for (int k = 0; k < w; k++) { ss += solid_z[(j + k) % nz]; aa += all_z[(j + k) % nz]; }
        if (n_order > 0 && aa >= 2.0 * n_order && ss / aa > s_max) s_max = ss / aa;
    }

    FILE *fo = fopen(opath, "w"); if (!fo) die("cannot open output file");
    fprintf(fo, "# gcmc_planar output (LJ, planar V_ext)\n");
    fprintf(fo, "# sigma = %.10g\n# epsilon = %.10g\n# T = %.10g\n# beta_mu = %.12g\n", sigma, epsilon, T, beta_mu);
    fprintf(fo, "# Lx = %.10g\n# Ly = %.10g\n# Lz = %.10g\n# nz = %d\n# rc = %.10g\n# tail = %d\n", Lx, Ly, Lz, nz, rc, use_tail);
    fprintf(fo, "# init_rho = %.10g\n# init_profile = %s\n# init_lattice = %s\n# N_init = %d\n",
            init_rho, ipath ? ipath : "none", fcc ? "fcc" : "sc", N_init);
    fprintf(fo, "# equil = %ld\n# prod = %ld\n# blocks = %d\n# seed = %llu\n", equil, per_block * nblocks, nblocks, (unsigned long long)seed);
    fprintf(fo, "# N_mean = %.8g\n# N_err = %.4g\n# N_blocks =", Nmean, Nerr);
    for (int b = 0; b < nblocks; b++) fprintf(fo, " %.8g", Nblk[b]);
    fprintf(fo, "\n# order_samples = %ld\n# q6_rc = %.6g\n# q6_dot = %.4g\n# q6_bonds = %d\n", n_order, q6_rc, q6_dot, q6_bonds);
    fprintf(fo, "# solid_frac = %.5f\n# solid_max = %.5f\n", a_tot > 0 ? s_tot / a_tot : 0.0, s_max);
    fprintf(fo, "# acc_disp = %.4f\n# acc_ins = %.6f\n# acc_del = %.6f\n# dmax = %.5g\n",
            n_disp ? (double)a_disp / n_disp : 0.0, n_ins ? (double)a_ins / n_ins : 0.0,
            n_del ? (double)a_del / n_del : 0.0, dmax);
    fprintf(fo, "# cpu_seconds = %.1f\n", secs);
    fprintf(fo, "# columns: z(A) rho(1/A^3) rho_err(1/A^3) vext(K) solid\n");
    for (int j = 0; j < nz; j++) {
        double m = 0, v = 0;
        for (int b = 0; b < nblocks; b++) m += hist_blk[(size_t)b * nz + j] / (per_block * area_dz);
        m /= nblocks;
        for (int b = 0; b < nblocks; b++) {
            double d = hist_blk[(size_t)b * nz + j] / (per_block * area_dz) - m; v += d * d;
        }
        double err = sqrt(v / (nblocks * (nblocks - 1.0)));
        fprintf(fo, "%.8f %.10e %.4e %.10g %.4f\n", (j + 0.5) * dz, m, err, vext[j],
                all_z[j] > 0 ? solid_z[j] / all_z[j] : 0.0);
    }
    fclose(fo);
    return 0;
}
