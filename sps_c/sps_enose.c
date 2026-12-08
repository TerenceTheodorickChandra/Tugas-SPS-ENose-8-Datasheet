#include "sps_enose.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define K_MAD 1.4826
#define PADLEN 9
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int cmp_d(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

/* Median dari n nilai (buf boleh diubah urutannya). */
static double median_inplace(double *buf, size_t n) {
    qsort(buf, n, sizeof(double), cmp_d);
    return (n % 2) ? buf[n / 2] : 0.5 * (buf[n / 2 - 1] + buf[n / 2]);
}

/* Filter Hampel: jendela [i-k, i+k] dipotong di tepi. Sampel dengan
 * |x - median| > t * 1.4826 * MAD diganti median. Mengembalikan jumlah spike. */
size_t hampel(const double *x, size_t n, size_t k, double t, double *y, int *flags) {
    double *w = malloc((2 * k + 1) * sizeof(double));
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        size_t lo = i > k ? i - k : 0, hi = (i + k + 1 < n) ? i + k + 1 : n, m = hi - lo;
        memcpy(w, x + lo, m * sizeof(double));
        double med = median_inplace(w, m);
        for (size_t j = 0; j < m; j++) w[j] = fabs(x[lo + j] - med);
        double mad = K_MAD * median_inplace(w, m);
        int spike = mad > 0 && fabs(x[i] - med) > t * mad;
        y[i] = spike ? med : x[i];
        if (flags) flags[i] = spike;
        count += spike;
    }
    free(w);
    return count;
}

/* Butterworth orde-2 lolos-rendah (bilinear + prewarping), identik scipy.signal.butter(2, fc, fs=fs). */
void butter2_lowpass(double fc, double fs, double b[3], double a[3]) {
    double k = tan(M_PI * fc / fs), s2 = sqrt(2.0);
    double norm = 1.0 / (1.0 + s2 * k + k * k);
    b[0] = k * k * norm; b[1] = 2.0 * b[0]; b[2] = b[0];
    a[0] = 1.0; a[1] = 2.0 * (k * k - 1.0) * norm; a[2] = (1.0 - s2 * k + k * k) * norm;
}

/* IIR direct-form II transposed dengan keadaan awal z0, z1. */
static void lfilter2(const double b[3], const double a[3], const double *x, size_t n,
                     double *y, double z0, double z1) {
    for (size_t i = 0; i < n; i++) {
        double xi = x[i], yi = b[0] * xi + z0;
        z0 = b[1] * xi + z1 - a[1] * yi;
        z1 = b[2] * xi - a[2] * yi;
        y[i] = yi;
    }
}

/* Filter fasa nol maju-mundur, perpanjangan ganjil padlen = 9 (setara scipy.signal.filtfilt).
 * Mengembalikan 0 bila sukses, -1 bila n <= padlen. */
int filtfilt2(const double b[3], const double a[3], const double *x, size_t n, double *y) {
    if (n <= PADLEN) return -1;
    size_t m = n + 2 * PADLEN;
    double *e = malloc(m * sizeof(double)), *f = malloc(m * sizeof(double));
    for (size_t i = 0; i < PADLEN; i++) {
        e[i] = 2.0 * x[0] - x[PADLEN - i];
        e[PADLEN + n + i] = 2.0 * x[n - 1] - x[n - 2 - i];
    }
    memcpy(e + PADLEN, x, n * sizeof(double));
    /* keadaan awal steady-state (setara scipy.signal.lfilter_zi) */
    double B0 = b[1] - a[1] * b[0], B1 = b[2] - a[2] * b[0];
    double zi0 = (B0 + B1) / (1.0 + a[1] + a[2]), zi1 = B1 - a[2] * zi0;
    lfilter2(b, a, e, m, f, zi0 * e[0], zi1 * e[0]);
    for (size_t i = 0; i < m; i++) e[i] = f[m - 1 - i];          /* balik */
    lfilter2(b, a, e, m, f, zi0 * e[0], zi1 * e[0]);
    for (size_t i = 0; i < n; i++) y[i] = f[m - 1 - PADLEN - i];  /* balik + potong */
    free(e); free(f);
    return 0;
}

/* Rantai satu kanal: Hampel(k=3, t=3) lalu Butterworth orde-2 fc = fs/10 bila N > 15. */
size_t process_channel(const double *x, size_t n, double fs, double *y) {
    double *h = malloc(n * sizeof(double));
    size_t sp = hampel(x, n, 3, 3.0, h, NULL);
    if (n > 15) {
        double b[3], a[3];
        butter2_lowpass(fs / 10.0, fs, b, a);
        filtfilt2(b, a, h, n, y);
    } else {
        memcpy(y, h, n * sizeof(double));
    }
    free(h);
    return sp;
}

/* Enam fitur: [max, dR, rel, area, slope, mean]; baseline = rata-rata 10% awal (min 3). */
void features(const double *x, size_t n, double fs, double f[6]) {
    size_t nb = n / 10 > 3 ? n / 10 : 3;
    if (nb > n) nb = n;
    double b = 0, mx = -INFINITY, area = 0, slope = -INFINITY, sum = 0;
    for (size_t i = 0; i < nb; i++) b += x[i];
    b /= nb;
    for (size_t i = 0; i < n; i++) {
        sum += x[i];
        if (x[i] > mx) mx = x[i];
        if (i) {
            area += 0.5 * ((x[i - 1] - b) + (x[i] - b));
            if (x[i] - x[i - 1] > slope) slope = x[i] - x[i - 1];
        }
    }
    f[0] = mx; f[1] = mx - b; f[2] = (mx - b) / (fabs(b) + 1e-9);
    f[3] = area / fs; f[4] = n > 1 ? slope * fs : 0; f[5] = sum / n;
}

/* Simpangan baku beda-sampel (ddof = 0). */
double roughness(const double *x, size_t n) {
    double m = 0, s = 0;
    for (size_t i = 1; i < n; i++) m += x[i] - x[i - 1];
    m /= (n - 1);
    for (size_t i = 1; i < n; i++) { double d = x[i] - x[i - 1] - m; s += d * d; }
    return sqrt(s / (n - 1));
}
