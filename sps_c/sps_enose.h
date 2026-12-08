/* Inti pemrosesan sinyal e-nose (setara app.py dan sps_rust):
 * Hampel (k, t) -> Butterworth orde-2 lolos-rendah fasa nol (filtfilt) -> ekstraksi fitur. */
#ifndef SPS_ENOSE_H
#define SPS_ENOSE_H
#include <stddef.h>

size_t hampel(const double *x, size_t n, size_t k, double t, double *y, int *flags);
void butter2_lowpass(double fc, double fs, double b[3], double a[3]);
int filtfilt2(const double b[3], const double a[3], const double *x, size_t n, double *y);
size_t process_channel(const double *x, size_t n, double fs, double *y);
void features(const double *x, size_t n, double fs, double f[6]);
double roughness(const double *x, size_t n);

#endif
