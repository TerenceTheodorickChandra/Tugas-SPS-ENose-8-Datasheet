/* CLI: sps_enose <masukan.csv> <fs> <keluaran.csv>
 * Masukan: CSV satu baris header, semua kolom numerik. Fitur dicetak ke stdout. */
#include "sps_enose.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXCOL 128
#define MAXLINE 65536

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "pemakaian: sps_enose <masukan.csv> <fs> <keluaran.csv>\n"); return 1; }
    double fs = atof(argv[2]);
    FILE *fp = fopen(argv[1], "r");
    if (!fp) { perror("masukan"); return 1; }
    static char line[MAXLINE];
    char *names[MAXCOL]; size_t nc = 0, n = 0, cap = 1024;
    if (!fgets(line, MAXLINE, fp)) return 1;
    for (char *tok = strtok(line, ",\r\n"); tok && nc < MAXCOL; tok = strtok(NULL, ",\r\n"))
        names[nc++] = strdup(tok);
    double *col[MAXCOL];
    for (size_t j = 0; j < nc; j++) col[j] = malloc(cap * sizeof(double));
    while (fgets(line, MAXLINE, fp)) {
        if (line[0] == '\n' || line[0] == '\r') continue;
        if (n == cap) { cap *= 2; for (size_t j = 0; j < nc; j++) col[j] = realloc(col[j], cap * sizeof(double)); }
        char *p = line;
        for (size_t j = 0; j < nc; j++) { col[j][n] = strtod(p, &p); if (*p == ',') p++; }
        n++;
    }
    fclose(fp);
    double *out[MAXCOL];
    printf("kanal,spike,rho,max,dR,rel,area,slope,mean\n");
    for (size_t j = 0; j < nc; j++) {
        double f[6];
        out[j] = malloc(n * sizeof(double));
        size_t sp = process_channel(col[j], n, fs, out[j]);
        features(col[j], n, fs, f);
        printf("%s,%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", names[j], sp,
               roughness(out[j], n) / roughness(col[j], n), f[0], f[1], f[2], f[3], f[4], f[5]);
    }
    FILE *fo = fopen(argv[3], "w");
    for (size_t j = 0; j < nc; j++) fprintf(fo, "%s%s", names[j], j + 1 < nc ? "," : "\n");
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < nc; j++) fprintf(fo, "%.12e%s", out[j][i], j + 1 < nc ? "," : "\n");
    fclose(fo);
    return 0;
}
