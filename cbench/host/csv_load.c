#include "csv_load.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int csv_load(const char *path, csv_t *out)
{
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); return -1; }

    char line[8192];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }  /* header */

    int cap = 4096, n = 0;
    /* explicit casts keep this file compilable as C++ for the ops build */
    double *data = (double *)malloc((size_t)cap * CSV_COLS * sizeof(double));
    while (fgets(line, sizeof line, fp)) {
        if (n == cap) {
            cap *= 2;
            data = (double *)realloc(data, (size_t)cap * CSV_COLS * sizeof(double));
        }
        char *p = line;
        for (int c = 0; c < CSV_COLS; c++) {
            data[(size_t)n * CSV_COLS + c] = strtod(p, &p);
            if (*p == ',') p++;
        }
        n++;
    }
    fclose(fp);
    out->n = n;
    out->data = data;
    return 0;
}

void csv_free(csv_t *c)
{
    free(c->data);
    c->data = NULL;
    c->n = 0;
}
