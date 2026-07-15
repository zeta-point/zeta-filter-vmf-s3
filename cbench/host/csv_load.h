/* csv_load.h — loader for the reference.csv verification contract. */
#ifndef CSV_LOAD_H
#define CSV_LOAD_H

#define CSV_COLS 36

typedef struct {
    int n;
    double *data;   /* n x CSV_COLS, row-major */
} csv_t;

/* column offsets */
enum {
    C_T = 0, C_W = 1, C_A = 4, C_M = 7, C_QT = 10,
    C_QQ = 14, C_KOBS = 18, C_ZQ = 19, C_ZK = 23,
    C_MQ = 24, C_DQ = 28, C_KQ = 32
};

int  csv_load(const char *path, csv_t *out);
void csv_free(csv_t *c);

#endif
