#ifndef NB_H
#define NB_H
#define NB_FEATURES 6
#define NB_CLASSES 2
#define NB_MAX_ROWS 10000
typedef struct { double x[NB_FEATURES]; int y; } Sample;
typedef struct {
    double mean[NB_CLASSES][NB_FEATURES];
    double var[NB_CLASSES][NB_FEATURES];
    double prior[NB_CLASSES];
    int trained;
} GaussianNB;
int csv_load(const char *path, Sample *samples, int capacity, int require_label);
void nb_train(GaussianNB *model, const Sample *samples, int count);
void nb_predict_proba(const GaussianNB *model, const double x[NB_FEATURES], double p[NB_CLASSES]);
int nb_predict(const GaussianNB *model, const double x[NB_FEATURES]);
void nb_evaluate(const GaussianNB *model, const Sample *samples, int count,
                 int *tn, int *fp, int *fn, int *tp);
#endif
