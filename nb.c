#include "nb.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VAR_FLOOR 1e-6
#define PI_VALUE 3.14159265358979323846

static int parse_line(char *line, double *v, int labelled) {
    int expected = labelled ? NB_FEATURES + 1 : NB_FEATURES, i = 0;
    char *tok = strtok(line, ",\r\n");
    while (tok && i < expected) {
        char *end = NULL;
        while (isspace((unsigned char)*tok)) tok++;
        if (!*tok) return 0;
        v[i] = strtod(tok, &end);
        while (end && isspace((unsigned char)*end)) end++;
        if (end == tok || (end && *end) || !isfinite(v[i])) return 0;
        tok = strtok(NULL, ",\r\n"); i++;
    }
    return i == expected && tok == NULL;
}
int csv_load(const char *path, Sample *s, int cap, int labelled) {
    FILE *f = fopen(path, "r"); char line[1024]; int n = 0;
    if (!f) { fprintf(stderr, "Cannot open CSV: %s\n", path); return -1; }
    if (!fgets(line, sizeof line, f)) { fclose(f); return -1; }
    while (fgets(line, sizeof line, f)) {
        double v[NB_FEATURES + 1];
        if (n >= cap || !parse_line(line, v, labelled)) {
            fprintf(stderr, "Invalid or oversized CSV at data row %d\n", n + 1);
            fclose(f); return -1;
        }
        for (int j=0;j<NB_FEATURES;j++) s[n].x[j]=v[j];
        s[n].y = labelled ? (int)v[NB_FEATURES] : -1;
        if (labelled && v[NB_FEATURES] != 0.0 && v[NB_FEATURES] != 1.0) {
            fprintf(stderr, "Label must be 0 or 1 at data row %d\n", n+1);
            fclose(f); return -1;
        }
        n++;
    }
    fclose(f); return n;
}
void nb_train(GaussianNB *m, const Sample *s, int n) {
    double m2[NB_CLASSES][NB_FEATURES]={{0}}; int seen[NB_CLASSES]={0};
    memset(m,0,sizeof(*m)); if(n<=0) return;
    for(int i=0;i<n;i++) {
        int c=s[i].y; if(c<0 || c>=NB_CLASSES) return;
        seen[c]++;
        for(int j=0;j<NB_FEATURES;j++) {
            double d=s[i].x[j]-m->mean[c][j];
            m->mean[c][j]+=d/seen[c];
            m2[c][j]+=d*(s[i].x[j]-m->mean[c][j]);
        }
    }
    for(int c=0;c<NB_CLASSES;c++) {
        if(!seen[c]) return;
        m->prior[c]=(double)seen[c]/n;
        for(int j=0;j<NB_FEATURES;j++) {
            m->var[c][j]=m2[c][j]/seen[c];
            if(m->var[c][j]<VAR_FLOOR) m->var[c][j]=VAR_FLOOR;
        }
    }
    m->trained=1;
}
void nb_predict_proba(const GaussianNB *m,const double *x,double *p) {
    double lp[2], mx, total;
    if(!m || !m->trained) { p[0]=p[1]=0.5; return; }
    for(int c=0;c<2;c++) {
        lp[c]=log(m->prior[c]);
        for(int j=0;j<NB_FEATURES;j++) {
            double v=m->var[c][j], d=x[j]-m->mean[c][j];
            lp[c]+=-0.5*log(2.0*PI_VALUE*v)-(d*d)/(2.0*v);
        }
    }
    mx=lp[0]>lp[1]?lp[0]:lp[1];
    p[0]=exp(lp[0]-mx); p[1]=exp(lp[1]-mx);
    total=p[0]+p[1]; p[0]/=total; p[1]/=total;
}
int nb_predict(const GaussianNB *m,const double *x) {
    double p[2]; nb_predict_proba(m,x,p); return p[1]>=p[0]?1:0;
}
void nb_evaluate(const GaussianNB *m,const Sample *s,int n,int *tn,int *fp,int *fn,int *tp) {
    *tn=*fp=*fn=*tp=0;
    for(int i=0;i<n;i++) {
        int q=nb_predict(m,s[i].x);
        if(s[i].y==0 && q==0) ++*tn;
        else if(s[i].y==0 && q==1) ++*fp;
        else if(s[i].y==1 && q==0) ++*fn;
        else if(s[i].y==1 && q==1) ++*tp;
    }
}
