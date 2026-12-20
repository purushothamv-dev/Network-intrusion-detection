#include "nb.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void report(const GaussianNB *m,const Sample *s,int n) {
    int tn,fp,fn,tp; double a,p,r,f;
    nb_evaluate(m,s,n,&tn,&fp,&fn,&tp);
    a=(double)(tn+tp)/n; p=tp+fp?(double)tp/(tp+fp):0;
    r=tp+fn?(double)tp/(tp+fn):0; f=p+r?2*p*r/(p+r):0;
    printf("Rows evaluated: %d\nAccuracy: %.4f\nPrecision: %.4f\nRecall: %.4f\nF1: %.4f\n",n,a,p,r,f);
    printf("Confusion matrix (actual rows, predicted columns)\n                 BENIGN  SUSPICIOUS\nBENIGN            %6d  %10d\nSUSPICIOUS        %6d  %10d\n",tn,fp,fn,tp);
}
static int load(const char *path,Sample *s,int labels) {
    int n=csv_load(path,s,NB_MAX_ROWS,labels);
    if(n<=0) fprintf(stderr,"No usable rows loaded from %s\n",path);
    return n;
}
int main(int argc,char **argv) {
    Sample *data=(Sample*)calloc(NB_MAX_ROWS,sizeof(Sample)), *train=NULL;
    GaussianNB model; int n;
    if(argc!=3 || (strcmp(argv[1],"train") && strcmp(argv[1],"evaluate") && strcmp(argv[1],"predict"))) {
        fprintf(stderr,"Usage: %s train|evaluate|predict <csv>\n",argv[0]); free(data); return 1;
    }
    if(!data) return 2;
    if(!strcmp(argv[1],"predict")) {
        train=(Sample*)calloc(NB_MAX_ROWS,sizeof(Sample));
        int nt=load("data/network_flows.csv",train,1);
        n=load(argv[2],data,0);
        if(nt<1 || n<1) { free(train); free(data); return 2; }
        nb_train(&model,train,nt);
        if(!model.trained) { free(train); free(data); return 2; }
        puts("row,predicted_label,benign_probability,suspicious_probability");
        for(int i=0;i<n;i++) {
            double p[2]; nb_predict_proba(&model,data[i].x,p);
            printf("%d,%s,%.5f,%.5f\n",i+1,p[1]>=p[0]?"SUSPICIOUS":"BENIGN",p[0],p[1]);
        }
        free(train);
    } else {
        n=load(argv[2],data,1); if(n<2) { free(data); return 2; }
        if(!strcmp(argv[1],"train")) {
            int split=(int)(n*0.8);
            train=(Sample*)calloc((size_t)split,sizeof(Sample));
            if(!train) { free(data); return 2; }
            memcpy(train,data,(size_t)split*sizeof(Sample));
            nb_train(&model,train,split);
            printf("Rows: %d | Train: %d | Test: %d\n",n,split,n-split);
            puts("Gaussian Naive Bayes trained successfully.");
            report(&model,data+split,n-split); free(train);
        } else { nb_train(&model,data,n); report(&model,data,n); }
    }
    free(data); return 0;
}
