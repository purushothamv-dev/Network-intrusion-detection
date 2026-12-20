#include "../src/nb.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    Sample s[8]={
      {{1,10,2,0,1,.2},0},{{1.2,11,2.1,0,1,.25},0},
      {{.8,9,1.9,0,2,.22},0},{{1.1,10.5,2.2,0,1,.18},0},
      {{8,100,40,12,18,.9},1},{{9,110,45,15,20,.95},1},
      {{7.5,95,38,10,16,.88},1},{{8.5,105,42,14,19,.92},1}
    };
    GaussianNB m; double benign[NB_FEATURES]={1,10.2,2,0,1,.2};
    double suspicious[NB_FEATURES]={8.2,103,41,13,18,.91},p[2];
    int tn,fp,fn,tp;
    nb_train(&m,s,8); assert(m.trained);
    nb_predict_proba(&m,benign,p);
    assert(fabs(p[0]+p[1]-1.0)<1e-9);
    assert(p[0]>p[1]); assert(nb_predict(&m,benign)==0);
    assert(nb_predict(&m,suspicious)==1);
    nb_evaluate(&m,s,8,&tn,&fp,&fn,&tp);
    assert(tn==4 && tp==4 && fp==0 && fn==0);
    puts("All 6 assertions passed."); return 0;
}
