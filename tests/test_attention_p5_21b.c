/* KUDA P5-21B: full API integration for trusted KV append and shared attention.
 * Fixed FP32 single-head ABI, one command batch or synchronous launches.
 */
#define _POSIX_C_SOURCE 200809L
#include <kuda.h>
#include "batch_api.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GUARD 16u
#define MARK (-1234.5f)
#define REQUIRE(cond) do { if (!(cond)) { \
    fprintf(stderr,"[FAIL] %s:%d: %s\n",__FILE__,__LINE__,#cond); exit(1); \
} } while (0)
#define KU(call) do { CUresult ku_result_=(call);if(ku_result_!=KUDA_SUCCESS) { \
    fprintf(stderr,"[FAIL] %s:%d %s returned %d\n",__FILE__,__LINE__,#call,(int)ku_result_); exit(1); \
} } while (0)

static double now_us(void) {
    struct timespec ts;
    REQUIRE(clock_gettime(CLOCK_MONOTONIC,&ts)==0);
    return (double)ts.tv_sec*1000000.0+(double)ts.tv_nsec/1000.0;
}
static int cmp_double(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static float signal_value(int which,size_t t,size_t d) {
    /* Distinct signals make accidental descriptor rebinding observable. */
    double x=(double)(1u+t*131u+d*17u);
    if(which==0) return (float)(0.45*sin(x*.031)+0.13*cos(x*.077));
    if(which==1) return (float)(0.37*cos(x*.041)-0.11*sin(x*.023));
    return (float)(0.59*sin(x*.067)+0.09*cos(x*.019));
}
static void reference_attention(const float *q,const float *k,const float *v,
                                float *out,unsigned dim,unsigned tokens,unsigned cap) {
    double weights[128];
    const double scale=1.0/sqrt((double)dim);
    for(unsigned t=0;t<tokens;t++) {
        double maxscore=-INFINITY;
        for(unsigned hist=0;hist<=t;hist++) {
            double dot=0;
            for(unsigned j=0;j<dim;j++)
                dot+=(double)q[(size_t)t*dim+j]*k[(size_t)hist*dim+j];
            weights[hist]=dot*scale;
            if(weights[hist]>maxscore) maxscore=weights[hist];
        }
        double z=0;
        for(unsigned hist=0;hist<=t;hist++) {
            weights[hist]=exp(weights[hist]-maxscore);
            z+=weights[hist];
        }
        for(unsigned j=0;j<dim;j++) {
            double acc=0;
            for(unsigned hist=0;hist<=t;hist++)
                acc+=weights[hist]*(double)v[(size_t)hist*dim+j];
            out[(size_t)t*dim+j]=(float)(acc/z);
        }
    }
    (void)cap;
}
static void launch_sequence(CUcontext ctx,CUfunction append,CUfunction decode,
                            CUdeviceptr *d,unsigned dim,unsigned tokens,unsigned cap,
                            int grouped) {
    /* d = Q, K input, V input, K cache, V cache, output */
    uint32_t width=dim,length=cap,reserved=0;
    if(grouped) KU(kuda_vk_batch_begin(ctx));
    for(uint32_t token=0;token<tokens;token++) {
        void *append_params[]={&d[1],&d[2],&d[3],&d[4],
                               &width,&token,&length,&reserved};
        void *decode_params[]={&d[0],&d[3],&d[4],&d[5],
                               &width,&token,&length,&reserved};
        KU(kuLaunchKernel(append,(dim+63u)/64u,1,1,64,1,1,0,NULL,append_params,NULL));
        KU(kuLaunchKernel(decode,1,1,1,64,1,1,0,NULL,decode_params,NULL));
    }
    if(grouped) KU(kuda_vk_batch_end(ctx));
}
static void negative_cases(CUfunction append,CUfunction decode,
                           CUdeviceptr *d,unsigned dim,unsigned cap) {
    uint32_t width=dim,token=cap,length=cap,reserved=0;
    void *a[]={&d[1],&d[2],&d[3],&d[4],&width,&token,&length,&reserved};
    void *b[]={&d[0],&d[3],&d[4],&d[5],&width,&token,&length,&reserved};
    REQUIRE(kuLaunchKernel(append,(dim+63u)/64u,1,1,64,1,1,0,NULL,a,NULL)==KUDA_ERROR_INVALID_VALUE);
    REQUIRE(kuLaunchKernel(decode,1,1,1,64,1,1,0,NULL,b,NULL)==KUDA_ERROR_INVALID_VALUE);
    token=0;
    width=129;
    REQUIRE(kuLaunchKernel(decode,1,1,1,64,1,1,0,NULL,b,NULL)==KUDA_ERROR_INVALID_VALUE);
    width=dim;
    REQUIRE(kuLaunchKernel(decode,2,1,1,64,1,1,0,NULL,b,NULL)==KUDA_ERROR_INVALID_VALUE);
    length=129;
    REQUIRE(kuLaunchKernel(decode,1,1,1,64,1,1,0,NULL,b,NULL)==KUDA_ERROR_INVALID_VALUE);
}
static void one_case(CUcontext ctx,const char *device,int grouped,
                     unsigned dim,unsigned tokens,unsigned samples) {
    const unsigned cap=tokens+3u; /* unused KV slots must remain unchanged */
    REQUIRE(cap<=128u && (dim==16u || dim==64u || dim==128u));
    size_t n=(size_t)cap*dim,nall=n+GUARD,bytes=nall*sizeof(float);
    float *h[6],*got[6],*expected=malloc(bytes);
    REQUIRE(expected!=NULL);
    CUdeviceptr d[6]={0};
    for(unsigned i=0;i<6;i++) {
        h[i]=malloc(bytes);got[i]=malloc(bytes);
        REQUIRE(h[i]!=NULL && got[i]!=NULL);
        for(size_t j=0;j<nall;j++) h[i][j]=MARK;
        KU(kuMemAlloc(&d[i],bytes));
    }
    for(unsigned t=0;t<tokens;t++)
        for(unsigned j=0;j<dim;j++) {
            size_t idx=(size_t)t*dim+j;
            h[0][idx]=signal_value(0,t,j);
            h[1][idx]=signal_value(1,t,j);
            h[2][idx]=signal_value(2,t,j);
        }
    for(size_t i=0;i<nall;i++)expected[i]=MARK;
    reference_attention(h[0],h[1],h[2],expected,dim,tokens,cap);
    for(unsigned i=0;i<6;i++) KU(kuMemcpyHtoD(d[i],h[i],bytes));
    CUmodule append_module=NULL,attention_module=NULL;
    CUfunction append=NULL,decode=NULL;
    KU(kuModuleLoad(&append_module,"kv_append.spv"));
    KU(kuModuleLoad(&attention_module,"attention_shared.spv"));
    KU(kuModuleGetFunction(&append,append_module,"kv_append"));
    KU(kuModuleGetFunction(&decode,attention_module,"attention_shared"));
    negative_cases(append,decode,d,dim,cap);
    double *times=malloc(samples*sizeof(*times));
    REQUIRE(times!=NULL);
    for(unsigned rep=0;rep<samples;rep++) {
        /* Input remains fixed; reset the output and caches before each repetition. */
        for(unsigned i=3;i<6;i++)KU(kuMemcpyHtoD(d[i],h[i],bytes));
        double t0=now_us();
        launch_sequence(ctx,append,decode,d,dim,tokens,cap,grouped);
        times[rep]=now_us()-t0;
    }
    for(unsigned i=0;i<6;i++)KU(kuMemcpyDtoH(got[i],d[i],bytes));
    double max_error=0;
    for(size_t i=0;i<nall;i++) {
        for(unsigned b=0;b<3;b++) REQUIRE(got[b][i]==h[b][i]);
        float cache_k=i<(size_t)tokens*dim?h[1][i]:MARK;
        float cache_v=i<(size_t)tokens*dim?h[2][i]:MARK;
        REQUIRE(got[3][i]==cache_k);
        REQUIRE(got[4][i]==cache_v);
        if(i<(size_t)tokens*dim) {
            double error=fabs((double)got[5][i]-(double)expected[i]);
            if(error>max_error)max_error=error;
            REQUIRE(error<2e-4);
        } else REQUIRE(got[5][i]==MARK);
    }
    qsort(times,samples,sizeof(times[0]),cmp_double);
    double p50=times[samples/2];
    double p95=times[(samples-1u)*95u/100u];
    printf("KUDA_ATTN_RESULT device=%s mode=%s dim=%u tokens=%u samples=%u "
           "dispatches=%u submit_wait_p50_us=%.3f submit_wait_p95_us=%.3f "
           "per_token_us=%.3f max_abs_error=%.9g cache_ok=1 guard_ok=1\n",
           device,grouped?"grouped":"sync",dim,tokens,samples,2u*tokens,
           p50,p95,p50/(double)tokens,max_error);
    fflush(stdout);
    KU(kuModuleUnload(attention_module));
    KU(kuModuleUnload(append_module));
    for(unsigned i=0;i<6;i++) {
        KU(kuMemFree(d[i]));free(h[i]);free(got[i]);
    }
    free(times);free(expected);
}
int main(int argc,char **argv) {
    REQUIRE(argc==3);
    const char *device=argv[1];
    REQUIRE(strcmp(argv[2],"grouped")==0 || strcmp(argv[2],"sync")==0);
    int grouped=strcmp(argv[2],"grouped")==0;
    unsigned samples=1;
    const char *env=getenv("KUDA_ATTN_SAMPLES");
    if(env) {char *end=NULL;unsigned long x=strtoul(env,&end,10);
        REQUIRE(*end=='\0' && x>=1u && x<=21u);samples=(unsigned)x;}
    KU(kuInit(0));
    CUdevice dev;CUcontext ctx;char name[256];
    KU(kuDeviceGet(&dev,0)); KU(kuDeviceGetName(name,sizeof(name),dev));
    REQUIRE(strstr(name,device)!=NULL);
    KU(kuCtxCreate(&ctx,0,dev));
    const unsigned dims[]={16u,64u,128u};
    const unsigned tokens[]={1u,7u,33u,65u};
    for(size_t i=0;i<sizeof(dims)/sizeof(dims[0]);i++)
        for(size_t j=0;j<sizeof(tokens)/sizeof(tokens[0]);j++)
            one_case(ctx,device,grouped,dims[i],tokens[j],samples);
    KU(kuCtxDestroy(ctx));
    printf("[PASS] %s %s 12 KUDA Attention/KV cases and parameter checks\n",device,argv[2]);
    return 0;
}
