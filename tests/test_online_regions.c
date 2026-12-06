/* KUDA P5-24: FP32 online KV growth, CPU-fed tokens vs preloaded sequence.
 * Verified P5-23 packed-buffer backend and P5-20 shaders are reused verbatim.
 * Not an end-to-end autoregressive model: Q/K/V inputs originate on the CPU.
 */
#define _POSIX_C_SOURCE 200809L
#include <kuda.h>
#include "batch_api.h"
#include "d2d_regions_api.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_HEADS 8u
#define ROLES 6u
#define MARK (-1234.5f)
#define GUARD_FLOATS 16u
#define SLOT_ALIGN 4096u
#define GROUP_LIMIT 240u
#define VERIFY_EPS 2.0e-4
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"[FAIL] %s:%d %s\n",__FILE__,__LINE__,#x); exit(1); } } while(0)
#define KU(x) do { CUresult r__=(x); if(r__!=KUDA_SUCCESS){fprintf(stderr,"[FAIL] %s:%d %s: KUDA=%d\n",__FILE__,__LINE__,#x,(int)r__);exit(1);} } while(0)

typedef struct {
    unsigned heads,dim,tokens;
    float *src[MAX_HEADS][3];
    float *ref[MAX_HEADS];
} workload;
typedef struct {
    CUdeviceptr pool;
    CUdeviceptr address[ROLES][MAX_HEADS];
    unsigned capacity;
    size_t slot_bytes,pool_bytes;
} cache_pool;
typedef struct {
    double total,setup,upload,dispatch,migration,readback;
    unsigned batches,grows;
    double error;
} sample_result;

static double now_us(void) {
    struct timespec t;
    CHECK(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return (double)t.tv_sec*1000000.0+(double)t.tv_nsec/1000.0;
}
static int compare_double(const void *x,const void *y) {
    const double a=*(const double *)x,b=*(const double *)y;
    return (a>b)-(a<b);
}
static double quantile(double *v,unsigned n,unsigned percentile) {
    CHECK(n>0);
    double *copy=malloc((size_t)n*sizeof(*copy)); CHECK(copy);
    memcpy(copy,v,(size_t)n*sizeof(*copy));
    qsort(copy,n,sizeof(*copy),compare_double);
    unsigned idx=percentile==50u?n/2u:(n*percentile+99u)/100u-1u;
    double out=copy[idx];free(copy);return out;
}
static float signal_value(unsigned which,unsigned head,unsigned token,unsigned j) {
    double a=1.0+17.0*(double)j+131.0*(double)token+197.0*(double)head;
    if(which==0u)return (float)(0.45*sin(a*0.031)+0.13*cos(a*0.077));
    if(which==1u)return (float)(0.37*cos(a*0.041)-0.11*sin(a*0.023));
    return (float)(0.59*sin(a*0.067)+0.09*cos(a*0.019));
}
static void setup_workload(workload *w,unsigned heads,unsigned dim,unsigned tokens) {
    CHECK(heads<=MAX_HEADS&&heads>0&&dim<=128&&dim>0&&tokens<=128&&tokens>0);
    memset(w,0,sizeof(*w)); w->heads=heads;w->dim=dim;w->tokens=tokens;
    size_t n=(size_t)tokens*dim;
    for(unsigned h=0;h<heads;h++) {
        for(unsigned role=0;role<3u;role++) {
            w->src[h][role]=malloc(n*sizeof(float));CHECK(w->src[h][role]);
            for(unsigned t=0;t<tokens;t++)for(unsigned j=0;j<dim;j++)
                w->src[h][role][(size_t)t*dim+j]=signal_value(role,h,t,j);
        }
        w->ref[h]=malloc(n*sizeof(float));CHECK(w->ref[h]);
        double score[128];
        for(unsigned t=0;t<tokens;t++) {
            double max_score=-INFINITY;
            for(unsigned p=0;p<=t;p++) {
                double dot=0;
                for(unsigned j=0;j<dim;j++)
                    dot+=(double)w->src[h][0][(size_t)t*dim+j] *
                         (double)w->src[h][1][(size_t)p*dim+j];
                score[p]=dot/sqrt((double)dim);
                if(score[p]>max_score)max_score=score[p];
            }
            double sum=0;
            for(unsigned p=0;p<=t;p++){score[p]=exp(score[p]-max_score);sum+=score[p];}
            for(unsigned j=0;j<dim;j++) {
                double v=0;
                for(unsigned p=0;p<=t;p++)
                    v+=score[p]*(double)w->src[h][2][(size_t)p*dim+j];
                w->ref[h][(size_t)t*dim+j]=(float)(v/sum);
            }
        }
    }
}
static void free_workload(workload *w) {
    for(unsigned h=0;h<w->heads;h++) {
        for(unsigned b=0;b<3u;b++)free(w->src[h][b]);
        free(w->ref[h]);
    }
}
static void allocate_pool(cache_pool *p,const workload *w,unsigned capacity) {
    CHECK(capacity<=128u&&capacity>=1u);
    memset(p,0,sizeof(*p));p->capacity=capacity;
    size_t data_bytes=(size_t)capacity*w->dim*sizeof(float);
    CHECK(data_bytes+GUARD_FLOATS*sizeof(float)<=SIZE_MAX-(SLOT_ALIGN-1u));
    p->slot_bytes=(data_bytes+GUARD_FLOATS*sizeof(float)+SLOT_ALIGN-1u)&~(size_t)(SLOT_ALIGN-1u);
    p->pool_bytes=p->slot_bytes*ROLES*w->heads;
    CHECK(p->pool_bytes%sizeof(float)==0);
    KU(kuMemAlloc(&p->pool,p->pool_bytes));
    for(unsigned role=0;role<ROLES;role++)for(unsigned h=0;h<w->heads;h++)
        p->address[role][h]=p->pool+(CUdeviceptr)(((size_t)role*w->heads+h)*p->slot_bytes);
    float *fill=malloc(p->pool_bytes);CHECK(fill);
    for(size_t j=0;j<p->pool_bytes/sizeof(float);j++)fill[j]=MARK;
    KU(kuMemcpyHtoD(p->pool,fill,p->pool_bytes));
    free(fill);
}
static void grow_pool(CUcontext ctx,cache_pool *p,const workload *w) {
    CHECK(p->capacity<128u);
    unsigned next=p->capacity*2u;
    CHECK(next<=128u);
    cache_pool larger;
    allocate_pool(&larger,w,next);
    /* CPU-mapped kuMemcpyDtoD is synchronous in the P5-23 backend. Copy only
     * the logical previous capacity, not the old allocation's padding. */
    size_t bytes=(size_t)p->capacity*w->dim*sizeof(float);
    const char *copy_style=getenv("KUDA_GROW_COPY");
    if(!copy_style || !strcmp(copy_style,"calls")) {
        for(unsigned role=0;role<ROLES;role++)for(unsigned h=0;h<w->heads;h++)
            KU(kuMemcpyDtoD(larger.address[role][h],p->address[role][h],bytes));
    } else if(!strcmp(copy_style,"regions")) {
        kuda_vk_d2d_region regions[ROLES*MAX_HEADS];
        size_t count=0;
        for(unsigned role=0;role<ROLES;role++)for(unsigned h=0;h<w->heads;h++) {
            size_t slot=(size_t)role*w->heads+h;
            regions[count++]=(kuda_vk_d2d_region){
                .src_offset=slot*p->slot_bytes,
                .dst_offset=slot*larger.slot_bytes,.bytes=bytes};
        }
        CHECK(count==(size_t)ROLES*w->heads);
        KU(kuda_vk_d2d_regions(ctx,larger.pool,p->pool,regions,count));
    } else CHECK(0);
    CUdeviceptr stale=p->pool;
    KU(kuMemFree(stale));
    unsigned char probe=0;
    CHECK(kuMemcpyDtoH(&probe,stale,1u)==KUDA_ERROR_INVALID_VALUE);
    *p=larger;
}
static void launch_pair(CUfunction append,CUfunction attention,const cache_pool *p,
                        unsigned head,unsigned dim,unsigned token) {
    uint32_t width=dim,step=token,capacity=p->capacity,reserved=0;
    CUdeviceptr k=p->address[1][head],v=p->address[2][head];
    CUdeviceptr kc=p->address[3][head],vc=p->address[4][head];
    CUdeviceptr q=p->address[0][head],out=p->address[5][head];
    void *ap[]={&k,&v,&kc,&vc,&width,&step,&capacity,&reserved};
    void *dp[]={&q,&kc,&vc,&out,&width,&step,&capacity,&reserved};
    KU(kuLaunchKernel(append,(dim+63u)/64u,1,1,64,1,1,0,NULL,ap,NULL));
    KU(kuLaunchKernel(attention,1,1,1,64,1,1,0,NULL,dp,NULL));
}
static double check_results(const workload *w,const cache_pool *p) {
    double max_abs=0;
    float *received=malloc(p->slot_bytes);CHECK(received);
    size_t limit=(size_t)p->slot_bytes/sizeof(float);
    const size_t live=(size_t)w->tokens*w->dim;
    for(unsigned role=0;role<ROLES;role++)for(unsigned h=0;h<w->heads;h++) {
        KU(kuMemcpyDtoH(received,p->address[role][h],p->slot_bytes));
        for(size_t i=0;i<limit;i++) {
            if(i>=live) {CHECK(received[i]==MARK);continue;}
            float wanted;
            if(role<3u)wanted=w->src[h][role][i];
            else if(role==3u)wanted=w->src[h][1][i];
            else if(role==4u)wanted=w->src[h][2][i];
            else wanted=w->ref[h][i];
            if(role==5u) {
                double err=fabs((double)received[i]-(double)wanted);
                CHECK(err<=VERIFY_EPS);
                if(err>max_abs)max_abs=err;
            } else CHECK(received[i]==wanted);
        }
    }
    free(received);return max_abs;
}
static sample_result one_sample(CUcontext ctx,CUfunction append,CUfunction attention,
                                const workload *w,const char *policy) {
    const int growing=strcmp(policy,"online_grow")==0;
    const int preloaded=strcmp(policy,"preloaded_fixed")==0;
    CHECK(growing||preloaded||strcmp(policy,"online_fixed")==0);
    sample_result r={0};cache_pool p;
    double t0=now_us(),ts=now_us();
    allocate_pool(&p,w,growing?8u:128u);
    r.setup=now_us()-ts;
    if(preloaded) {
        double s=now_us();
        for(unsigned h=0;h<w->heads;h++)for(unsigned role=0;role<3u;role++)
            KU(kuMemcpyHtoD(p.address[role][h],w->src[h][role],
                            (size_t)w->tokens*w->dim*sizeof(float)));
        r.upload+=now_us()-s;
        s=now_us();
        unsigned in_group=0;
        KU(kuda_vk_batch_begin(ctx));
        for(unsigned token=0;token<w->tokens;token++)for(unsigned h=0;h<w->heads;h++) {
            launch_pair(append,attention,&p,h,w->dim,token);
            in_group+=2u;
            if(in_group==GROUP_LIMIT) {
                KU(kuda_vk_batch_end(ctx));r.batches++;in_group=0;
                if(token+1u<w->tokens||h+1u<w->heads)KU(kuda_vk_batch_begin(ctx));
            }
        }
        if(in_group){KU(kuda_vk_batch_end(ctx));r.batches++;}
        r.dispatch+=now_us()-s;
        CHECK(r.batches==(2u*w->heads*w->tokens+GROUP_LIMIT-1u)/GROUP_LIMIT);
    } else {
        for(unsigned token=0;token<w->tokens;token++) {
            if(token==p.capacity) {
                double s=now_us();grow_pool(ctx,&p,w);
                r.migration+=now_us()-s;r.grows++;
            }
            double s=now_us();
            for(unsigned h=0;h<w->heads;h++)for(unsigned role=0;role<3u;role++)
                KU(kuMemcpyHtoD(p.address[role][h]+(CUdeviceptr)((size_t)token*w->dim*sizeof(float)),
                        w->src[h][role]+(size_t)token*w->dim,
                        (size_t)w->dim*sizeof(float)));
            r.upload+=now_us()-s;
            s=now_us();
            KU(kuda_vk_batch_begin(ctx));
            for(unsigned h=0;h<w->heads;h++)launch_pair(append,attention,&p,h,w->dim,token);
            KU(kuda_vk_batch_end(ctx));
            r.dispatch+=now_us()-s;r.batches++;
        }
        CHECK(r.batches==w->tokens);
        CHECK(r.grows==(growing?(w->tokens>64u?4u:w->tokens>32u?3u:w->tokens>16u?2u:w->tokens>8u?1u:0u):0u));
    }
    double s=now_us();
    float *last=malloc((size_t)w->tokens*w->dim*sizeof(float));CHECK(last);
    for(unsigned h=0;h<w->heads;h++)
        KU(kuMemcpyDtoH(last,p.address[5][h],(size_t)w->tokens*w->dim*sizeof(float)));
    free(last);
    r.readback=now_us()-s;
    r.total=now_us()-t0;
    r.error=check_results(w,&p);
    CHECK(kuMemFree(p.pool+((CUdeviceptr)p.slot_bytes))==KUDA_ERROR_INVALID_VALUE);
    unsigned char over[4]={0};
    CHECK(kuMemcpyHtoD(p.pool+(CUdeviceptr)p.pool_bytes-3u,over,4u)==KUDA_ERROR_INVALID_VALUE);
    KU(kuMemFree(p.pool));
    return r;
}
static int shape_selected(const char *set,unsigned h,unsigned d,unsigned t) {
    if(!strcmp(set,"all"))return 1;
    CHECK(!strcmp(set,"bench"));
    return (h==1u&&d==16u&&t==9u)||(h==4u&&d==64u&&t==65u)||
           (h==8u&&d==128u&&t==127u);
}
static void run_case(CUcontext ctx,CUfunction ap,CUfunction dec,
                     const char *gpu,const char *policy,unsigned h,unsigned d,
                     unsigned t,unsigned samples) {
    workload w;setup_workload(&w,h,d,t);
    double *total=malloc(samples*sizeof(double)),*setup=malloc(samples*sizeof(double));
    double *upload=malloc(samples*sizeof(double)),*dispatch=malloc(samples*sizeof(double));
    double *migration=malloc(samples*sizeof(double)),*readback=malloc(samples*sizeof(double));
    CHECK(total&&setup&&upload&&dispatch&&migration&&readback);
    unsigned batches=0,grows=0;double max_abs=0;
    for(unsigned i=0;i<samples;i++) {
        sample_result r=one_sample(ctx,ap,dec,&w,policy);
        total[i]=r.total;setup[i]=r.setup;upload[i]=r.upload;
        dispatch[i]=r.dispatch;migration[i]=r.migration;readback[i]=r.readback;
        if(r.error>max_abs)max_abs=r.error;
        batches=r.batches;grows=r.grows;
    }
    printf("KUDA_ONLINE_RESULT device=%s policy=%s heads=%u dim=%u tokens=%u "
           "samples=%u dispatches=%u batches=%u grows=%u "
           "setup_p50_us=%.3f upload_p50_us=%.3f dispatch_p50_us=%.3f "
           "migration_p50_us=%.3f readback_p50_us=%.3f total_p50_us=%.3f "
           "total_p95_us=%.3f max_abs_error=%.9g cache_ok=1 guard_ok=1\n",
           gpu,policy,h,d,t,samples,2u*h*t,batches,grows,
           quantile(setup,samples,50),quantile(upload,samples,50),
           quantile(dispatch,samples,50),quantile(migration,samples,50),
           quantile(readback,samples,50),quantile(total,samples,50),
           quantile(total,samples,95),max_abs);
    fflush(stdout);
    free(total);free(setup);free(upload);free(dispatch);free(migration);free(readback);
    free_workload(&w);
}
int main(int argc,char **argv) {
    CHECK(argc==2 || argc==3);
    const char *expected_device=argc==3?argv[1]:getenv("KUDA_EXPECT_DEVICE");
    const char *policy=argv[argc-1];
    CHECK(!strcmp(policy,"online_fixed")||!strcmp(policy,"online_grow")||
          !strcmp(policy,"preloaded_fixed"));
    const char *set=getenv("KUDA_ONLINE_CASES");if(!set)set="all";
    CHECK(!strcmp(set,"all")||!strcmp(set,"bench"));
    unsigned samples=1u;
    const char *str=getenv("KUDA_ONLINE_SAMPLES");
    if(str) {
        char *end=NULL;unsigned long number=strtoul(str,&end,10);
        CHECK(*end=='\0'&&number>=1ul&&number<=11ul);samples=(unsigned)number;
    }
    KU(kuInit(0));CUdevice device;CUcontext ctx;char name[256];
    KU(kuDeviceGet(&device,0));KU(kuDeviceGetName(name,(int)sizeof(name),device));
    if(expected_device && *expected_device) CHECK(strstr(name,expected_device));
    char gpu_label[256];snprintf(gpu_label,sizeof(gpu_label),"%s",name);
    for(char *p=gpu_label;*p;p++) if(*p==' '||*p=='/'||*p=='('||*p==')') *p='_';
    KU(kuCtxCreate(&ctx,0,device));
    CUmodule ma,md;CUfunction append,decode;
    KU(kuModuleLoad(&ma,"kv_append.spv"));
    KU(kuModuleLoad(&md,"attention_shared.spv"));
    KU(kuModuleGetFunction(&append,ma,"kv_append"));
    KU(kuModuleGetFunction(&decode,md,"attention_shared"));
    unsigned headset[]={1u,4u,8u},dims[]={16u,64u,128u},tokens[]={9u,65u,127u};
    unsigned cases=0;
    for(unsigned h=0;h<sizeof(headset)/sizeof(headset[0]);h++)
        for(unsigned d=0;d<sizeof(dims)/sizeof(dims[0]);d++)
            for(unsigned t=0;t<sizeof(tokens)/sizeof(tokens[0]);t++)
                if(shape_selected(set,headset[h],dims[d],tokens[t])) {
                    run_case(ctx,append,decode,gpu_label,policy,
                             headset[h],dims[d],tokens[t],samples);cases++;
                }
    CHECK(cases==(!strcmp(set,"all")?27u:3u));
    KU(kuModuleUnload(md));KU(kuModuleUnload(ma));KU(kuCtxDestroy(ctx));
    printf("[PASS] %s %s cases=%u online_cache_reference=valid\n",gpu_label,policy,cases);
    return 0;
}
