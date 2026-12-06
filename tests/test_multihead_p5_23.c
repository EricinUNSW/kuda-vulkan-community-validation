/* KUDA P5-23: same-binary comparison of 6*heads allocations vs one
 * aligned, contiguous multi-head buffer, on the 9-kernel KUDA backend.
 * Both use the *same* SPIR-V and the *same* CUDA-style launch parameters.
 * Packed layout: [Q heads][K heads][V heads][Kcache heads][Vcache heads]
 * [Output heads], with 4096-byte aligned head regions and canaries.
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
#define SLOT_ALIGNMENT 4096u
#define GROUP_LIMIT 240u  /* below backend's fixed 256-dispatch capacity */
#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr,"[FAIL] %s:%d %s\n", __FILE__,__LINE__,#x); exit(1); \
} } while (0)
#define KU(x) do { CUresult r__=(x); if (r__!=KUDA_SUCCESS) { \
    fprintf(stderr,"[FAIL] %s:%d %s: CUresult=%d\n", \
      __FILE__,__LINE__,#x,(int)r__); exit(1); \
} } while (0)

typedef struct head_state {
    CUdeviceptr dev[6];      /* Q,K,V,Kcache,Vcache,O */
    float *host[6];
    float *got[6];
    float *reference;
} head_state;

static double now_us(void) {
    struct timespec t;
    CHECK(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return (double)t.tv_sec*1e6+(double)t.tv_nsec*1e-3;
}
static int cmp_double(const void *pa,const void *pb) {
    double a=*(const double *)pa,b=*(const double *)pb;
    return (a>b)-(a<b);
}
static float signal_value(unsigned which,unsigned head,unsigned token,unsigned j) {
    double a=1.0+17.0*(double)j+131.0*(double)token+197.0*(double)head;
    if(which==0u) return (float)(0.45*sin(a*0.031)+0.13*cos(a*0.077));
    if(which==1u) return (float)(0.37*cos(a*0.041)-0.11*sin(a*0.023));
    return (float)(0.59*sin(a*0.067)+0.09*cos(a*0.019));
}
static void make_reference(head_state *h,unsigned dim,unsigned tokens) {
    double score[128];
    for(unsigned t=0;t<tokens;t++) {
        double max_score=-INFINITY;
        for(unsigned previous=0;previous<=t;previous++) {
            double dot=0;
            for(unsigned d=0;d<dim;d++)
                dot+=(double)h->host[0][(size_t)t*dim+d]*
                     (double)h->host[1][(size_t)previous*dim+d];
            score[previous]=dot/sqrt((double)dim);
            if(score[previous]>max_score)max_score=score[previous];
        }
        double sum=0;
        for(unsigned previous=0;previous<=t;previous++) {
            score[previous]=exp(score[previous]-max_score);
            sum+=score[previous];
        }
        for(unsigned d=0;d<dim;d++) {
            double total=0;
            for(unsigned previous=0;previous<=t;previous++)
                total+=score[previous]*(double)h->host[2][(size_t)previous*dim+d];
            h->reference[(size_t)t*dim+d]=(float)(total/sum);
        }
    }
}
static unsigned run_chain(CUcontext ctx,CUfunction append,CUfunction decode,
                          head_state *head,unsigned heads,unsigned dim,
                          unsigned tokens,unsigned capacity,int grouped) {
    uint32_t width=dim,cap=capacity,reserved=0;
    unsigned recorded=0,batches=0;
    if(grouped)KU(kuda_vk_batch_begin(ctx));
    for(uint32_t t=0;t<tokens;t++) {
        for(unsigned h=0;h<heads;h++) {
            void *ap[]={&head[h].dev[1],&head[h].dev[2],&head[h].dev[3],
                        &head[h].dev[4],&width,&t,&cap,&reserved};
            void *dp[]={&head[h].dev[0],&head[h].dev[3],&head[h].dev[4],
                        &head[h].dev[5],&width,&t,&cap,&reserved};
            KU(kuLaunchKernel(append,(dim+63u)/64u,1,1,64,1,1,0,NULL,ap,NULL));
            KU(kuLaunchKernel(decode,1,1,1,64,1,1,0,NULL,dp,NULL));
            recorded+=2;
            if(grouped && recorded==GROUP_LIMIT) {
                KU(kuda_vk_batch_end(ctx));
                batches++;
                recorded=0;
                if(t+1u<tokens || h+1u<heads) KU(kuda_vk_batch_begin(ctx));
            }
        }
    }
    if(grouped && recorded) {
        KU(kuda_vk_batch_end(ctx));
        batches++;
    }
    CHECK(!grouped || batches==(2u*heads*tokens+GROUP_LIMIT-1u)/GROUP_LIMIT);
    return batches;
}
static void run_case(CUcontext ctx,CUfunction append,CUfunction decode,
                     const char *gpu,const char *mode,const char *layout,
                     unsigned heads,unsigned dim,unsigned tokens,unsigned samples) {
    const int grouped=strcmp(mode,"grouped")==0;
    const unsigned capacity=tokens+3u;
    CHECK(heads>=1u && heads<=8u && capacity<=128u);
    CHECK(dim==16u || dim==64u || dim==128u);
    const size_t elements=(size_t)capacity*dim;
    const size_t count=elements+GUARD;
    CHECK(count<=SIZE_MAX/sizeof(float));
    const size_t bytes=count*sizeof(float);
    CHECK(bytes <= SIZE_MAX-(SLOT_ALIGNMENT-1u));
    const size_t slot_bytes=(bytes+SLOT_ALIGNMENT-1u)&~(size_t)(SLOT_ALIGNMENT-1u);
    CHECK(slot_bytes<=SIZE_MAX/(6u*heads));
    const size_t pool_bytes=slot_bytes*6u*heads;
    const size_t slot_count=slot_bytes/sizeof(float);
    const int packed=strcmp(layout,"packed")==0;
    CHECK(packed || strcmp(layout,"separate")==0);
    CUdeviceptr pool=0;
    if(packed)KU(kuMemAlloc(&pool,pool_bytes));
    head_state *hs=calloc(heads,sizeof(*hs));
    double *times=malloc(samples*sizeof(*times));
    CHECK(hs && times);
    for(unsigned h=0;h<heads;h++) {
        for(unsigned b=0;b<6u;b++) {
            hs[h].host[b]=malloc(slot_bytes);
            hs[h].got[b]=malloc(slot_bytes);
            CHECK(hs[h].host[b] && hs[h].got[b]);
            for(size_t i=0;i<slot_count;i++)hs[h].host[b][i]=MARK;
            if(packed) {
                /* Roles are adjacent slabs of heads, not separate VkBuffers.
                 * Every descriptor range stays within its own 4096B slot. */
                size_t slot=(size_t)b*heads+h;
                hs[h].dev[b]=pool+(CUdeviceptr)(slot*slot_bytes);
            } else KU(kuMemAlloc(&hs[h].dev[b],slot_bytes));
        }
        hs[h].reference=malloc(bytes);
        CHECK(hs[h].reference);
        for(size_t i=0;i<count;i++)hs[h].reference[i]=MARK;
        for(unsigned t=0;t<tokens;t++) for(unsigned d=0;d<dim;d++) {
            size_t i=(size_t)t*dim+d;
            for(unsigned b=0;b<3u;b++)
                hs[h].host[b][i]=signal_value(b,h,t,d);
        }
        make_reference(&hs[h],dim,tokens);
        for(unsigned b=0;b<6u;b++)
            KU(kuMemcpyHtoD(hs[h].dev[b],hs[h].host[b],slot_bytes));
    }
    /* Negative tests for synthetic offsets, invalid frees and overlapping
     * shader descriptors; these must fail *before* submitting GPU work. */
    if(packed) {
        CUdeviceptr bad=hs[0].dev[1]+1u;
        uint32_t width=dim,t=0u,cap=capacity,reserved=0u;
        void *ap[]={&bad,&hs[0].dev[2],&hs[0].dev[3],&hs[0].dev[4],
                    &width,&t,&cap,&reserved};
        CHECK(kuLaunchKernel(append,(dim+63u)/64u,1,1,64,1,1,0,NULL,ap,NULL)
              ==KUDA_ERROR_INVALID_VALUE);
        bad=hs[0].dev[1];
        void *overlap[]={&bad,&bad,&hs[0].dev[3],&hs[0].dev[4],
                        &width,&t,&cap,&reserved};
        CHECK(kuLaunchKernel(append,(dim+63u)/64u,1,1,64,1,1,0,NULL,overlap,NULL)
              ==KUDA_ERROR_INVALID_VALUE);
        CHECK(kuMemFree(hs[0].dev[1])==KUDA_ERROR_INVALID_VALUE);
        bad=pool+(CUdeviceptr)(pool_bytes-bytes/2u);
        void *out_of_bounds[]={&bad,&hs[0].dev[2],&hs[0].dev[3],&hs[0].dev[4],
                              &width,&t,&cap,&reserved};
        CHECK(kuLaunchKernel(append,(dim+63u)/64u,1,1,64,1,1,0,NULL,
                             out_of_bounds,NULL)==KUDA_ERROR_INVALID_VALUE);
    }
    /* The first sample is a warm-up. All caches/outputs are reset afterward. */
    (void)run_chain(ctx,append,decode,hs,heads,dim,tokens,capacity,grouped);
    unsigned batch_count=0;
    for(unsigned rep=0;rep<samples;rep++) {
        for(unsigned h=0;h<heads;h++)for(unsigned b=3u;b<6u;b++)
            KU(kuMemcpyHtoD(hs[h].dev[b],hs[h].host[b],slot_bytes));
        double t0=now_us();
        batch_count=run_chain(ctx,append,decode,hs,heads,dim,tokens,capacity,grouped);
        times[rep]=now_us()-t0;
    }
    double error_max=0;
    for(unsigned h=0;h<heads;h++) {
        for(unsigned b=0;b<6u;b++)
            KU(kuMemcpyDtoH(hs[h].got[b],hs[h].dev[b],slot_bytes));
        for(size_t i=0;i<slot_count;i++) {
            for(unsigned b=0;b<3u;b++)CHECK(hs[h].got[b][i]==hs[h].host[b][i]);
            CHECK(hs[h].got[3][i]==(i<(size_t)tokens*dim?hs[h].host[1][i]:MARK));
            CHECK(hs[h].got[4][i]==(i<(size_t)tokens*dim?hs[h].host[2][i]:MARK));
            if(i<(size_t)tokens*dim) {
                double err=fabs((double)hs[h].got[5][i]-(double)hs[h].reference[i]);
                if(err>error_max)error_max=err;
                CHECK(err<2e-4);
            } else CHECK(hs[h].got[5][i]==MARK);
        }
    }
    qsort(times,samples,sizeof(times[0]),cmp_double);
    double p50=times[samples/2u];
    unsigned p95_index=(samples*95u+99u)/100u-1u;
    double p95=times[p95_index];
    printf("KUDA_LAYOUT_RESULT device=%s mode=%s layout=%s heads=%u dim=%u tokens=%u "
           "samples=%u dispatches=%u batches=%u allocations=%u "
           "slot_bytes=%zu total_bytes=%zu total_p50_us=%.3f "
           "total_p95_us=%.3f per_token_p50_us=%.3f "
           "max_abs_error=%.9g cache_ok=1 guard_ok=1\n",
           gpu,mode,layout,heads,dim,tokens,samples,2u*heads*tokens,batch_count,
           packed?1u:6u*heads,slot_bytes,pool_bytes,
           p50,p95,p50/(double)tokens,error_max);
    fflush(stdout);
    for(unsigned h=0;h<heads;h++) {
        for(unsigned b=0;b<6u;b++) {
            if(!packed)KU(kuMemFree(hs[h].dev[b]));
            free(hs[h].host[b]);
            free(hs[h].got[b]);
        }
        free(hs[h].reference);
    }
    if(packed)KU(kuMemFree(pool));
    free(times);
    free(hs);
}
static int case_selected(const char *set,unsigned heads,unsigned dim,unsigned tokens) {
    if(strcmp(set,"all")==0)return 1;
    CHECK(strcmp(set,"bench")==0);
    return (heads==2u && dim==16u && tokens==7u) ||
           (heads==4u && dim==64u && tokens==33u) ||
           (heads==8u && dim==128u && tokens==65u);
}
int main(int argc,char **argv) {
    CHECK(argc==3);
    const char *gpu=argv[1],*mode=argv[2];
    const char *layout=getenv("KUDA_MH_LAYOUT");
    CHECK(layout && (!strcmp(layout,"packed") || !strcmp(layout,"separate")));
    CHECK(strcmp(mode,"sync")==0 || strcmp(mode,"grouped")==0);
    const char *set=getenv("KUDA_MH_CASES");
    if(!set)set="all";
    CHECK(strcmp(set,"all")==0 || strcmp(set,"bench")==0);
    unsigned samples=1u;
    const char *env=getenv("KUDA_MH_SAMPLES");
    if(env) {
        char *end=NULL;
        unsigned long n=strtoul(env,&end,10);
        CHECK(*end=='\0' && n>=1ul && n<=11ul);
        samples=(unsigned)n;
    }
    KU(kuInit(0));
    CUdevice dev;CUcontext ctx;char name[256];
    KU(kuDeviceGet(&dev,0));
    KU(kuDeviceGetName(name,(int)sizeof(name),dev));
    CHECK(strstr(name,gpu)!=NULL);
    KU(kuCtxCreate(&ctx,0,dev));
    CUmodule ma,md;CUfunction append,decode;
    KU(kuModuleLoad(&ma,"kv_append.spv"));
    KU(kuModuleLoad(&md,"attention_shared.spv"));
    KU(kuModuleGetFunction(&append,ma,"kv_append"));
    KU(kuModuleGetFunction(&decode,md,"attention_shared"));
    const unsigned heads[]={1u,2u,4u,8u};
    const unsigned dims[]={16u,64u,128u};
    const unsigned tokens[]={1u,7u,33u,65u};
    unsigned tested=0;
    for(unsigned h=0;h<sizeof(heads)/sizeof(heads[0]);h++)
        for(unsigned d=0;d<sizeof(dims)/sizeof(dims[0]);d++)
            for(unsigned t=0;t<sizeof(tokens)/sizeof(tokens[0]);t++)
                if(case_selected(set,heads[h],dims[d],tokens[t])) {
                    run_case(ctx,append,decode,gpu,mode,layout,
                             heads[h],dims[d],tokens[t],samples);
                    tested++;
                }
    CHECK(tested==(strcmp(set,"all")==0?48u:3u));
    KU(kuModuleUnload(md));
    KU(kuModuleUnload(ma));
    KU(kuCtxDestroy(ctx));
    printf("[PASS] %s %s %s %u head-isolated multi-head cases\n",
           gpu,mode,layout,tested);
    return 0;
}
