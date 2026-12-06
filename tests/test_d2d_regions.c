/* P5-26: synchronous multi-region D2D KUDA extension correctness tests.
 * Runs both with KUDA_D2D_MODE=cpu and =gpu, and uses only actual KUDA APIs.
 */
#define _POSIX_C_SOURCE 200809L
#include <kuda.h>
#include "d2d_regions_api.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define N 16384u
#define CHECK(x) do {if(!(x)){fprintf(stderr,"[FAIL] %s:%d %s\n",__FILE__,__LINE__,#x);exit(1);}}while(0)
#define KU(x) do {CUresult r_=(x);if(r_!=KUDA_SUCCESS){fprintf(stderr,"[FAIL] %s:%d %s result=%d\n",__FILE__,__LINE__,#x,(int)r_);exit(1);}}while(0)
int main(int argc,char **argv) {
    CHECK(argc<=2);
    const char *expected_device=argc==2?argv[1]:getenv("KUDA_EXPECT_DEVICE");
    CUdevice d;CUcontext ctx;CUdeviceptr a,b;
    uint8_t *source=malloc(N),*target=malloc(N),*want=malloc(N),*got=malloc(N);
    CHECK(source&&target&&want&&got);
    for(size_t i=0;i<N;i++) {
        source[i]=(uint8_t)((i*29u+13u)&255u);
        target[i]=(uint8_t)((i*7u+51u)&255u);
    }
    memcpy(want,target,N);
    KU(kuInit(0));KU(kuDeviceGet(&d,0));
    char name[256]; KU(kuDeviceGetName(name,(int)sizeof(name),d));
    if(expected_device && *expected_device) CHECK(strstr(name,expected_device)!=NULL);
    KU(kuCtxCreate(&ctx,0,d));KU(kuMemAlloc(&a,N));KU(kuMemAlloc(&b,N));
    KU(kuMemcpyHtoD(a,source,N));KU(kuMemcpyHtoD(b,target,N));
    const kuda_vk_d2d_region regions[]={
        {.src_offset=32u,.dst_offset=2048u,.bytes=256u},
        {.src_offset=2048u,.dst_offset=8192u,.bytes=1536u},
        {.src_offset=5120u,.dst_offset=0u,.bytes=1024u},
        {.src_offset=12288u,.dst_offset=14336u,.bytes=2048u},
    };
    KU(kuda_vk_d2d_regions(ctx,b,a,regions,4u));
    for(size_t i=0;i<4u;i++)
        memmove(want+regions[i].dst_offset,
                source+regions[i].src_offset,regions[i].bytes);
    KU(kuMemcpyDtoH(got,b,N));CHECK(memcmp(got,want,N)==0);
    kuda_vk_d2d_region bad[2]={{.src_offset=0u,.dst_offset=0u,.bytes=256u},
                               {.src_offset=512u,.dst_offset=128u,.bytes=256u}};
    CHECK(kuda_vk_d2d_regions(ctx,b,a,bad,2u)==KUDA_ERROR_INVALID_VALUE); /* overlap */
    bad[1].dst_offset=4096u;bad[1].bytes=0u;
    CHECK(kuda_vk_d2d_regions(ctx,b,a,bad,2u)==KUDA_ERROR_INVALID_VALUE);
    bad[1].bytes=256u;bad[1].dst_offset=4097u;
    CHECK(kuda_vk_d2d_regions(ctx,b,a,bad,2u)==KUDA_ERROR_INVALID_VALUE);
    bad[1].dst_offset=N-252u;
    CHECK(kuda_vk_d2d_regions(ctx,b,a,bad,2u)==KUDA_ERROR_INVALID_VALUE);
    bad[1].dst_offset=4096u;bad[1].src_offset=N-128u;
    CHECK(kuda_vk_d2d_regions(ctx,b,a,bad,2u)==KUDA_ERROR_INVALID_VALUE);
    CHECK(kuda_vk_d2d_regions(ctx,b,a,regions,0u)==KUDA_ERROR_INVALID_VALUE);
    CHECK(kuda_vk_d2d_regions(ctx,b,a,NULL,4u)==KUDA_ERROR_INVALID_VALUE);
    CHECK(kuda_vk_d2d_regions(ctx,b,a,regions,257u)==KUDA_ERROR_INVALID_VALUE);
    CHECK(kuda_vk_d2d_regions(ctx,b+4u,a,regions,4u)==KUDA_ERROR_INVALID_VALUE);
    CHECK(kuda_vk_d2d_regions(ctx,b,a+4u,regions,4u)==KUDA_ERROR_INVALID_VALUE);
    CHECK(kuda_vk_d2d_regions(ctx,b,b,regions,4u)==KUDA_ERROR_NOT_SUPPORTED);
    KU(kuMemcpyDtoH(got,b,N));CHECK(memcmp(got,want,N)==0); /* invalid calls had no effect */
    /* The pre-existing scalar D2D API is still independent and synchronous. */
    KU(kuMemcpyDtoD(b+6000u,a+1200u,256u));
    memmove(want+6000u,source+1200u,256u);
    KU(kuMemcpyDtoH(got,b,N));CHECK(memcmp(got,want,N)==0);
    KU(kuMemFree(b));KU(kuMemFree(a));KU(kuCtxDestroy(ctx));
    free(source);free(target);free(want);free(got);
    printf("[PASS] D2D_REGIONS device=%s regions=4 exact_bytes=1 negatives=11 unchanged_on_error=1 scalar_api=1\n",argv[1]);
    return 0;
}
