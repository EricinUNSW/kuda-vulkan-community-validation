#define _POSIX_C_SOURCE 200809L
#include <kuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define N 8192u
#define CHECK(x) do { if (!(x)) {fprintf(stderr,"[FAIL] %s:%d %s\n",__FILE__,__LINE__,#x);exit(1);} } while (0)
#define KU(x) do { CUresult r_=(x); if(r_!=KUDA_SUCCESS){fprintf(stderr,"[FAIL] %s:%d %s result=%d\n",__FILE__,__LINE__,#x,(int)r_);exit(1);} } while (0)
int main(int argc,char **argv) {
    CHECK(argc<=2);
    const char *device_name=argc==2?argv[1]:getenv("KUDA_EXPECT_DEVICE");
    CUdevice dev;CUcontext ctx;CUdeviceptr a,b;
    uint8_t *src=malloc(N),*dst=malloc(N),*expected=malloc(N),*got=malloc(N);
    CHECK(src&&dst&&expected&&got);
    for(size_t i=0;i<N;i++) {src[i]=(uint8_t)((i*73u+19u)&255u);dst[i]=(uint8_t)((i*11u+5u)&255u);}
    KU(kuInit(0));KU(kuDeviceGet(&dev,0));
    char name[256];KU(kuDeviceGetName(name,sizeof(name),dev));
    if(device_name && *device_name) CHECK(strstr(name,device_name));
    KU(kuCtxCreate(&ctx,0,dev));KU(kuMemAlloc(&a,N));KU(kuMemAlloc(&b,N));
    KU(kuMemcpyHtoD(a,src,N));KU(kuMemcpyHtoD(b,dst,N));
    memcpy(expected,dst,N);
    /* Different VkBuffer, aligned copy: GPU mode MUST take vkCmdCopyBuffer. */
    KU(kuMemcpyDtoD(b+128u,a+64u,4096u));
    memmove(expected+128u,src+64u,4096u);
    KU(kuMemcpyDtoH(got,b,N));CHECK(memcmp(got,expected,N)==0);
    /* Same buffer, overlapping: memmove semantics must be preserved. */
    KU(kuMemcpyDtoD(b+24u,b+16u,512u));
    memmove(expected+24u,expected+16u,512u);
    KU(kuMemcpyDtoH(got,b,N));CHECK(memcmp(got,expected,N)==0);
    /* Different buffers, unaligned: byte-wise CPU fallback must work. */
    KU(kuMemcpyDtoD(b+7u,a+3u,93u));
    memmove(expected+7u,src+3u,93u);
    KU(kuMemcpyDtoH(got,b,N));CHECK(memcmp(got,expected,N)==0);
    CHECK(kuMemcpyDtoD(b+N-3u,a,4u)==KUDA_ERROR_INVALID_VALUE);
    CHECK(kuMemcpyDtoD(b,a+N-3u,4u)==KUDA_ERROR_INVALID_VALUE);
    /* Invalid explicit policy is rejected, not silently interpreted. */
    const char *original=getenv("KUDA_D2D_MODE");
    char *saved=original?strdup(original):NULL;
    CHECK(setenv("KUDA_D2D_MODE","bad-policy",1)==0);
    CHECK(kuMemcpyDtoD(b,a,16u)==KUDA_ERROR_INVALID_VALUE);
    if(saved){CHECK(setenv("KUDA_D2D_MODE",saved,1)==0);free(saved);}
    else CHECK(unsetenv("KUDA_D2D_MODE")==0);
    KU(kuMemFree(b));KU(kuMemFree(a));KU(kuCtxDestroy(ctx));
    free(src);free(dst);free(expected);free(got);
    printf("[PASS] D2D_EDGE device=%s aligned=1 overlap=1 unaligned=1 bounds=1 invalid_policy=1\n",device_name);
    return 0;
}
