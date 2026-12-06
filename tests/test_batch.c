#include <kuda.h>
#include "batch_api.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define OK(call) do{CUresult r=(call);if(r){fprintf(stderr,"FAIL line=%d call=%s result=%d\n",__LINE__,#call,r);exit(1);}}while(0)
#define EXPECT(call,want) do{CUresult r=(call);if(r!=(want)){fprintf(stderr,"FAIL line=%d call=%s got=%d expected=%d\n",__LINE__,#call,r,(want));exit(1);}}while(0)
#define NEED(x) do{if(!(x)){fprintf(stderr,"FAIL line=%d: %s\n",__LINE__,#x);exit(1);}}while(0)
int main(int argc,char **argv){
    NEED(argc==2);
    CUdevice dev;CUcontext ctx;CUmodule am,rm;CUfunction add,relu;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    NEED(strstr(name,argv[1]));OK(kuCtxCreate(&ctx,0,dev));
    OK(kuModuleLoad(&am,"vecadd.spv"));OK(kuModuleLoad(&rm,"relu.spv"));
    OK(kuModuleGetFunction(&add,am,"vec_add"));OK(kuModuleGetFunction(&relu,rm,"relu"));
    enum{N=257,G=16};float a[N+G],b[N+G],c[N+G],d[N+G];
    for(int i=0;i<N+G;i++){a[i]=(float)(i%31-15)*.25f;b[i]=(float)(i%19-9)*.125f;c[i]=d[i]=-1001.0f;}
    CUdeviceptr da,db,dc,dd;size_t bytes=sizeof(a);
    OK(kuMemAlloc(&da,bytes));OK(kuMemAlloc(&db,bytes));OK(kuMemAlloc(&dc,bytes));OK(kuMemAlloc(&dd,bytes));
    OK(kuMemcpyHtoD(da,a,bytes));OK(kuMemcpyHtoD(db,b,bytes));
    uint32_t n=N;void *addargs[]={&da,&db,&dc,&n};void *reluargs[]={&dc,&dd,&n};
    for(int cycle=0;cycle<5;cycle++){
        OK(kuMemcpyHtoD(dc,c,bytes));OK(kuMemcpyHtoD(dd,d,bytes));
        OK(kuda_vk_batch_begin(ctx));
        EXPECT(kuda_vk_batch_begin(ctx),KUDA_ERROR_INVALID_VALUE);
        for(int i=0;i<128;i++){
            OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
            OK(kuLaunchKernel(relu,5,1,1,64,1,1,0,NULL,reluargs,NULL));
        }
        EXPECT(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL),KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES);
        OK(kuda_vk_batch_end(ctx));
        EXPECT(kuda_vk_batch_end(ctx),KUDA_ERROR_INVALID_VALUE);
        float co[N+G],do_[N+G];OK(kuMemcpyDtoH(co,dc,bytes));OK(kuMemcpyDtoH(do_,dd,bytes));
        for(int i=0;i<N+G;i++){
            float v=i<N?a[i]+b[i]:-1001.0f;
            float w=i<N?(v>0?v:0):-1001.0f;
            NEED(co[i]==v);NEED(do_[i]==w);
        }
        printf("[PASS] grouped cycle=%d: 256 dispatches, %d checked outputs\n",cycle,2*(N+G));
    }
    // Verify the current context API completes and closes a queued group.
    OK(kuda_vk_batch_begin(ctx));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
    OK(kuCtxSynchronize());
    EXPECT(kuda_vk_batch_end(ctx),KUDA_ERROR_INVALID_VALUE);
    // Ordinary synchronous launch continues to work after grouped mode.
    OK(kuLaunchKernel(relu,5,1,1,64,1,1,0,NULL,reluargs,NULL));
    // Host copy likewise completes an active group before mapping data.
    OK(kuda_vk_batch_begin(ctx));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
    float co[N+G];OK(kuMemcpyDtoH(co,dc,bytes));
    EXPECT(kuda_vk_batch_end(ctx),KUDA_ERROR_INVALID_VALUE);
    for(int i=0;i<N;i++)NEED(co[i]==a[i]+b[i]);
    // Two dispatches of the SAME module with different output bindings.
    // Each dispatch needs an independent descriptor set in the recorded group.
    OK(kuMemcpyHtoD(dc,c,bytes));OK(kuMemcpyHtoD(dd,d,bytes));
    void *alternate[]={&da,&db,&dd,&n};
    OK(kuda_vk_batch_begin(ctx));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,alternate,NULL));
    OK(kuda_vk_batch_end(ctx));
    float other[N+G];OK(kuMemcpyDtoH(co,dc,bytes));OK(kuMemcpyDtoH(other,dd,bytes));
    for(int i=0;i<N+G;i++){
        float expected=i<N?a[i]+b[i]:-1001.0f;
        NEED(co[i]==expected && other[i]==expected);
    }
    OK(kuMemFree(da));OK(kuMemFree(db));OK(kuMemFree(dc));OK(kuMemFree(dd));
    OK(kuModuleUnload(rm));OK(kuModuleUnload(am));OK(kuCtxDestroy(ctx));
    puts("[PASS] 1280 grouped + 5 additional launches, descriptor rebinding, sync transitions");
    return 0;
}
