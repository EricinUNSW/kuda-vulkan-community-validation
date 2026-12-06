#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#define EXPECT(call,want) do{CUresult r=(call);if(r!=(want)){fprintf(stderr,"FAIL line %d: %s got=%d expected=%d\n",__LINE__,#call,r,(want));exit(1);}}while(0)
#define OK(call) EXPECT(call,KUDA_SUCCESS)
#define NEED(cond) do{if(!(cond)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#cond);exit(1);}}while(0)
static unsigned grid(uint32_t n){return (n+63)/64;}
static void dispatch(CUfunction f,uint32_t n,void **a){OK(kuLaunchKernel(f,grid(n),1,1,64,1,1,0,NULL,a,NULL));}
static double maxerr[4];
static void check(CUdeviceptr ptr,float *out,const double *ref,size_t n,size_t cap,unsigned op){
    OK(kuMemcpyDtoH(out,ptr,cap*4));
    for(size_t i=0;i<n;i++){
        double err=fabs((double)out[i]-ref[i]);
        if(!isfinite(out[i])||err>3e-6+3e-5*fabs(ref[i])){fprintf(stderr,"FAIL op=%u i=%zu got=%.9g expected=%.12g abs_err=%g\n",op,i,out[i],ref[i],err);exit(1);}
        if(err>maxerr[op])maxerr[op]=err;
    }
    for(size_t i=n;i<cap;i++)NEED(out[i]==-1234.0f);
}
static void run(CUfunction rms,CUfunction rope,CUfunction silu,CUfunction soft,uint32_t rows,uint32_t cols){
    uint32_t n=rows*cols;size_t cap=(size_t)n+16;
    float *a=malloc(n*4),*w=malloc(cols*4),*t=malloc(n*4),*out=malloc(cap*4),*guard=malloc(cap*4);
    double *r[4];for(unsigned i=0;i<4;i++){r[i]=malloc(n*sizeof(double));NEED(r[i]);}
    NEED(a&&w&&t&&out&&guard);
    CUdeviceptr da,dw,dt,d[4];OK(kuMemAlloc(&da,n*4));OK(kuMemAlloc(&dw,cols*4));OK(kuMemAlloc(&dt,n*4));
    for(unsigned i=0;i<4;i++)OK(kuMemAlloc(&d[i],cap*4));
    for(size_t i=0;i<cap;i++)guard[i]=-1234.0f;
    float eps=1e-5f;
    void *ra[]={&da,&dw,&d[0],&rows,&cols,&eps};
    void *ro[]={&d[0],&dt,&d[1],&rows,&cols};
    void *si[]={&d[1],&d[2],&n};
    void *so[]={&d[2],&d[3],&rows,&cols};
    uint32_t zero=0,odd=cols-1;float bad_eps=0;
    void *bad_r[]={&da,&dw,&d[0],&rows,&cols,&bad_eps};
    void *bad_ro[]={&d[0],&dt,&d[1],&rows,&odd};
    void *bad_so[]={&d[2],&d[3],&rows,&zero};
    EXPECT(kuLaunchKernel(rms,grid(rows),1,1,64,1,1,0,NULL,bad_r,NULL),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(rope,grid(n/2),1,1,64,1,1,0,NULL,bad_ro,NULL),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(soft,grid(rows),1,1,64,1,1,0,NULL,bad_so,NULL),KUDA_ERROR_INVALID_VALUE);
    for(unsigned pass=0;pass<2;pass++){
        for(uint32_t j=0;j<cols;j++)w[j]=0.5f+(float)((j*3+pass)%9)*0.125f;
        for(uint32_t i=0;i<n;i++)a[i]=(float)((int)((i*7+pass*11)%31)-15)*0.25f;
        if(pass==1)for(uint32_t j=0;j<cols;j++)a[j]=0.0f;
        for(uint32_t i=0;i<n;i+=2){double angle=(double)(i/cols+1)*pow(10000.0,-(double)(i%cols)/cols);t[i]=(float)cos(angle);t[i+1]=(float)sin(angle);}
        for(uint32_t row=0;row<rows;row++){
            uint32_t base=row*cols;double sum=0;for(uint32_t j=0;j<cols;j++)sum+=(double)a[base+j]*a[base+j];
            double scale=1/sqrt(sum/cols+eps);
            for(uint32_t j=0;j<cols;j++)r[0][base+j]=a[base+j]*scale*w[j];
            for(uint32_t j=0;j<cols;j+=2){uint32_t i=base+j;double u=r[0][i],v=r[0][i+1];r[1][i]=u*t[i]-v*t[i+1];r[1][i+1]=u*t[i+1]+v*t[i];}
            double mx=-INFINITY;for(uint32_t j=0;j<cols;j++){uint32_t i=base+j;double x=r[1][i];r[2][i]=x/(1+exp(-x));if(r[2][i]>mx)mx=r[2][i];}
            sum=0;for(uint32_t j=0;j<cols;j++)sum+=exp(r[2][base+j]-mx);
            for(uint32_t j=0;j<cols;j++)r[3][base+j]=exp(r[2][base+j]-mx)/sum;
        }
        OK(kuMemcpyHtoD(da,a,n*4));OK(kuMemcpyHtoD(dw,w,cols*4));OK(kuMemcpyHtoD(dt,t,n*4));
        for(unsigned i=0;i<4;i++)OK(kuMemcpyHtoD(d[i],guard,cap*4));
        dispatch(rms,rows,ra);dispatch(rope,n/2,ro);dispatch(silu,n,si);dispatch(soft,rows,so);
        OK(kuCtxSynchronize());
        for(unsigned i=0;i<4;i++)check(d[i],out,r[i],n,cap,i);
        for(uint32_t row=0;row<rows;row++){double sum=0;for(uint32_t j=0;j<cols;j++){NEED(out[row*cols+j]>=0);sum+=out[row*cols+j];}NEED(fabs(sum-1.0)<2e-5);}
    }
    /* Stable softmax standalone: unshifted exp(1000) would overflow. */
    for(uint32_t row=0;row<rows;row++){
        double sum=0;for(uint32_t j=0;j<cols;j++){a[row*cols+j]=(float)(1000+(int)(j%11)-10);sum+=exp((double)a[row*cols+j]-1000);}
        for(uint32_t j=0;j<cols;j++)r[3][row*cols+j]=exp((double)a[row*cols+j]-1000)/sum;
    }
    OK(kuMemcpyHtoD(d[2],a,n*4));OK(kuMemcpyHtoD(d[3],guard,cap*4));dispatch(soft,rows,so);check(d[3],out,r[3],n,cap,3);
    for(unsigned i=0;i<4;i++){OK(kuMemFree(d[i]));free(r[i]);}OK(kuMemFree(da));OK(kuMemFree(dw));OK(kuMemFree(dt));free(a);free(w);free(t);free(out);free(guard);
    printf("[PASS] Transformer rows=%u cols=%u: 9 dispatches, %u values, 144 guards\n",rows,cols,9*n);
}
int main(int argc,char **argv){
    NEED(argc==2);CUdevice dev;CUcontext ctx;char name[256];CUmodule mods[4];CUfunction f[4];
    const char *files[]={"rmsnorm.spv","rope.spv","silu.spv","softmax.spv"};const char *names[]={"rmsnorm","rope","silu","softmax"};
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));NEED(!strncmp(name,"KUDA Vulkan: ",13)&&strstr(name,argv[1]));printf("KUDA device: %s\n",name);
    OK(kuCtxCreate(&ctx,0,dev));for(unsigned i=0;i<4;i++){OK(kuModuleLoad(&mods[i],files[i]));OK(kuModuleGetFunction(&f[i],mods[i],names[i]));}
    run(f[0],f[1],f[2],f[3],1,2);run(f[0],f[1],f[2],f[3],7,66);run(f[0],f[1],f[2],f[3],65,130);
    for(unsigned i=0;i<4;i++){printf("[PASS] %s max_abs_error=%.9g\n",names[i],maxerr[i]);OK(kuModuleUnload(mods[i]));}
    OK(kuCtxDestroy(ctx));puts("[PASS] Transformer operator chain and stable softmax");return 0;
}
