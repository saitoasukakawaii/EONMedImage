#include <eonmed/sdk.h>
#define CHECK(x) do { if (!(x)) return __LINE__; } while(0)
int main(void) {
    double data[]={0,1,2,3,4,5,6,7}, out[]={-1,-1};
    size_t shape[]={2,2,2};
    double transform[]={-.5,0,0,5, 0,1,0,0, 0,0,1,0};
    double points[]={9,.5,.5,10,0,0};
    CHECK(eonmed_abi_version()==1);
    CHECK(eonmed_sample_f64(data,8,shape,transform,points,6,out,2)==EON_OK);
    CHECK(out[0]==3.5 && out[1]==0);
    points[3]=11;
    out[0]=99;
    CHECK(eonmed_sample_f64(data,8,shape,transform,points,6,out,2)==EON_OUTSIDE && out[0]==99);
    CHECK(eonmed_sample_f64(data,7,shape,transform,points,6,out,2)==EON_INVALID);
    CHECK(eonmed_sample_f64(data,8,shape,transform,points,6,out,1)==EON_INVALID);
    shape[0]=SIZE_MAX;
    CHECK(eonmed_sample_f64(data,8,shape,transform,points,6,out,2)==EON_INVALID);
    double p[]={0,0,0, 3,0,0, 0,4,0}, area=0;
    int64_t f[]={0,1,2};
    CHECK(eonmed_surface_area(p,9,f,3,&area)==EON_OK && area==6);
    f[2]=-1;
    CHECK(eonmed_surface_area(p,9,f,3,&area)==EON_INVALID);
    return 0;
}
