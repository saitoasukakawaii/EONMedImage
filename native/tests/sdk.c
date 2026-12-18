#include <eonmed/sdk.h>
#include <float.h>
#include <math.h>
#define CHECK(x) do { if (!(x)) return __LINE__; } while(0)

static int check_mpr(void) {
    double data[]={0,1,2,3,4,5,6,7};
    const double eye[]={1,0,0,0,1,0,0,0,1};
    double inverse[]={-.5,0,0,0,1,0,0,0,1};
    double origin[]={10,0,0}, center[]={9,.5,.5};
    size_t shape[]={2,2,2};
    uint64_t labels[]={0,1,2,3,4,5,6,UINT64_MAX}, ids[10]={0};
    double out[25]={0};
    uint8_t valid[25]={0};
    CHECK(eonmed_mpr_f64(data,8,labels,8,shape,origin,inverse,center,eye,1,.5,
                         out,valid,ids,10)==EON_OK);
    for(int i=0;i<9;++i) CHECK(valid[i]==1 && out[i]==3.5+i/3-i%3);
    CHECK(ids[0]==5 && ids[2]==1 && ids[4]==UINT64_MAX && ids[8]==3);
    CHECK(out[9]==0 && valid[9]==0 && ids[9]==0);

    CHECK(eonmed_mpr_f64(data,8,labels,8,shape,origin,inverse,origin,eye,1,.5,
                         out,valid,ids,9)==EON_OK);
    CHECK(!valid[0] && isnan(out[0]) && ids[0]==0);
    CHECK(valid[3] && out[3]==1 && ids[3]==0);
    CHECK(valid[4] && out[4]==0 && ids[4]==0);
    CHECK(!valid[8] && isnan(out[8]) && ids[8]==0);
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,eye,origin,eye,1,1,
                         out,valid,NULL,9)==EON_OK);
    CHECK(valid[0]==0 && isnan(out[0]) && valid[8] && out[8]==6);
    center[0]=100;
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,inverse,center,eye,1,.5,
                         out,valid,NULL,9)==EON_OK);
    for(int i=0;i<9;++i) CHECK(!valid[i] && isnan(out[i]));

    const double left[]={1,0,0,0,1,0,0,0,-1};
    CHECK(eonmed_mpr_f64(data,8,labels,8,shape,origin,inverse,center,left,1,.5,
                         out,valid,ids,9)==EON_INVALID);
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,inverse,center,eye,SIZE_MAX,.5,
                         out,valid,NULL,9)==EON_INVALID);
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,inverse,center,eye,2,DBL_MAX,
                         out,valid,NULL,25)==EON_INVALID);
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,inverse,center,eye,1,.5,
                         out,valid,NULL,8)==EON_INVALID);
    CHECK(eonmed_mpr_f64(data,8,labels,8,shape,origin,inverse,center,eye,1,.5,
                         out,valid,NULL,9)==EON_INVALID);
    CHECK(eonmed_mpr_f64(data,8,labels,7,shape,origin,inverse,center,eye,1,.5,
                         out,valid,ids,9)==EON_INVALID);
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,inverse,center,eye,1,.5,
                         out,(uint8_t*)out,NULL,9)==EON_INVALID);
    shape[2]=SIZE_MAX;
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,inverse,center,eye,1,.5,
                         out,valid,NULL,9)==EON_INVALID);
    shape[2]=2;
    inverse[1]=.25;
    CHECK(eonmed_mpr_f64(data,8,NULL,0,shape,origin,inverse,center,eye,1,.5,
                         out,valid,NULL,9)==EON_INVALID);

    /* Only the final pixel visits a nonfinite voxel. No partial changes. */
    double plane[25]={0}, zero[]={0,0,0}, mid[]={2,2,0};
    size_t flat[]={5,5,1};
    uint64_t flat_ids[25]={0};
    plane[24]=NAN;
    for(int i=0;i<9;++i) { out[i]=-1; valid[i]=7; ids[i]=13; }
    CHECK(eonmed_mpr_f64(plane,25,flat_ids,25,flat,zero,eye,mid,eye,1,2,
                         out,valid,ids,9)==EON_INVALID);
    for(int i=0;i<9;++i) CHECK(out[i]==-1 && valid[i]==7 && ids[i]==13);
    return 0;
}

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
    return check_mpr();
}
