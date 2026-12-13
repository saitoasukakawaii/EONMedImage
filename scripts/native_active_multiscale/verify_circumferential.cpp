#include <eonsim/solid_element.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace eonsim;
using State=Tet4Vector::State<double>;
static void close(double a,double b,double t,const char* message){
    if(!std::isfinite(a)||std::abs(a-b)>t)throw std::runtime_error(message);
}
int main()try{
    // Isolate added projection from the already qualified normal support.
    // Independent analytical constant scalar displacement and velocity.
    WallSupportFace f{{3,0,2},{6.,{1,0,0}},0.,0.};
    f.circumferential={{{0,0,1},{0,-1,0},{0,0,-1}}};
    f.circumferential_stiffness=12.;f.circumferential_damping=2.;
    constexpr double h=.125,R=.023,theta=.05,omega=.2;
    State d{},v{},radial{},axial{},direction{};
    const std::array<Point,3> e_r{{{0,1,0},{0,0,1},{0,-1,0}}};
    for(int a=0;a<3;++a)for(int k=0;k<3;++k){
        const auto i=Tet4Vector::dof(f.nodes[a],k);
        d[i]=R*theta*f.circumferential[a][k];v[i]=R*omega*f.circumferential[a][k];
        radial[i]=R*e_r[a][k];axial[i]=k==0?R:0.;
    }
    for(int i=0;i<12;++i)direction[i]=std::cos(.37*i+.2);
    for(const auto& free:{radial,axial}){
        SolidElement a{};auto b=f.evaluate(free,free,h,&a,true);
        close(b.spring_energy+b.dissipation,0.,1e-28,"free radial/axial motion energy");
        for(double x:a.residual)close(x,0.,1e-15,"free radial/axial motion force");
        for(double x:f.action(free,h))close(x,0.,1e-15,"free radial/axial tangent");
    }
    SolidElement assembled{};auto b=f.evaluate(d,v,h,&assembled,true);
    const double ds=R*(theta+h*omega),vs=R*omega;
    close(b.spring_energy,.5*12.*6.*ds*ds,1e-16,"positive torsional spring energy");
    close(b.dissipation,2.*6.*vs*vs,1e-16,"positive torsional damping");
    close(b.power_on_wall,-6.*(12.*ds+2.*vs)*vs,1e-16,"analytical torsional power");
    double power=0.;for(int i=0;i<12;++i)power-=v[i]*assembled.residual[i];
    close(power,b.power_on_wall,1e-16,"virtual power");
    auto plus=v,minus=v;constexpr double eps=1e-6;
    for(int i=0;i<12;++i){plus[i]+=eps*direction[i];minus[i]-=eps*direction[i];}
    SolidElement rp{},rm{};f.evaluate(d,plus,h,&rp);f.evaluate(d,minus,h,&rm);
    const auto action=f.action(direction,h);
    double max_fd=0.,quadratic=0.;
    for(int i=0;i<12;++i){
        double jv=0.;for(int j=0;j<12;++j)jv+=assembled.tangent[Tet4Vector::matrix(i,j)]*direction[j];
        close(action[i],jv,3e-14,"matrix-free/assembled tangent mismatch");
        const double fd=(rp.residual[i]-rm.residual[i])/(2*eps);
        close(action[i],fd,3e-10,"residual finite-difference mismatch");
        max_fd=std::max(max_fd,std::abs(action[i]-fd));quadratic+=direction[i]*action[i];
    }
    if(!(quadratic>0))throw std::runtime_error("nonpositive directional stiffness");
    // Existing path must still be exactly unchanged when coefficients vanish.
    auto disabled=f;disabled.circumferential_stiffness=0.;disabled.circumferential_damping=0.;
    SolidElement z{};auto zb=disabled.evaluate(d,v,h,&z,true);
    close(zb.spring_energy+zb.dissipation,0.,0.,"disabled energy");
    for(double x:z.residual)close(x,0.,0.,"disabled force");
    std::cout<<"CIRCUMFERENTIAL_KERNEL_PASS max_fd="<<max_fd<<" positive_quadratic="<<quadratic<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
