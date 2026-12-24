"""CPU pair regression for Sheng-Bi/Gromacs_CPM. Pass repo path. Exit 1 indicates a discrepancy."""
from pathlib import Path
import subprocess, sys, tempfile
repo=Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[2])
src=(repo/'gromacs/src/gromacs/ewald/pme.cpp').read_text()
start=src.index('static void build_electrode_nlist(')
end=src.index('void gmx_pme_calc_Aq_self(',start)
header=r"""
#include <vector>
#include <array>
#include <cmath>
#include <cstdio>
using real=double;
using matrix=double[3][3];
using gmx_bool=bool;
enum {XX,YY,ZZ,DIM};
constexpr bool TRUE=true,FALSE=false;
int g_cpmNlistGen=0;
int gmx_omp_get_thread_num(){return 0;}
namespace gmx {
using RVec=std::array<real,3>;
template<typename T> struct ArrayRef {
 T* p;
 ArrayRef(T* a):p(a){}
 bool empty() const {return !p;}
 T& operator[](int i) const {return p[i];}
};
}
struct gmx_pme_t { real epsilon_r=1; bool cpmPeriodicZ=true;
 std::vector<gmx::RVec> sr_nlist_x_ref;
 std::vector<int> sr_nlist_row_ptr,sr_nlist_col_idx;
 std::vector<real> sr_nlist_coeff,eta_per_atom={19.79,19.79};
 bool sr_nlist_valid=false;
 matrix sr_list_box{};
 real sr_list_cutoff=0,sr_coeff_beta=0,sr_coeff_epsilon=0;
 bool sr_coeff_upload=false;
 std::vector<gmx::RVec> sr_coeff_x;
 real sr_nlist_buffer=0, ewaldcoeff_q=2.60275;
};
"""
main=r"""
int main(){
 gmx_pme_t p;
 matrix box={{5,0,0},{0,5,0},{0,0,5}};
 gmx::RVec x[2]={{0,0,0},{0.142,0,0}},f[2]={};
 double q[2]={0.025,0.025},phi[2]={};
 auto calc=[&](){
   gmx_pme_calc_Aq_sr(&p,x,q,2,box,p.ewaldcoeff_q,1.2,1,phi,1,false);
   return phi[0]/q[1];
 };
 double initial=calc();
 x[1][0]=0.143;
 double reused=calc();
 if (g_cpmNlistGen!=1) return 2;
 p.sr_nlist_valid=false;
 double fresh=calc();
 printf("K initial %.9g reused %.9g fresh %.9g (relative discrepancy %.4f%%)\n",initial,reused,fresh,100*(reused/fresh-1));
 double C=138.935456;
 double energy=0;
 matrix vir={};
 gmx_pme_calc_Aq_sr_force(&p,x,q,2,box,1.2,C,f,1,&energy,vir);
 auto U=[&](double xi){
   double r=x[1][0]-xi;
   return -C*q[0]*q[1]*std::erfc(19.79*r/std::sqrt(2.))/r;
 };
 double h=1e-6, ref=(U(-h)-U(h))/(2*h);
 printf("Correction force i,x code %.9g finite difference %.9g kJ/mol/nm\n",f[0][0],ref);
 if(std::abs(energy-U(0))>1e-10 || std::abs(vir[0][0]-.5*.143*f[0][0])>1e-10) return 8;
 // Opposite charges, unequal widths, and a pair across the periodic x face.
 p.eta_per_atom[1]=15; q[1]=-.04;
 x[0]={4.95,0,0}; x[1]={.06,.066,.039};
 gmx::RVec d={.11,.066,.039}, forces[2]={};
 matrix v={};
 double e=0;
 gmx_pme_calc_Aq_sr_force(&p,x,q,2,box,1.2,C,forces,1,&e,v);
 auto strain=[&](int k,int l,double t){
   gmx::RVec y[2]={x[0],x[1]};
   y[1][l]+=t*d[k];
   double u=0;
   gmx_pme_calc_Aq_sr_force(&p,y,q,2,box,1.2,C,nullptr,1,&u,nullptr);
   return u;
 };
 for(int k=0;k<3;k++) for(int l=0;l<3;l++){
   double numeric=(strain(k,l,h)-strain(k,l,-h))/(4*h);
   if(!std::isfinite(numeric)||std::abs(v[k][l]-numeric)>1e-8) return 9;
 }
 printf("All nine virial components match strain derivatives.\n");
 x[0]={0,0,0}; x[1]={.143,0,0};
 // Check a pair moving across the cutoff within the skin, then a box change.
 x[1][0]=1.21; if(calc()!=0) return 3;
 x[1][0]=1.19; if(calc()<=0) return 4;
 x[1][0]=1.21; if(calc()!=0) return 5;
 x[1][0]=2.8; if(calc()!=0) return 6;
 box[0][0]=3.0; if(calc()<=0) return 7;
 // Pure shear: fixed coordinates and diagonals, only b_x changes.
 box[1][1]=3; box[1][0]=1;
 x[0]={.7,.075,2}; x[1]={1.7,2.925,2};
 double across=calc();
 int gen=g_cpmNlistGen;
 box[1][0]=-.5;
 if(calc()!=0 || g_cpmNlistGen==gen) return 10;
 box[1][0]=1;
 if(across<=0 || std::abs(calc()-across)>1e-10) return 11;
 x[1]={.7,-.075,2};
 if(std::abs(calc()-across)>1e-10) return 12;
 // Tilt in both c components, translated by multiple lattice vectors.
 box[2][0]=-.9; box[2][1]=.8;
 x[1]={.7-.9+2-3,-.075+.8+6,7};
 if(std::abs(calc()-across)>1e-10) return 13;
 p.cpmPeriodicZ=false;
 p.sr_nlist_valid=false;
 if(calc()!=0) return 14;
 printf("Triclinic shear, translations and XY walls passed.\n");
 return (std::abs(reused-fresh)>1e-8 || std::abs(f[0][0]-ref)>1e-6)?1:0;
}
"""
with tempfile.TemporaryDirectory() as d:
    cpp=Path(d)/'pair.cpp'
    cpp.write_text(header+(repo/"gromacs/src/gromacs/ewald/cpm_pbc.h").read_text()+src[start:end]+main)
    exe=Path(d)/'pair'
    subprocess.run(['c++','-std=c++17',str(cpp),'-o',str(exe)],check=True)
    sys.exit(subprocess.run([str(exe)]).returncode)
