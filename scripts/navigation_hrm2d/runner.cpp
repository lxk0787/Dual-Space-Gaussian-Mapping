// Adapter links unmodified official HRM2D. Input/output are whitespace records.
#include "hrm/planners/HRM2D.h"
#include <iostream>
#include <iomanip>
#include <fstream>
class BiasedHRM:public hrm::planners::HRM2D {
 public:
 using hrm::planners::HRM2D::HRM2D;
 std::vector<std::vector<double>> free;
 protected:
#ifdef REPAIR_REFINEMENT
 void sweepLineProcess() override {
   freeSpacePtr_->setup(param_.numLineY,param_.boundaryLimits[0],param_.boundaryLimits[1]);
   hrm::planners::HRM2D::sweepLineProcess();
 }
#endif
 void generateVertices(const hrm::Coordinate tx,const hrm::FreeSegment2D& seg) override {
   // Change only interval representatives. All original HRM edge/bridge tests remain.
   for(size_t i=0;i<freeSegOneSlice_.ty.size();++i){
     double y=freeSegOneSlice_.ty[i];
     for(size_t j=0;j<freeSegOneSlice_.xM[i].size();++j){
       double best=1e100,picked=freeSegOneSlice_.xM[i][j];
       for(auto &f:free){
         double dy=y-f[1],x=f[0]-f[3]*dy/f[2];
         double q=(f[4]-f[3]*f[3]/f[2])*dy*dy;
         if(q>=1)continue;
         double r=std::sqrt((1-q)/f[2]);
         double lo=std::max(x-r,freeSegOneSlice_.xL[i][j]+1e-5);
         double hi=std::min(x+r,freeSegOneSlice_.xU[i][j]-1e-5);
         if(lo>=hi)continue;
         double candidate=(lo+hi)/2,delta=std::abs(candidate-freeSegOneSlice_.xM[i][j]);
         if(delta<best){best=delta;picked=candidate;}
       }
       freeSegOneSlice_.xM[i][j]=picked;
     }
   }
   hrm::planners::HRM2D::generateVertices(tx,freeSegOneSlice_);
 }
};
int main(int argc,char**argv) {
  if(argc!=3 && argc!=4) return 2;
  std::ifstream in(argv[1]);
  double sx,sy,st,gx,gy,gt; in>>sx>>sy>>st>>gx>>gy>>gt;
  if(!in) return 3;
#ifdef COMMON_PLANAR
  hrm::SuperEllipse body({.20,.20},1.,{0.,0.},0.,200);
#else
  hrm::SuperEllipse body({.35,.20},1.,{0.,0.},0.,100);
#endif
  hrm::MultiBodyTree2D robot(body);
#ifdef COMMON_PLANAR
  std::vector<hrm::SuperEllipse> arena{hrm::SuperEllipse({5.2,6.2},.01,{5.,5.},0.,800)};
#else
  std::vector<hrm::SuperEllipse> arena{hrm::SuperEllipse({100.,100.},1.,{5.,5.},0.,200)};
#endif
  std::vector<hrm::SuperEllipse> obstacles{
    hrm::SuperEllipse({.5,2.},1.,{3.,3.},0.,100),
    hrm::SuperEllipse({1.,2.},1.,{6.5,6.},0.,100)};
  hrm::PlanningRequest req; req.start={sx,sy,st};req.goal={gx,gy,gt};
  req.parameters.boundaryLimits={0.,10.,-1.,11.};
  req.parameters.numSlice=20;req.parameters.numLineY=60;req.parameters.numPoint=20;
  BiasedHRM planner(robot,arena,obstacles,req);
  if(argc==4){std::ifstream file(argv[3]);double x,y,a,b,c;while(file>>x>>y>>a>>b>>c)planner.free.push_back({x,y,a,b,c});}
  planner.plan(30.);
  auto &res=planner.getPlanningResult();
  std::ofstream out(argv[2]);out<<std::setprecision(17);
  out<<res.solved<<' '<<res.planningTime.buildTime<<' '<<res.planningTime.searchTime<<' '<<res.planningTime.totalTime<<'\n';
  for(auto &v:res.solutionPath.interpolatedPath){for(auto x:v)out<<x<<' ';out<<'\n';}
  return 0;
}
