// Common planner for BOTH representation and free-guidance ablations.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <tuple>
#include <vector>
extern "C" int paired_astar(int n, const int* ptr, const int* dst,
 const double* weight, const double* xyz, int start, int goal,
 int expansion_limit, double seconds, int* output, uint64_t* counts) {
  using Item=std::tuple<double,double,int>;
  std::priority_queue<Item,std::vector<Item>,std::greater<Item>> queue;
  std::vector<double> cost(n,std::numeric_limits<double>::infinity());
  std::vector<int> parent(n,-1);
  auto h=[&](int u) {double d=0;for(int k=0;k<3;k++) {
    double a=xyz[3*u+k]-xyz[3*goal+k];d+=a*a;}return std::sqrt(d);};
  auto began=std::chrono::steady_clock::now();
  counts[0]=counts[1]=0;cost[start]=0;queue.emplace(h(start),0,start);
  while(!queue.empty()) {
    auto [f,g,u]=queue.top();queue.pop();if(g>cost[u])continue;
    if(u==goal) {std::vector<int> path;for(int v=u;v!=-1;v=parent[v])path.push_back(v);
      std::reverse(path.begin(),path.end());std::copy(path.begin(),path.end(),output);return path.size();}
    if(++counts[0]>static_cast<uint64_t>(expansion_limit))return -2;
    if((counts[0]&255)==0 && std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count()>seconds)return -3;
    for(int i=ptr[u];i<ptr[u+1];i++) {
      counts[1]++;int v=dst[i];double next=g+weight[i];
      if(next<cost[v]) {cost[v]=next;parent[v]=u;queue.emplace(next+h(v),next,v);}
    }
  }
  return -1;
}
