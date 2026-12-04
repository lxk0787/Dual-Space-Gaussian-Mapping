// Same importer flags as pinned OMPL.app RigidBodyGeometry.cpp. Export every
// triangle with composed scene-node transforms (including Collada up-axis).
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include <array>
#include <fstream>
#include <iostream>
#include <vector>
using Tri = std::array<aiVector3D, 3>;
void visit(const aiScene* s, const aiNode* n, const aiMatrix4x4& parent,
           std::vector<Tri>& triangles) {
  const auto transform = parent * n->mTransformation;
  for (unsigned i=0; i<n->mNumMeshes; ++i) {
    const auto* m = s->mMeshes[n->mMeshes[i]];
    for (unsigned j=0; j<m->mNumFaces; ++j) {
      const auto& f = m->mFaces[j];
      if (f.mNumIndices != 3) continue;
      Tri t;
      for (int k=0; k<3; ++k) t[k] = transform * m->mVertices[f.mIndices[k]];
      triangles.push_back(t);
    }
  }
  for (unsigned i=0; i<n->mNumChildren; ++i) visit(s,n->mChildren[i],transform,triangles);
}
int main(int argc,char** argv) {
  if (argc!=3) return 2;
  Assimp::Importer importer;
  const auto* scene = importer.ReadFile(argv[1], aiProcess_GenNormals |
      aiProcess_Triangulate | aiProcess_JoinIdenticalVertices |
      aiProcess_SortByPType | aiProcess_OptimizeGraph);
  if (!scene) {std::cerr<<importer.GetErrorString(); return 3;}
  std::vector<Tri> triangles; visit(scene,scene->mRootNode,aiMatrix4x4(),triangles);
  if(triangles.empty()) return 4;
  std::ofstream out(argv[2],std::ios::binary);
  for(const auto& t:triangles) for(const auto& p:t) {
    float xyz[3] = {p.x,p.y,p.z}; out.write(reinterpret_cast<const char*>(xyz),sizeof(xyz));
  }
  std::cout << triangles.size() << " triangles\n";
  return out.good()?0:5;
}
