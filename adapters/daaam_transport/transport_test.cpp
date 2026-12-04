#include "file_metadata_sink.cpp"
#include <hydra/utils/daaam_labels.h>
#include <filesystem>
#include <unistd.h>

int main() {
  const auto path = (std::filesystem::temp_directory_path() /
                    ("daaam-transport-test-" + std::to_string(getpid()) + ".json")).string();
  hydra::DaaamFileMetadata sink({path});
  hydra::DynamicSceneGraph graph;
  kimera_pgmo::DeformationGraph deformation;
  sink.call(0, graph, deformation);
  if (!graph.metadata.get().empty()) throw std::runtime_error("Premature evidence");
  const nlohmann::json payload = {{"features", {
    {"1", {{"clip_feature", {1., 0.}}, {"sentence_embedding_feature", nullptr}}},
    {"2", {{"clip_feature", {1., 0.}}, {"sentence_embedding_feature", nullptr}}}}}};
  { std::ofstream out(path); out << payload; }
  sink.call(1, graph, deformation);
  if (graph.metadata.get() != payload) throw std::runtime_error("Transport changed feature payload");
  if (hydra::DaaamLabels::getScore(graph, 1, 2) < .999f)
    throw std::runtime_error("Native identity merge score cannot consume transported features");
  sink.call(2, graph, deformation);
  if (graph.metadata.get() != payload) throw std::runtime_error("Repeated snapshot changed evidence");
  { std::ofstream out(path); out << "{\"wrong\":1}"; }
  bool rejected = false;
  try { sink.call(3, graph, deformation); } catch (const std::invalid_argument&) { rejected = true; }
  std::filesystem::remove(path);
  if (!rejected) throw std::runtime_error("Invalid payload was silently accepted");
  return 0;
}
