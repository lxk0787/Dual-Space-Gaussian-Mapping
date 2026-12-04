// ROS-free transport adapter, not a tracking or semantic algorithm.
// Matches the upstream RosMetaDataListener's sink timing and Metadata::add.
// The producer atomically replaces a complete {"features": ...} snapshot.
#include <config_utilities/config.h>
#include <config_utilities/dynamic_config.h>
#include <hydra/backend/backend_module.h>
#include <fstream>
#include <stdexcept>

namespace hydra {
class DaaamFileMetadata : public BackendModule::Sink {
 public:
  struct Config { std::string path; };
  explicit DaaamFileMetadata(const Config& config) : path_(config.path) {
    if (path_.empty()) throw std::invalid_argument("DAAAM metadata path is empty");
  }
  void call(uint64_t, const DynamicSceneGraph& graph,
            const kimera_pgmo::DeformationGraph&) const override {
    std::ifstream stream(path_);
    if (!stream) return;  // No captions have completed yet.
    nlohmann::json data;
    stream >> data;  // Invalid transport content is an error, never ignored.
    if (!data.is_object() || !data.contains("features") || !data["features"].is_object())
      throw std::invalid_argument("Invalid DAAAM feature snapshot");
    const_cast<DynamicSceneGraph&>(graph).metadata.add(data);
  }
 private:
  std::string path_;
};
void declare_config(DaaamFileMetadata::Config& config) {
  config::name("DaaamFileMetadata::Config");
  config::field(config.path, "path");
}
static const auto registration =
    config::RegistrationWithConfig<BackendModule::Sink, DaaamFileMetadata,
                                   DaaamFileMetadata::Config>("DaaamFileMetadata");
}  // namespace hydra
