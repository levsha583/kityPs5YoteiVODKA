#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/passes/ShaderInfoCollection.h"
#include "graphics/shader/shader.h"
#include "spirv-tools/libspirv.hpp"
#include <spirv/unified1/spirv.hpp>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {
namespace {
using u32 = uint32_t;

void Require(const char* name, const char* stage, bool ok, const std::string& message) {
    if (ok) return;
    std::fprintf(stderr, "%s [%s]: %s\n", name, stage, message.c_str());
    std::exit(1);
}

void ValidateSpirv(const char* name, const std::vector<u32>& spirv) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::string detail;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&,
                                 const char* message) { detail += message; });
    Require(name, "SPIR-V validation", tools.Validate(spirv), detail);
}

void CheckSampleOffsetDescriptorIndex(bool expected_match) {
  constexpr const char *name = "SampleOffsetDescriptorIndex";
  constexpr uint32_t mapping_capacity = 1793u;
  using namespace ShaderRecompiler::IR;

  Program program{};
  program.stage = ShaderType::Compute;
  program.wave_size = 32;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.shader_info_complete = true;
  program.block_storage.push_back(std::make_unique<Block>());
  auto *block = program.block_storage.back().get();
  program.blocks.push_back(block);

  auto &key = block->AppendNewInst(ValueOpcode::LaneId);
  auto &image =
      block->AppendNewInst(ValueOpcode::GetImageResource,
                           {Value(&key), Value(0u), Value(0u), Value(0u),
                            Value(0u), Value(0u), Value(0u), Value(0u)});
  image.SetFlags<uint32_t>(0u);
  auto &sampler =
      block->AppendNewInst(ValueOpcode::GetSamplerResource,
                           {Value(0u), Value(0u), Value(0u), Value(0u)});
  sampler.SetFlags<uint32_t>(0u);
  auto &address = block->AppendNewInst(
      ValueOpcode::MakeImageAddress,
      {Value(0u), Value(0u), Value(0u), Value(0u), Value(0u), Value(0u),
       Value(0u), Value(0u), Value(0u), Value(0u), Value(0u), Value(0u),
       Value(0u)});
  address.SetArg(0, Value(8u)); // Beyond Vulkan's portable constant-offset range.
  MemoryInfo memory{};
  memory.kind = ResourceKind::Image;
  memory.resource = 0;
  memory.sampler = 0;
  memory.dmask = 0xf;
  memory.image_sample_flags = ShaderRecompiler::Decoder::ImageSampleFlagLevelZero |
                              ShaderRecompiler::Decoder::ImageSampleFlagOffset;
  memory.image_dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
  memory.image_address_components = 3;
  program.memory_info.push_back(memory);
  const MemoryFlags memory_flags{0u, 0x10f0u};
  uint64_t memory_flag_bits = 0;
  std::memcpy(&memory_flag_bits, &memory_flags, sizeof(memory_flags));
  auto &sample = block->AppendNewInst(
      ValueOpcode::ImageSampleRaw,
      {Value(&image), Value(&sampler), Value(&address), Value(true)}, memory_flag_bits);
  auto &sample_x = block->AppendNewInst(ValueOpcode::CompositeExtractU32x4,
                                        {Value(&sample), Value(0u)});
  block->AppendNewInst(ValueOpcode::ReferenceU32, {Value(&sample_x)});

  program.descriptor_sources.resize(2);
  program.descriptor_sources[0].dword_count = 8;
  program.descriptor_sources[0].indirect_descriptor =
      DescriptorSource::IndirectDescriptor{
          .selector = DescriptorSource::IndirectDescriptor::SelectorRead{
              .source = 0, .stride = 224, .offset = 12},
          .table_source = 0, .table_stride = 32};
  program.descriptor_sources[1].dword_count = 4;

  ImageResource root{};
  root.source = 0;
  root.first_use_pc = 0x10f0u;
  root.resource_class = ImageResourceClass::Sampled;
  root.numeric_class = Prospero::TextureNumericClass::Float;
  root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
  root.read = true;
  root.indirect_root = 0;
  root.indirect_mapping_offset = 0;
	root.indirect_search_iterations = std::bit_width(mapping_capacity);
  root.indirect_resources = {0u, 1u};
  auto candidate = root;
	candidate.indirect_search_iterations = 0;
  candidate.indirect_resources.clear();
  program.info.images = {root, candidate};
  program.info.samplers.push_back({1u, 0x10f0u});
  program.info.sampled_pairs.push_back({0u, 0u, 0x10f0u});

  ShaderComputeInputInfo compute{};
  program.shader_info_complete = false;
  CollectShaderInfo(program, {.compute = &compute});
  auto spirv = ShaderRecompiler::Spirv::EmitProgram(program,
                                                    {.compute = &compute});
  ValidateSpirv(name, spirv);
  std::vector<u32> indexed_slot(spirv[3]);
  std::vector<u32> image_pointer(spirv[3]);
  std::vector<u32> sampled_source(spirv[3]);
  u32 queried_image = 0;
  u32 sampled_image = 0;
  for (size_t offset = 5; offset < spirv.size();) {
    const auto words = std::span<const u32>(spirv).subspan(offset, spirv[offset] >> 16u);
    switch (static_cast<spv::Op>(words[0] & 0xffffu)) {
      case spv::OpAccessChain: indexed_slot[words[2]] = words.back(); break;
      case spv::OpLoad: image_pointer[words[2]] = words[3]; break;
      case spv::OpSampledImage: sampled_source[words[2]] = words[3]; break;
      case spv::OpImageQuerySizeLod: queried_image = words[3]; break;
      case spv::OpImageSampleExplicitLod: sampled_image = sampled_source[words[3]]; break;
      default: break;
    }
    offset += words.size();
  }
  const auto query_slot = indexed_slot[image_pointer[queried_image]];
  const auto sample_slot = indexed_slot[image_pointer[sampled_image]];
  Require(name, "SPIR-V texture descriptor", query_slot != 0 && sample_slot != 0,
          "missing image query or sample descriptor index");
  Require(name, "descriptor selection", (query_slot == sample_slot) == expected_match,
          "query index " + std::to_string(query_slot) + " and sample index " + std::to_string(sample_slot));
  std::printf("[sample offset] query slot ID %u, sample slot ID %u: %s\n",
              query_slot, sample_slot, expected_match ? "match" : "baseline mismatch");
}

}
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    if (std::strcmp(argv[1], "baseline") == 0) {
        Libs::Graphics::CheckSampleOffsetDescriptorIndex(false);
    } else if (std::strcmp(argv[1], "fixed") == 0) {
        Libs::Graphics::CheckSampleOffsetDescriptorIndex(true);
    } else {
        return 2;
    }
}
