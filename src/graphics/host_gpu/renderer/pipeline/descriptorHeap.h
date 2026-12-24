#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <deque>
#include <mutex>
#include <unordered_map>

namespace Libs::Graphics {

struct GraphicContext;
class MasterSemaphore;

class DescriptorPoolManager {
public:
	DescriptorPoolManager(GraphicContext& graphics, MasterSemaphore& master_semaphore);
	~DescriptorPoolManager();
	KYTY_CLASS_NO_COPY(DescriptorPoolManager);
	[[nodiscard]] static uint64_t NewLayoutId();

	// A set for the command buffer being recorded (the scheduler's current tick).
	[[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout layout, uint64_t layout_id);
	// The record packets: the same for the command buffer of `tick` (the recording thread's heap, whose commits run
	// later than the scheduler's tick moves on). A pool that runs out is retired at `tick`.
	[[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout layout, uint64_t layout_id, uint64_t tick);

private:
	static constexpr uint32_t DescriptorSetBatch = 32;

	struct Batch {
		struct InFlight {
			vk::DescriptorSet set;
			uint64_t tick;
		};
		std::array<vk::DescriptorSet, DescriptorSetBatch> sets {};
		uint32_t                                          size       = 0;
		uint32_t                                          allocation = DescriptorSetBatch;
		std::deque<InFlight>                              in_flight;
	};

	[[nodiscard]] bool Allocate(vk::DescriptorSetLayout layout, Batch& batch);
	void               CreateDescriptorPool();

	GraphicContext&  m_graphics;
	MasterSemaphore& m_master_semaphore;
	std::mutex                                          m_mutex;
	vk::DescriptorPool                                  m_current_pool = nullptr;
	uint64_t                                            m_current_pool_tick = 0;
	std::deque<std::pair<vk::DescriptorPool, uint64_t>> m_pending_pools;
	std::unordered_map<uint64_t, Batch>                  m_sets;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
