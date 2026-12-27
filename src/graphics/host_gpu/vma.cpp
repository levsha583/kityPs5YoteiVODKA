#include "graphics/guest_gpu/stallWatch.h" // KYTY_DIAG_STALL_WATCH_DRIVER_MS
#include "common/slowFrame.h" // KYTY_TRACE_SLOW_FRAMES (diagnostic)
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/guest_gpu/chunkCensus.h"
#include "graphics/host_gpu/renderer/perfCounters.h"
#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/alignment.h"
#include "common/assert.h"
#include "common/envDefaults.h"
#include "common/envRead.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

bool VramGcFixEnabled() {
	static const bool on = [] {
		// Default from Common::EnvDefaults; =0 turns it off.
		const char* value   = Common::EnvOrDefault("KYTY_VRAM_GC_FIX");
		const bool  enabled = value != nullptr && value[0] == '1';
		if (enabled) {
			std::fprintf(stderr, "VRAM_GC_FIX enabled (texture collector scans past unfreeable images; GPU-written "
			                     "color images are downloaded before they are freed)\n");
		}
		return enabled;
	}();
	return on;
}

bool VramBudgetEnabled() {
	static const bool on = [] {
		// Default from Common::EnvDefaults; =0 turns it off.
		const char* value   = Common::EnvOrDefault("KYTY_VRAM_BUDGET");
		const bool  enabled = value != nullptr && value[0] == '1';
		if (enabled) {
			std::fprintf(stderr, "VRAM_BUDGET enforcement enabled (target = min(KYTY_VRAM_BUDGET_MB cap, driver budget "
			                     "- 1 GiB), re-read every collector run; images are evicted before new ones are "
			                     "created over it)\n");
		}
		return enabled;
	}();
	return on;
}

// KYTY_VRAM_BUDGET_MB=<n>: the caches size their garbage-collection thresholds for at most n MiB.
static uint64_t VramBudgetCap() {
	static const uint64_t cap = [] {
		const char* value = std::getenv("KYTY_VRAM_BUDGET_MB"); // default 11264 (user limit: 11 GB); =0 turns the cap off
		const auto  mib   = value != nullptr ? std::strtoull(value, nullptr, 10) : 11264ull;
		if (mib != 0) std::fprintf(stderr, "VRAM_BUDGET cap=%lluMiB\n", static_cast<unsigned long long>(mib));
		return mib << 20u;
	}();
	return cap;
}

// KYTY_TRACE_PERF (PERF device_memory): every vkAllocateMemory / vkFreeMemory of the allocator, timed ("slow runs",
// 19.10: in 6 of 7 slow runs a 256 MiB VMA block was freed and allocated again every few seconds).
namespace {
struct DeviceMemoryCalls {
	std::atomic<uint64_t> allocs {0}, alloc_bytes {0}, alloc_ns {0}, alloc_max_ns {0}, big_allocs {0};
	std::atomic<uint64_t> frees {0}, free_ns {0}, big_frees {0};
	std::atomic<uint64_t> buffer_creates {0};
};
DeviceMemoryCalls      g_memory_calls;
PFN_vkAllocateMemory   g_real_allocate = nullptr;
PFN_vkFreeMemory       g_real_free     = nullptr;
PFN_vkCreateBuffer     g_real_create_buffer = nullptr;
constexpr VkDeviceSize BigBytes        = VkDeviceSize {128} << 20u;
thread_local uint64_t  t_allocs        = 0; // this thread's vkAllocateMemory calls (which image creations allocated)
// Thread-local driver totals for a single slow vmaCreateImage call.
PFN_vkCreateImage g_real_create_image = nullptr;
thread_local uint64_t t_alloc_ns = 0, t_native_image_ns = 0, t_native_images = 0;
// Images whose creation allocated device memory (dedicated or a new block): count per format/size/usage.
std::mutex                                g_image_alloc_mutex;
std::unordered_map<std::string, uint64_t> g_image_allocs;
std::atomic<uint64_t>                     g_image_alloc_calls {0}, g_image_creates {0}, g_image_deletes {0};
// Texture relocation: the size of every live VkDeviceMemory (vkFreeMemory is not given it) and the frees since start, so a
// batch counts the blocks and bytes it gave back from the driver calls themselves.
std::mutex                                g_memory_size_mutex;
struct MemoryRecord {
	VkDeviceSize bytes = 0;
	uint32_t     type = 0;
	const char*  dedicated = "unknown";
};
std::unordered_map<VkDeviceMemory, MemoryRecord> g_memory_sizes;
uint64_t                                  g_memory_frees = 0, g_memory_freed_bytes = 0;

uint64_t NanosSince(std::chrono::steady_clock::time_point start) {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

// Only callbacks made synchronously inside the timed vmaCreateImage interval
// contribute to the deltas. Other calls on this thread cancel at the snapshot.
struct ImagePhase {
	uint64_t ns = 0, calls = 0;
};
struct ImageDriverTimes {
	ImagePhase requirements, bind, bind2, budget;
};
thread_local ImageDriverTimes t_image_driver;
struct ImageDriverScope {
	ImagePhase& phase;
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	~ImageDriverScope() {
		phase.ns += NanosSince(start);
		++phase.calls;
	}
};

VKAPI_ATTR void VKAPI_CALL TimedImageRequirements(VkDevice device, VkImage image, VkMemoryRequirements* out) {
	ImageDriverScope scope {t_image_driver.requirements};
	VULKAN_HPP_DEFAULT_DISPATCHER.vkGetImageMemoryRequirements(device, image, out);
}

VKAPI_ATTR void VKAPI_CALL TimedImageRequirements2(VkDevice device, const VkImageMemoryRequirementsInfo2* info,
                                                  VkMemoryRequirements2* out) {
	ImageDriverScope scope {t_image_driver.requirements};
	VULKAN_HPP_DEFAULT_DISPATCHER.vkGetImageMemoryRequirements2(device, info, out);
}

VKAPI_ATTR VkResult VKAPI_CALL TimedImageBind(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset) {
	ImageDriverScope scope {t_image_driver.bind};
	return VULKAN_HPP_DEFAULT_DISPATCHER.vkBindImageMemory(device, image, memory, offset);
}

VKAPI_ATTR VkResult VKAPI_CALL TimedImageBind2(VkDevice device, uint32_t count, const VkBindImageMemoryInfo* infos) {
	ImageDriverScope scope {t_image_driver.bind2};
	return VULKAN_HPP_DEFAULT_DISPATCHER.vkBindImageMemory2(device, count, infos);
}

VKAPI_ATTR void VKAPI_CALL TimedHeapProperties2(VkPhysicalDevice device, VkPhysicalDeviceMemoryProperties2* out) {
	ImageDriverScope scope {t_image_driver.budget};
	VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceMemoryProperties2(device, out);
}

// VMA's KHR function slots also serve the promoted core calls on Vulkan 1.3.
// Leave missing functions unset for VMA's normal dynamic lookup.
void InstallImageTimers(VmaVulkanFunctions& functions) {
	const auto& api = VULKAN_HPP_DEFAULT_DISPATCHER;
	if (api.vkGetImageMemoryRequirements) functions.vkGetImageMemoryRequirements = TimedImageRequirements;
	if (api.vkGetImageMemoryRequirements2) functions.vkGetImageMemoryRequirements2KHR = TimedImageRequirements2;
	if (api.vkBindImageMemory) functions.vkBindImageMemory = TimedImageBind;
	if (api.vkBindImageMemory2) functions.vkBindImageMemory2KHR = TimedImageBind2;
	if (api.vkGetPhysicalDeviceMemoryProperties2) functions.vkGetPhysicalDeviceMemoryProperties2KHR = TimedHeapProperties2;
}

VKAPI_ATTR VkResult VKAPI_CALL TimedCreateImage(VkDevice device, const VkImageCreateInfo* info,
                                               const VkAllocationCallbacks* callbacks, VkImage* image) {
	const auto start = std::chrono::steady_clock::now();
	const auto result = g_real_create_image(device, info, callbacks, image);
	t_native_image_ns += NanosSince(start);
	++t_native_images;
	return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CountedCreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
	                                                const VkAllocationCallbacks* callbacks, VkBuffer* buffer) {
	g_memory_calls.buffer_creates.fetch_add(1, std::memory_order_relaxed);
	return g_real_create_buffer(device, info, callbacks, buffer);
}

VKAPI_ATTR VkResult VKAPI_CALL TimedAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info,
                                                   const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory) {
	const Common::SlowFrame::Scope slow_frame_scope(Common::SlowFrame::MemAlloc); // KYTY_TRACE_SLOW_FRAMES
	const auto     start  = std::chrono::steady_clock::now();
	const StallWatch::DriverCallMark driver_mark(Common::SlowFrame::t_exec); // KYTY_DIAG_STALL_WATCH_DRIVER_MS
	const VkResult result = g_real_allocate(device, info, callbacks, memory);
	const uint64_t ns     = NanosSince(start);
	auto&          c      = g_memory_calls;
	c.allocs.fetch_add(1, std::memory_order_relaxed);
	t_allocs++;
	t_alloc_ns += ns;
	c.alloc_bytes.fetch_add(info->allocationSize, std::memory_order_relaxed);
	c.alloc_ns.fetch_add(ns, std::memory_order_relaxed);
	if (info->allocationSize >= BigBytes) c.big_allocs.fetch_add(1, std::memory_order_relaxed);
	const bool trace = Common::SlowFrame::Threshold() != 0u;
	const char* kind = "no";
	if (trace) {
		for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
			if (next->sType != VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) continue;
			const auto* dedicated = reinterpret_cast<const VkMemoryDedicatedAllocateInfo*>(next);
			if (dedicated->buffer != VK_NULL_HANDLE) kind = "buffer";
			else if (dedicated->image != VK_NULL_HANDLE) kind = "image";
			break;
		}
	}
	if (trace && ns >= 5'000'000u) {
		std::fprintf(stderr, "SLOW_ALLOC MiB=%.1f ms=%.1f type=%u dedicated=%s exec=%d\n",
		             static_cast<double>(info->allocationSize) / 1048576.0, static_cast<double>(ns) / 1e6,
		             info->memoryTypeIndex, kind,
		             Common::SlowFrame::t_exec ? 1 : 0);
	}
	uint64_t max = c.alloc_max_ns.load(std::memory_order_relaxed);
	while (ns > max && !c.alloc_max_ns.compare_exchange_weak(max, ns, std::memory_order_relaxed)) {
	}
	if (result == VK_SUCCESS) {
		std::lock_guard lock(g_memory_size_mutex);
		g_memory_sizes[*memory] = {info->allocationSize, info->memoryTypeIndex, kind};
	}
	return result;
}

VKAPI_ATTR void VKAPI_CALL TimedFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* callbacks) {
	const Common::SlowFrame::Scope slow_frame_scope(Common::SlowFrame::MemFree); // KYTY_TRACE_SLOW_FRAMES
	// Detach before the driver can recycle the handle. Never hold the tracking
	// mutex across Vulkan or logging. Publish freed-byte totals only on return.
	MemoryRecord record;
	{
		std::lock_guard lock(g_memory_size_mutex);
		if (const auto found = g_memory_sizes.find(memory); found != g_memory_sizes.end()) {
			record = found->second;
			g_memory_sizes.erase(found);
		}
	}
	const auto start = std::chrono::steady_clock::now();
	g_real_free(device, memory, callbacks);
	const uint64_t ns = NanosSince(start);
	g_memory_calls.frees.fetch_add(1, std::memory_order_relaxed);
	g_memory_calls.free_ns.fetch_add(ns, std::memory_order_relaxed);
	{
		std::lock_guard lock(g_memory_size_mutex);
		g_memory_frees++;
		g_memory_freed_bytes += record.bytes;
	}
	static thread_local bool sampled = false;
	if (Common::SlowFrame::Threshold() != 0u && (!sampled || ns >= 5'000'000u)) {
		std::fprintf(stderr, "DEVICE_FREE ms=%.3f bytes=%llu type=%u dedicated=%s exec=%d sample=%d\n",
		             static_cast<double>(ns) / 1e6, static_cast<unsigned long long>(record.bytes),
		             record.type, record.dedicated, Common::SlowFrame::t_exec ? 1 : 0, sampled ? 0 : 1);
		sampled = true;
	}
}
} // namespace

namespace {
// A deleted image (with its memory) is kept for up to 4 s (256 images, 384 in pd mode, 512 MiB) and handed to the next creation
// with the same create info instead of destroying one and creating another (the game's 1080p depth buffer and its R32/S8
// aliases are created and destroyed every frame). The contents of a new image are undefined either way (initial layout
// Undefined).
struct RecycleKey {
	VkImageCreateFlags    flags   = 0;
	VkImageType           type    = VK_IMAGE_TYPE_2D;
	VkFormat              format  = VK_FORMAT_UNDEFINED;
	VkExtent3D            extent  = {};
	uint32_t              levels  = 0;
	uint32_t              layers  = 0;
	VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
	VkImageUsageFlags     usage   = 0;
	bool operator==(const RecycleKey& o) const {
		return flags == o.flags && type == o.type && format == o.format && extent.width == o.extent.width &&
		       extent.height == o.extent.height && extent.depth == o.extent.depth && levels == o.levels &&
		       layers == o.layers && samples == o.samples && usage == o.usage;
	}
};
struct RecycledImage {
	RecycleKey                            key;
	VkImage                               image      = VK_NULL_HANDLE;
	VmaAllocation                         allocation = nullptr;
	uint64_t                              bytes      = 0;
	std::chrono::steady_clock::time_point parked;
};
constexpr uint64_t RecycleMaxBytes  = uint64_t {512} << 20u;
constexpr auto     RecycleMaxAge    = std::chrono::seconds(4);
std::mutex                                g_recycle_mutex;
std::vector<RecycledImage>                g_recycled; // oldest first
uint64_t                                  g_recycled_bytes = 0;
std::unordered_map<VkImage, RecycleKey>   g_recyclable; // live images created through CreateImage with a plain create info
constexpr size_t RecycleMaxViewsPerImage = 16;
struct ParkedView77 {
	GraphicContext::RecycledImageViewKey first;
	vk::ImageView second;
	bool extra;
};
std::unordered_map<VkImage, std::vector<ParkedView77>> g_recycled_views;

// Called with g_recycle_mutex held. The extent selects a retention budget only.
// Lookup still requires the very same live image and the complete original key.
Raw70::ViewStats77* ViewPool77(const RecycleKey& owner, const GraphicContext::RecycledImageViewKey& key) {
	return Raw70::ViewTarget77(owner.extent.width, owner.extent.height, owner.extent.depth,
	                           static_cast<uint32_t>(owner.format), key.format, key.usage);
}
std::atomic<uint64_t>                     g_recycle_hits {0}, g_recycle_parks {0}, g_recycle_destroys {0};

// Only plain create infos (no pNext chain, exclusive, optimal tiling, undefined initial layout) are recycled.
bool RecycleKeyOf(const vk::ImageCreateInfo& info, RecycleKey& key) {
	if (info.pNext != nullptr || info.tiling != vk::ImageTiling::eOptimal ||
	    info.sharingMode != vk::SharingMode::eExclusive || info.initialLayout != vk::ImageLayout::eUndefined) {
		return false;
	}
	key.flags   = static_cast<VkImageCreateFlags>(info.flags);
	key.type    = static_cast<VkImageType>(info.imageType);
	key.format  = static_cast<VkFormat>(info.format);
	key.extent  = info.extent;
	key.levels  = info.mipLevels;
	key.layers  = info.arrayLayers;
	key.samples = static_cast<VkSampleCountFlagBits>(info.samples);
	key.usage   = static_cast<VkImageUsageFlags>(info.usage);
	return true;
}

// Destroys parked images past the age or count/byte limits (under g_recycle_mutex); `all` destroys every one.
void DestroyParkedViewsLocked(vk::Device device, VkImage img) {
	const auto it = g_recycled_views.find(img);
	if (it == g_recycled_views.end()) return;
	if (device != nullptr) {
		for (const auto& entry: it->second) {
			if (entry.second != nullptr) device.destroyImageView(entry.second, nullptr);
		}
	}
	g_recycled_views.erase(it);
}

void TrimRecycled(vk::Device device, VmaAllocator allocator, bool all) {
	const auto now = std::chrono::steady_clock::now();
	size_t     drop = 0;
	uint64_t   bytes = g_recycled_bytes;
	while (drop < g_recycled.size() &&
	       (all || now - g_recycled[drop].parked > RecycleMaxAge || g_recycled.size() - drop > Raw70::ParkLimit() ||
	        bytes > RecycleMaxBytes)) {
		bytes -= g_recycled[drop].bytes;
		drop++;
	}
	if (drop == 0) return;
	// A command in the ring may still name these images.
	CommandRecorder::DrainBeforeDestroy();
	for (size_t i = 0; i < drop; i++) {
		DestroyParkedViewsLocked(device, g_recycled[i].image);
		vmaDestroyImage(allocator, g_recycled[i].image, g_recycled[i].allocation);
		g_recycle_destroys.fetch_add(1, std::memory_order_relaxed);
	}
	g_recycled.erase(g_recycled.begin(), g_recycled.begin() + static_cast<std::ptrdiff_t>(drop));
	g_recycled_bytes = bytes;
}
} // namespace

std::string TakeDeviceMemoryCallStats() {
	auto& c = g_memory_calls;
	char  text[256];
	std::snprintf(text, sizeof(text),
	              "allocs=%llu alloc_MiB=%llu alloc_ms=%.1f alloc_max_ms=%.2f big_allocs=%llu frees=%llu free_ms=%.1f",
	              static_cast<unsigned long long>(c.allocs.exchange(0)),
	              static_cast<unsigned long long>(c.alloc_bytes.exchange(0) >> 20u),
	              static_cast<double>(c.alloc_ns.exchange(0)) / 1e6, static_cast<double>(c.alloc_max_ns.exchange(0)) / 1e6,
	              static_cast<unsigned long long>(c.big_allocs.exchange(0)), static_cast<unsigned long long>(c.frees.exchange(0)),
	              static_cast<double>(c.free_ns.exchange(0)) / 1e6);
	std::string line = text;
	std::snprintf(text, sizeof(text), " vma_buffer_creates=%llu image_creates=%llu image_deletes=%llu image_allocs=%llu top[",
	              static_cast<unsigned long long>(c.buffer_creates.exchange(0)),
	              static_cast<unsigned long long>(g_image_creates.exchange(0)),
	              static_cast<unsigned long long>(g_image_deletes.exchange(0)),
	              static_cast<unsigned long long>(g_image_alloc_calls.exchange(0)));
	line += text;
	std::vector<std::pair<uint64_t, std::string>> top;
	{
		std::lock_guard lock(g_image_alloc_mutex);
		for (const auto& [key, n]: g_image_allocs) top.emplace_back(n, key);
		g_image_allocs.clear();
	}
	std::sort(top.begin(), top.end(), std::greater<>());
	for (size_t i = 0; i < top.size() && i < 8u; ++i) {
		line += (i == 0 ? "" : " ") + top[i].second + "x" + std::to_string(top[i].first);
	}
	line += "]";
	{
		std::lock_guard lock(g_recycle_mutex);
		std::snprintf(text, sizeof(text), " recycle hits=%llu parks=%llu destroys=%llu parked=%zu/%lluMiB",
		              static_cast<unsigned long long>(g_recycle_hits.exchange(0)),
		              static_cast<unsigned long long>(g_recycle_parks.exchange(0)),
		              static_cast<unsigned long long>(g_recycle_destroys.exchange(0)), g_recycled.size(),
		              static_cast<unsigned long long>(g_recycled_bytes >> 20u));
		line += text;
	}
	return line;
}

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	g_real_allocate                 = VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory;
	g_real_free                     = VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory;
	if (g_real_allocate != nullptr && g_real_free != nullptr) {
		functions.vkAllocateMemory = TimedAllocateMemory;
		functions.vkFreeMemory     = TimedFreeMemory;
	}
	if (Common::SlowFrame::Threshold() != 0u && VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateImage != nullptr) {
		g_real_create_image = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateImage;
		functions.vkCreateImage = TimedCreateImage;
		InstallImageTimers(functions);
	}
	if (Common::EnvRead::PerfLines() && VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateBuffer != nullptr) {
		g_real_create_buffer = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateBuffer;
		functions.vkCreateBuffer = CountedCreateBuffer;
	}

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.preferredLargeHeapBlockSize = 64ull * 1024ull * 1024ull;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}
	if (memory_priority_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT;
	}

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}

	const char* pool_env = std::getenv("KYTY_VMA_BUFFER_POOL");
	if (pool_env == nullptr || pool_env[0] != '0') {
		VkBufferCreateInfo probe_buf {};
		probe_buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		probe_buf.size  = 65536;
		probe_buf.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
		                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
		                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
		                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		VmaAllocationCreateInfo probe_alloc {};
		probe_alloc.usage         = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		probe_alloc.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		uint32_t mem_type_idx     = 0;
		if (vmaFindMemoryTypeIndexForBufferInfo(allocator, &probe_buf, &probe_alloc, &mem_type_idx) == VK_SUCCESS) {
			VmaPoolCreateInfo pool_info {};
			pool_info.memoryTypeIndex = mem_type_idx;
			pool_info.priority        = memory_priority_ext_enabled ? 1.0f : 0.0f;
			if (vmaCreatePool(allocator, &pool_info, &device_buffer_pool) == VK_SUCCESS) {
				LOGF("VMA dedicated device-local buffer pool created (memType=%u, priority=%.1f)\n",
				     mem_type_idx, pool_info.priority);
			}
		}
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	{
		std::lock_guard lock(g_recycle_mutex);
		TrimRecycled(device, allocator, true);
		if (device != nullptr) {
			for (auto& [img, vec]: g_recycled_views) {
				for (const auto& entry: vec) {
					if (entry.second != nullptr) device.destroyImageView(entry.second, nullptr);
				}
			}
		}
		g_recycled_views.clear();
		g_recyclable.clear();
	}
	if (device_buffer_pool != nullptr) {
		vmaDestroyPool(allocator, device_buffer_pool);
		device_buffer_pool = nullptr;
	}
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = GetPhysicalDeviceMemoryProperties();
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

void GraphicContext::GetDeviceLocalMemoryStats(uint64_t& usage, uint64_t& budget, uint64_t& blocks,
                                               uint64_t& allocated) const {
	usage = budget = blocks = allocated = 0;
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto& properties = GetPhysicalDeviceMemoryProperties();
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		if (!(properties.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal)) continue;
		usage += budgets[i].usage;
		budget += budgets[i].budget;
		blocks += budgets[i].statistics.blockBytes;
		allocated += budgets[i].statistics.allocationBytes;
	}
}

void GraphicContext::GetMemoryCounts(uint64_t& device_blocks, uint64_t& device_allocations,
                                     uint64_t& host_block_bytes) const {
	device_blocks = device_allocations = host_block_bytes = 0;
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto& properties = GetPhysicalDeviceMemoryProperties();
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		if (properties.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			device_blocks += budgets[i].statistics.blockCount;
			device_allocations += budgets[i].statistics.allocationCount;
		} else {
			host_block_bytes += budgets[i].statistics.blockBytes;
		}
	}
}

void GraphicContext::GetVramBudgetState(uint64_t& target, uint64_t& effective) const {
	uint64_t usage = 0, budget = 0, blocks = 0, allocated = 0;
	GetDeviceLocalMemoryStats(usage, budget, blocks, allocated);
	static const uint64_t headroom_pct = [] {
		if (const char* v = std::getenv("KYTY_VRAM_HEADROOM_PCT"); v != nullptr) {
			const auto p = std::strtoull(v, nullptr, 10);
			if (p >= 5u && p <= 40u) return static_cast<uint64_t>(p);
		}
		return 15ull; // 85% target of live VK_EXT_memory_budget on any GPU
	}();
	const uint64_t cap   = VramBudgetCap();
	const uint64_t limit = (budget * (100ull - headroom_pct)) / 100ull;
	target                   = budget == 0 ? 0 : cap != 0 ? std::min(limit, cap) : limit;
	// Free space inside VMA blocks is reused by new allocations before any block is added: eviction cannot
	// lower it, and counting it would make the collectors evict for nothing.
	const uint64_t empty        = blocks > allocated ? blocks - allocated : 0;
	// Keep VMA's full empty-block credit below 94% of live budget so camera pans never trigger false GC thrash,
	// and drop the credit to 0 once real usage reaches 94% so GC always engages before 100% WDDM PCIe paging.
	const uint64_t raw_critical = (budget * 94ull) / 100ull;
	const uint64_t credit       = (budget != 0 && usage >= raw_critical) ? 0ull : empty;
	effective                   = usage > credit ? usage - credit : 0;
}


uint64_t GraphicContext::GetAllocationSize(VmaAllocation allocation) const {
	if (allocator == nullptr || allocation == nullptr) {
		return 0;
	}
	VmaAllocationInfo info {};
	vmaGetAllocationInfo(allocator, allocation, &info);
	return info.size;
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	const uint64_t cap = VramBudgetCap();
	if (discrete) {
		const auto result = budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
		return cap != 0 ? std::min(result, cap) : result;
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 const ImageRelocation* relocation) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);
	const Common::SlowFrame::Scope create_scope(Common::SlowFrame::ImageCreate);

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (memory_priority_ext_enabled) {
		const bool high_prio = bool(image_info.usage & (vk::ImageUsageFlagBits::eColorAttachment |
		                                                vk::ImageUsageFlagBits::eDepthStencilAttachment |
		                                                vk::ImageUsageFlagBits::eStorage));
		alloc_info.priority = high_prio ? 1.0f : 0.5f;
	}
	if (relocation != nullptr) {
		// Texture relocation: the old image's memory type (AUTO_PREFER_DEVICE may pick the BAR type), the fullest block with room
		// (VMA walks its blocks fullest first), no new block unless the batch allows one, and never a parked image (its
		// allocation may sit in a block being emptied).
		alloc_info.flags |= VMA_ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT;
		if (!relocation->allow_new_block) alloc_info.flags |= VMA_ALLOCATION_CREATE_NEVER_ALLOCATE_BIT;
		alloc_info.memoryTypeBits = 1u << relocation->memory_type;
	}

	vk::Image::CType native_image = VK_NULL_HANDLE;
	const uint64_t    allocs_before = t_allocs; // KYTY_TRACE_PERF: PERF device_memory
	RecycleKey        key {};
	const bool        recyclable = RecycleKeyOf(image_info, key);
	bool              reused     = false;
	if (recyclable && relocation == nullptr) {
		const Common::SlowFrame::Scope pool_scope(Common::SlowFrame::ImagePool);
		std::lock_guard lock(g_recycle_mutex);
		const Common::SlowFrame::Scope locked_scope(Common::SlowFrame::ImageLocked);
		{
			const Common::SlowFrame::Scope trim_scope(Common::SlowFrame::ImageTrim);
			TrimRecycled(device, allocator, false);
		}
		for (size_t i = g_recycled.size(); i-- > 0;) {
			if (g_recycled[i].key == key) {
				native_image     = g_recycled[i].image;
				image.allocation = g_recycled[i].allocation;
				g_recycled_bytes -= g_recycled[i].bytes;
				g_recycled.erase(g_recycled.begin() + static_cast<std::ptrdiff_t>(i));
				g_recycle_hits.fetch_add(1, std::memory_order_relaxed);
				reused = true;
				Common::SlowFrame::CountOne(Common::SlowFrame::ImageHit);
				break;
			}
		}
	}
	if (!reused) {
		if (Raw70::Metrics()) {
			Raw70::vma_calls.Add();
			// Recent matching creation parameters on this thread, not resource identity.
			if (recyclable && relocation == nullptr) {
				static thread_local RecycleKey recent[64] {};
				static thread_local size_t used = 0, cursor = 0;
				for (size_t i = 0; i < used; ++i) {
					if (recent[i] == key) {
						Raw70::repeat_shape.Add();
						break;
					}
				}
				recent[cursor] = key;
				cursor = (cursor + 1u) % 64u;
				if (used < 64) ++used;
			}
		}
		const bool trace = Common::SlowFrame::t_exec && Common::SlowFrame::Threshold() != 0u;
		const auto before_alloc = t_alloc_ns, before_calls = t_allocs;
		const auto before_create = t_native_image_ns, before_images = t_native_images;
		const auto before_driver = trace ? t_image_driver : ImageDriverTimes {};
		const uint64_t start = trace ? Common::SlowFrame::NowNs() : 0;
		const auto result = [&] {
			const Common::SlowFrame::Scope vma_scope(Common::SlowFrame::ImageVma);
			return static_cast<vk::Result>(
			    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info), &alloc_info,
			                   &native_image, &image.allocation, nullptr));
		}();
		const uint64_t elapsed = trace ? Common::SlowFrame::NowNs() - start : 0;
		// Snapshot before the post-call budget query. Residual includes allocator
		// bookkeeping, contention, scheduling and any uninstrumented driver calls.
		static thread_local bool sampled = false;
		if (trace && (!sampled || elapsed >= 5'000'000u)) {
			const auto delta = [](ImagePhase end, ImagePhase begin) {
				return ImagePhase {end.ns - begin.ns, end.calls - begin.calls};
			};
			const auto req = delta(t_image_driver.requirements, before_driver.requirements);
			const auto bind1 = delta(t_image_driver.bind, before_driver.bind);
			const auto bind2 = delta(t_image_driver.bind2, before_driver.bind2);
			const ImagePhase bind {bind1.ns + bind2.ns, bind1.calls + bind2.calls};
			const auto budget = delta(t_image_driver.budget, before_driver.budget);
			const auto measured = req.ns + bind.ns + budget.ns + (t_native_image_ns - before_create) + (t_alloc_ns - before_alloc);
			const double residual = (static_cast<double>(elapsed) - static_cast<double>(measured)) / 1e6;
			std::fprintf(stderr, "IMAGE_DRIVER ms=%.3f req_ms=%.3f req_calls=%llu bind_ms=%.3f bind_calls=%llu "
			                     "heap_ms=%.3f heap_calls=%llu residual_ms=%.3f sample=%d "
			                     "bind1_ms=%.3f bind1_calls=%llu bind2_ms=%.3f bind2_calls=%llu\n",
			             static_cast<double>(elapsed) / 1e6, static_cast<double>(req.ns) / 1e6,
			             static_cast<unsigned long long>(req.calls), static_cast<double>(bind.ns) / 1e6,
			             static_cast<unsigned long long>(bind.calls), static_cast<double>(budget.ns) / 1e6,
			             static_cast<unsigned long long>(budget.calls), residual, sampled ? 0 : 1,
			             static_cast<double>(bind1.ns) / 1e6, static_cast<unsigned long long>(bind1.calls),
			             static_cast<double>(bind2.ns) / 1e6, static_cast<unsigned long long>(bind2.calls));
			sampled = true;
		}
		if (elapsed >= 5'000'000u) {
			// Sample after VMA returns, outside allocator locks and the timed call.
			uint64_t usage = 0, budget = 0, blocks = 0, allocated = 0;
			GetDeviceLocalMemoryStats(usage, budget, blocks, allocated);
			std::fprintf(stderr, "SLOW_IMAGE_CREATE ms=%.3f native_ms=%.3f native_calls=%llu alloc_ms=%.3f alloc_calls=%llu "
			                     "format=%d extent=%ux%ux%u layers=%u mips=%u flags=0x%x usage=0x%x relocation=%d "
			                     "result=%d used_MiB=%llu budget_MiB=%llu blocks_MiB=%llu allocated_MiB=%llu\n",
			             static_cast<double>(elapsed) / 1e6, static_cast<double>(t_native_image_ns - before_create) / 1e6,
			             static_cast<unsigned long long>(t_native_images - before_images),
			             static_cast<double>(t_alloc_ns - before_alloc) / 1e6, static_cast<unsigned long long>(t_allocs - before_calls),
			             static_cast<int>(image_info.format), image_info.extent.width, image_info.extent.height, image_info.extent.depth,
			             image_info.arrayLayers, image_info.mipLevels, static_cast<unsigned>(image_info.flags),
			             static_cast<unsigned>(image_info.usage), relocation != nullptr ? 1 : 0, static_cast<int>(result),
			             static_cast<unsigned long long>(usage >> 20u), static_cast<unsigned long long>(budget >> 20u),
			             static_cast<unsigned long long>(blocks >> 20u), static_cast<unsigned long long>(allocated >> 20u));
		}
		if (result != vk::Result::eSuccess) {
			image.image = native_image;
			if (relocation == nullptr) LogMemoryBudget(); // a relocation without room is expected (counted no_room)
			return false;
		}
	}
	image.image = native_image;
	if (recyclable) {
		const Common::SlowFrame::Scope track_scope(Common::SlowFrame::ImageTrack);
		std::lock_guard lock(g_recycle_mutex);
		g_recyclable[native_image] = key;
	}

	g_image_creates.fetch_add(1, std::memory_order_relaxed);
	ChunkCensus::t_image_creates++; // KYTY_TRACE_CHUNK_CENSUS (hole)
	if (t_allocs != allocs_before) {
		g_image_alloc_calls.fetch_add(1, std::memory_order_relaxed);
		static const bool trace_allocs = [] {
			const char* v = std::getenv("KYTY_TRACE_PERF");
			return v != nullptr && v[0] != '\0' && v[0] != '0';
		}();
		if (trace_allocs) [[unlikely]] {
			char key[128];
			std::snprintf(key, sizeof(key), "%s/%ux%ux%u/l%u/m%u/u%x/f%x", vk::to_string(image_info.format).c_str(),
			              image_info.extent.width, image_info.extent.height, image_info.extent.depth, image_info.arrayLayers,
			              image_info.mipLevels, static_cast<uint32_t>(image_info.usage), static_cast<uint32_t>(image_info.flags));
			std::lock_guard lock(g_image_alloc_mutex);
			g_image_allocs[key]++;
		}
	}
	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	g_image_deletes.fetch_add(1, std::memory_order_relaxed);
	{
		// Parked, not destroyed (no drain: the image stays valid).
		std::lock_guard lock(g_recycle_mutex);
		const auto      found = g_recyclable.find(static_cast<VkImage>(image.image));
		if (found != g_recyclable.end()) {
			VmaAllocationInfo info {};
			vmaGetAllocationInfo(allocator, image.allocation, &info);
			g_recycled.push_back({found->second, static_cast<VkImage>(image.image), image.allocation, info.size,
			                      std::chrono::steady_clock::now()});
			g_recycled_bytes += info.size;
			g_recyclable.erase(found);
			g_recycle_parks.fetch_add(1, std::memory_order_relaxed);
			TrimRecycled(device, allocator, false);
			image.image      = nullptr;
			image.allocation = nullptr;
			return;
		}
	}
	std::vector<vk::ImageView> orphan_views;
	{
		std::lock_guard lock(g_recycle_mutex);
		if (const auto it = g_recycled_views.find(static_cast<VkImage>(image.image)); it != g_recycled_views.end()) {
			for (const auto& entry: it->second) orphan_views.push_back(entry.second);
			g_recycled_views.erase(it);
		}
	}
	// A command in the ring may still name this image (VMA does not go through the
	// dispatcher's destroy functions).
	CommandRecorder::DrainBeforeDestroy();
	if (device != nullptr) {
		for (const auto v: orphan_views) {
			if (v != nullptr) device.destroyImageView(v, nullptr);
		}
	}
	vmaDestroyImage(allocator, image.image, image.allocation);
	image.image      = nullptr;
	image.allocation = nullptr;
}

void GraphicContext::DestroyImageNow(VulkanImage& image) {
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);
	g_image_deletes.fetch_add(1, std::memory_order_relaxed);
	std::vector<vk::ImageView> orphan_views;
	{
		std::lock_guard lock(g_recycle_mutex);
		g_recyclable.erase(static_cast<VkImage>(image.image));
		if (const auto it = g_recycled_views.find(static_cast<VkImage>(image.image)); it != g_recycled_views.end()) {
			for (const auto& entry: it->second) orphan_views.push_back(entry.second);
			g_recycled_views.erase(it);
		}
	}
	CommandRecorder::DrainBeforeDestroy(); // as DeleteImage: VMA does not go through the dispatcher
	if (device != nullptr) {
		for (const auto v: orphan_views) {
			if (v != nullptr) device.destroyImageView(v, nullptr);
		}
	}
	vmaDestroyImage(allocator, image.image, image.allocation);
	image.image      = nullptr;
	image.allocation = nullptr;
}

void GraphicContext::TrimRecycledImages() {
	if (allocator == nullptr) return;
	std::lock_guard lock(g_recycle_mutex);
	TrimRecycled(device, allocator, true);
}

vk::ImageView GraphicContext::TakeRecycledImageView(vk::Image image, const RecycledImageViewKey& key) {
	if (image == nullptr) return nullptr;
	std::lock_guard lock(g_recycle_mutex);
	const auto vk_img = static_cast<VkImage>(image);
	Raw70::ViewStats77* stats = nullptr;
	if (Raw70::View77()) {
		const auto owner = g_recyclable.find(vk_img);
		Raw70::unpooled77 = owner == g_recyclable.end();
		if (Raw70::unpooled77) return nullptr;
		stats = ViewPool77(owner->second, key);
	}
	const auto it = g_recycled_views.find(vk_img);
	if (it == g_recycled_views.end()) {
		if (stats) stats->empty.Add();
		return nullptr;
	}
	auto& vec = it->second;
	for (size_t i = 0; i < vec.size(); ++i) {
		if (vec[i].first == key) {
			if (stats) {
				stats->hit.Add();
				if (vec[i].extra) stats->extra_hit.Add();
			}
			const vk::ImageView view = vec[i].second;
			vec[i] = vec.back();
			vec.pop_back();
			if (vec.empty()) g_recycled_views.erase(it);
			return view;
		}
	}
	if (stats) stats->mismatch.Add();
	return nullptr;
}

bool GraphicContext::ParkRecycledImageView(vk::Image image, const RecycledImageViewKey& key, vk::ImageView view) {
	if (image == nullptr || view == nullptr) return false;
	std::lock_guard lock(g_recycle_mutex);
	const auto vk_img = static_cast<VkImage>(image);
	const auto owner = g_recyclable.find(vk_img);
	if (owner == g_recyclable.end()) return false;
	auto* stats = ViewPool77(owner->second, key);
	auto& vec = g_recycled_views[vk_img];
	const bool extra = vec.size() >= RecycleMaxViewsPerImage;
	if (extra && (stats != &Raw70::view832 || vec.size() >= RecycleMaxViewsPerImage + 8)) {
		if (stats) stats->full.Add();
		return false;
	}
	for (const auto& entry: vec) {
		if (entry.first == key) return false;
	}
	vec.push_back({key, view, extra});
	if (stats) {
		stats->parked.Add();
		if (extra) stats->extra_parked.Add();
	}
	return true;
}

std::vector<GraphicContext::BlockCensus> GraphicContext::CollectBlocks(uint32_t list_pct, bool ranges) const {
	std::vector<BlockCensus> blocks;
	if (allocator == nullptr) return blocks;
	const auto& properties = GetPhysicalDeviceMemoryProperties();
	for (uint32_t type = 0; type < properties.memoryTypeCount; type++) {
		const auto flags = properties.memoryTypes[type].propertyFlags;
		if (!(flags & vk::MemoryPropertyFlagBits::eDeviceLocal) || (flags & vk::MemoryPropertyFlagBits::eHostVisible)) continue;
		VmaBlockVector* vector = allocator->m_pBlockVectors[type];
		if (vector == nullptr) continue;
		// The default pool's block list (VMA has no public API for it; the defragmentation code walks it the same way).
		VmaMutexLockRead lock(vector->GetMutex(), allocator->m_UseMutex);
		for (size_t i = 0; i < vector->GetBlockCount(); i++) {
			const VmaDeviceMemoryBlock* block    = vector->GetBlock(i);
			const VmaBlockMetadata*     metadata = block->m_pMetadata;
			auto&                       entry    = blocks.emplace_back();
			entry.memory                         = block->GetDeviceMemory();
			entry.type                           = type;
			entry.size                           = metadata->GetSize();
			entry.free                           = metadata->GetSumFreeSize();
			entry.count                          = metadata->GetAllocationCount();
			const bool list = entry.free * 100u >= entry.size * list_pct;
			if (!list && !ranges) continue;
			// TLSF walks its allocations from the end of the block to the start; GetNextFreeRegionSize is the free range
			// physically before each one, and what the walk leaves of the free sum is the free tail of the block.
			uint64_t listed_free = 0;
			for (VmaAllocHandle handle = metadata->GetAllocationListBegin(); handle != VK_NULL_HANDLE;
			     handle                = metadata->GetNextAllocation(handle)) {
				if (list) entry.allocations.push_back(static_cast<VmaAllocation>(metadata->GetAllocationUserData(handle)));
				if (!ranges) continue;
				if (const uint64_t gap = metadata->GetNextFreeRegionSize(handle); gap != 0) {
					entry.free_ranges.push_back(gap);
					listed_free += gap;
				}
			}
			if (ranges && entry.free > listed_free) entry.free_ranges.push_back(entry.free - listed_free);
		}
	}
	return blocks;
}

std::vector<VmaAllocation> GraphicContext::RecycledAllocations() const {
	std::vector<VmaAllocation> allocations;
	std::lock_guard            lock(g_recycle_mutex);
	for (const auto& parked: g_recycled) allocations.push_back(parked.allocation);
	return allocations;
}

std::vector<VmaAllocation> GraphicContext::PlugBlocks(uint32_t type, std::span<const VkDeviceMemory> avoid,
                                                      uint64_t start_size, uint64_t min_size) {
	std::vector<VmaAllocation> plugs;
	if (allocator == nullptr || avoid.empty()) return plugs;
	VmaAllocationCreateInfo info {};
	// MIN_TIME walks the blocks emptiest first: the blocks to avoid are tried before the others.
	info.flags          = VMA_ALLOCATION_CREATE_NEVER_ALLOCATE_BIT | VMA_ALLOCATION_CREATE_STRATEGY_MIN_TIME_BIT;
	info.memoryTypeBits = 1u << type;
	constexpr uint64_t Alignment = 4096;
	for (uint64_t size = Common::AlignDown(start_size, Alignment); size >= std::max(min_size, Alignment); size /= 2u) {
		size = Common::AlignDown(size, Alignment);
		for (;;) {
			const VkMemoryRequirements requirements {size, Alignment, 1u << type};
			VmaAllocation              plug = nullptr;
			VmaAllocationInfo          placed {};
			if (vmaAllocateMemory(allocator, &requirements, &info, &plug, &placed) != VK_SUCCESS) break;
			if (std::find(avoid.begin(), avoid.end(), placed.deviceMemory) == avoid.end()) {
				vmaFreeMemory(allocator, plug); // room elsewhere at this size: the destinations may take it
				break;
			}
			plugs.push_back(plug);
		}
	}
	return plugs;
}

void GraphicContext::FreePlugs(std::vector<VmaAllocation>& plugs) {
	if (!plugs.empty()) vmaFreeMemoryPages(allocator, plugs.size(), plugs.data());
	plugs.clear();
}

bool GraphicContext::AllocationPlace(VmaAllocation allocation, VkDeviceMemory& memory, uint32_t& type) const {
	if (allocator == nullptr || allocation == nullptr) return false;
	VmaAllocationInfo info {};
	vmaGetAllocationInfo(allocator, allocation, &info);
	memory = info.deviceMemory;
	type   = info.memoryType;
	return true;
}

void GraphicContext::DeviceMemoryFrees(uint64_t& count, uint64_t& bytes) {
	std::lock_guard lock(g_memory_size_mutex);
	count = g_memory_frees;
	bytes = g_memory_freed_bytes;
}

} // namespace Libs::Graphics
