#ifndef KYTY_GRAPHICS_PERF_COUNTERS_H_
#define KYTY_GRAPHICS_PERF_COUNTERS_H_

#include "common/envRead.h"
#include "common/liveAb.h"
#include "common/onceValue.h"
#include "common/startupTrace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace Libs::Graphics {

// RAW70: local experiments. No change of guest semantics or synchronization.
namespace Raw70 {
inline bool Is(const char* key, const char* expected) {
	const char* value = std::getenv(key);
	return value != nullptr && std::strcmp(value, expected) == 0;
}
inline bool Metrics() { static const bool on = Is("KYTY_RAW_METRICS", "1"); return on; }
inline bool Weave() { return false; }
inline bool Packets() { static const bool on = Is("KYTY_RAW_PACKETS", "1"); return on; }
inline bool PooledDevice() { static const bool on = Is("KYTY_TEXTURE_HOST_MODE", "pd"); return on; }
inline unsigned SrtQuota() { static const unsigned n = Is("KYTY_SPECULATE", "4") ? 4u : 1u; return n; }
inline unsigned Workers(unsigned original) {
	if (!Weave()) return original;
	const char* n = std::getenv("KYTY_WEAVE_WORKERS");
	return n && n[0] >= '1' && n[0] <= '4' && !n[1] ? unsigned(n[0] - '0') : original;
}
inline unsigned NextWorker(unsigned current, unsigned count) {
	return current + 1 == count ? 0u : current + 1u;
}
inline size_t ParkLimit() { return PooledDevice() ? 384u : 256u; }
inline uint64_t DirectLimit() { return PooledDevice() ? 1048576u : 262144u; }
struct alignas(64) Counter {
	std::atomic<uint64_t> value {0};
	void Add(uint64_t n = 1) { if (Metrics()) value.fetch_add(n, std::memory_order_relaxed); }
	unsigned long long Take() { return value.exchange(0, std::memory_order_relaxed); }
};
inline Counter barriers, vma_calls, repeat_shape, single, attempts, reuse, combined, srt_extra, stream_bytes, stage_bytes;
inline Counter b71_draw_timed, b71_prefix, b71_pairs;
inline bool GpuFusion() { return false; } // retired B71 set of experiments
inline bool Vertex72() { static const bool on = Is("KYTY_V72_VERTEX", "1"); return on; }
inline bool Read72() { static const bool on = Is("KYTY_V72_READ", "1"); return on; }
inline bool Pair72() { static const bool on = Is("KYTY_V72_PAIR", "1"); return on; }

struct Work72 {
	uintptr_t buffer = 0;
	uint64_t sequence = 0;
	uint32_t frame = 0, draws = 0, dispatch = 0, indirect = 0, paired = 0, ordered = 0;
	void Mix(uint64_t token) {
		sequence ^= token + 0x9e3779b97f4a7c15ull + (sequence << 6) + (sequence >> 2);
	}
};
inline thread_local Work72 work72;
inline bool Fast73() { static const bool on = Is("KYTY_V73_FAST", "1"); return on; }
inline bool Batch73() { static const bool on = Is("KYTY_V73_BATCH", "1"); return on; }
inline Counter expanded73, extra73, considered73;
using Clock73 = std::chrono::steady_clock;
struct Timing73 {
	uint64_t ns = 0, peak = 0;
	uint32_t calls = 0;
	std::array<uint32_t, 33> bins {};
	void Add(Clock73::time_point start, Clock73::time_point end) {
		const uint64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
		ns += elapsed;
		peak = std::max(peak, elapsed);
		++calls;
		++bins[std::min<int>(32, std::bit_width(elapsed ? elapsed - 1 : 0))];
	}
	void Print(unsigned frame, const char* name) const {
		if (!calls) return;
		char buf[512] {};
		size_t pos = 0;
		for (unsigned i = 0; i < bins.size(); ++i) {
			if (bins[i]) pos += std::snprintf(buf + pos, sizeof(buf) - pos, "%u:%u,", i, bins[i]);
		}
		std::fprintf(stderr, "V73 time frame=%u op=%s n=%u ns=%llu peak=%llu bins=%s\n", frame, name,
		             calls, static_cast<unsigned long long>(ns), static_cast<unsigned long long>(peak), buf);
	}
};
struct Frame73 {
	Timing73 detect, reserve, partial, full;
	// Bit 2 header, bit 1 push constants, bit 0 descriptors. Cold packets are separate.
	std::array<uint32_t, 8> changes {}, pending {};
	uint32_t cold = 0, cold_pending = 0, push_only = 0, desc_only = 0;
	void Report(unsigned f) const {
		detect.Print(f, "detect");
		reserve.Print(f, "reserve");
		partial.Print(f, "partial");
		full.Print(f, "full");
		std::fprintf(stderr, "V73 gfx frame=%u cold=%u cold_pending=%u push_only=%u desc_only=%u "
		             "mask=%u,%u,%u,%u,%u,%u,%u,%u pending=%u,%u,%u,%u,%u,%u,%u,%u\n",
		             f, cold, cold_pending, push_only, desc_only, changes[0], changes[1], changes[2],
		             changes[3], changes[4], changes[5], changes[6], changes[7], pending[0], pending[1],
		             pending[2], pending[3], pending[4], pending[5], pending[6], pending[7]);
	}
};
inline thread_local Frame73 frame73;

inline bool View77() {
	static const bool on = [] {
		const bool active = Is("KYTY_V77_VIEW", "1");
		if (active) std::fprintf(stderr, "V77 config wait=0 view=1\n");
		return active;
	}();
	return on;
}
inline thread_local bool unpooled77 = false;
struct ViewStats77 {
	Counter created, creation_ns, parked, extra_parked, hit, extra_hit, full, no_pool, empty, mismatch;
	void Report(uint32_t frame, unsigned width) {
		const auto n = created.Take(), ns = creation_ns.Take(), p = parked.Take(), e = extra_parked.Take();
		const auto h = hit.Take(), x = extra_hit.Take(), f = full.Take(), u = no_pool.Take();
		const auto a = empty.Take(), b = mismatch.Take();
		if (n || ns || p || h || f || u || a || b || e || x)
			std::fprintf(stderr, "V77 view frame=%u width=%u created=%llu ns=%llu parked=%llu extra_parked=%llu "
			                     "hit=%llu extra_hit=%llu full=%llu no_pool=%llu empty=%llu mismatch=%llu\n",
			             frame, width, n, ns, p, e, h, x, f, u, a, b);
	}
};
inline ViewStats77 view832, view256, view2048;
inline ViewStats77* ViewTarget77(uint32_t w, uint32_t h, uint32_t depth, uint32_t fmt, uint32_t view, uint32_t usage) {
	if (!View77() || depth != 1) return nullptr;
	if (w == 832 && h == 468 && fmt == 100 && view == 100 && usage == 0x17) return &view832;
	if (w == 256 && h == 256 && fmt == 109 && view == 109 && usage == 0x17) return &view256;
	if (w == 2048 && h == 2048 && fmt == 133 && view == 134 && usage == 0x7) return &view2048;
	return nullptr;
}

struct Frame72 {
	uint32_t frame = 0, requests = 0, same = 0, exact = 0, emitted = 0, slots = 0, sent = 0;
	uint32_t cached = 0, reused = 0, partial = 0, prev_range = 0, prev_handle = 0, prev_count = 0;
	uint32_t follows_graphics = 0, follows_draw = 0, follows_state = 0, follows_boundary = 0;
	uint32_t dispatch = 0, draws = 0;
	void Touch(uint32_t n) {
		if (frame == n) return;
		if (frame) {
			frame73.Report(frame);
			if (View77()) {
				view832.Report(frame, 832);
				view256.Report(frame, 256);
				view2048.Report(frame, 2048);
			}
			frame73 = {};
			std::fprintf(stderr, "V72 vb frame=%u requests=%u same=%u exact=%u emitted=%u slots=%u sent=%u "
			             "cached=%u reused=%u partial=%u ranges=%u handles=%u lengths=%u "
			             "next_graphics=%u next_draw=%u next_state=%u next_boundary=%u dispatch=%u draws=%u\n",
			             frame, requests, same, exact, emitted, slots, sent, cached, reused, partial,
			             prev_range, prev_handle, prev_count, follows_graphics, follows_draw, follows_state,
			             follows_boundary, dispatch, draws);
		}
		*this = {};
		frame = n;
	}
};
inline thread_local Frame72 frame72;
inline Counter clean_fault72, clean_write72, narrow_fault72, narrow_write72;
inline Counter fault_bytes72, write_bytes72, fault_copies72, write_copies72;
inline Counter b71_srt_passes, b71_srt_found, b71_srt_clean_all, b71_srt_visited;
inline Counter b71_srt_no_srt, b71_srt_expired, b71_srt_hits, b71_srt_age;
inline Counter b71_srt_clean, b71_srt_pending, b71_srt_bar, b71_srt_writer;
inline Counter b71_srt_owner, b71_srt_span, b71_srt_ready, b71_srt_no_copy;
inline Counter b71_srt_issued, b71_srt_quota, b71_srt_queue, b71_srt_fallback_issued;
inline Counter b71_srt_shadow_checked, b71_srt_shadow_ok;
inline Counter b71_sets_cold, b71_sets_tick, b71_sets_cmd, b71_sets_context;
inline Counter b71_sets_generation, b71_sets_layout, b71_sets_bind_point, b71_sets_update_template;
inline Counter b71_sets_size, b71_sets_payload, b71_sets_same, b71_sets_ineligible;
inline Counter b71_batch_drain, b71_batch_objects, b71_batch_boundary, b71_batch_state;
inline Counter b71_batch_bindings, b71_batch_index, b71_batch_vertex, b71_batch_pending;
inline Counter b71_batch_change, b71_batch_limit, b71_batch_multi, b71_batch_mapfail;
inline Counter b71_batch_barrier, b71_batch_timer;
inline Counter b71_gpu_merged, b71_gpu_gpu_args, b71_gpu_cpu_args;
inline Counter b71_shadow_no_srt, b71_shadow_expired, b71_shadow_hits, b71_shadow_age;
inline Counter b71_shadow_clean, b71_shadow_pending, b71_shadow_bar, b71_shadow_writer;
inline Counter b71_shadow_owner, b71_shadow_span, b71_shadow_ready;
inline void Report() {
	if (!Metrics()) return;
	std::fprintf(stderr, "V73 ranges considered=%llu expanded=%llu extra_bytes=%llu\n",
	             considered73.Take(), expanded73.Take(), extra73.Take());
	std::fprintf(stderr, "V72 copies clean_fault=%llu clean_write=%llu narrow_fault=%llu narrow_write=%llu "
	             "fault_bytes=%llu write_bytes=%llu fault_copies=%llu write_copies=%llu\n",
	             clean_fault72.Take(), clean_write72.Take(), narrow_fault72.Take(), narrow_write72.Take(),
	             fault_bytes72.Take(), write_bytes72.Take(), fault_copies72.Take(), write_copies72.Take());
	std::fprintf(stderr, "B71 srt passes=%llu found=%llu clean_all=%llu visited=%llu no_srt=%llu"
	             " expired=%llu hits=%llu age=%llu clean=%llu pending=%llu"
	             " bar=%llu writer=%llu owner=%llu span=%llu ready=%llu"
	             " no_copy=%llu issued=%llu quota=%llu queue=%llu fallback_issued=%llu"
	             " shadow_checked=%llu shadow_ok=%llu\n",
	             b71_srt_passes.Take(), b71_srt_found.Take(), b71_srt_clean_all.Take(),
	             b71_srt_visited.Take(), b71_srt_no_srt.Take(), b71_srt_expired.Take(),
	             b71_srt_hits.Take(), b71_srt_age.Take(), b71_srt_clean.Take(),
	             b71_srt_pending.Take(), b71_srt_bar.Take(), b71_srt_writer.Take(),
	             b71_srt_owner.Take(), b71_srt_span.Take(), b71_srt_ready.Take(),
	             b71_srt_no_copy.Take(), b71_srt_issued.Take(), b71_srt_quota.Take(),
	             b71_srt_queue.Take(), b71_srt_fallback_issued.Take(), b71_srt_shadow_checked.Take(),
	             b71_srt_shadow_ok.Take());
	std::fprintf(stderr, "B71 shadow"
	             " skip_no_srt=%llu skip_expired=%llu skip_hits=%llu skip_age=%llu"
	             " skip_clean=%llu skip_pending=%llu skip_bar=%llu skip_writer=%llu"
	             " skip_owner=%llu skip_span=%llu skip_ready=%llu\n",
	             b71_shadow_no_srt.Take(), b71_shadow_expired.Take(), b71_shadow_hits.Take(),
	             b71_shadow_age.Take(), b71_shadow_clean.Take(), b71_shadow_pending.Take(),
	             b71_shadow_bar.Take(), b71_shadow_writer.Take(), b71_shadow_owner.Take(),
	             b71_shadow_span.Take(), b71_shadow_ready.Take());
	std::fprintf(stderr, "B71 sets cold=%llu tick=%llu cmd=%llu context=%llu generation=%llu"
	             " layout=%llu bind_point=%llu update_template=%llu size=%llu payload=%llu"
	             " same=%llu ineligible=%llu\n",
	             b71_sets_cold.Take(), b71_sets_tick.Take(), b71_sets_cmd.Take(),
	             b71_sets_context.Take(), b71_sets_generation.Take(), b71_sets_layout.Take(),
	             b71_sets_bind_point.Take(), b71_sets_update_template.Take(), b71_sets_size.Take(),
	             b71_sets_payload.Take(), b71_sets_same.Take(), b71_sets_ineligible.Take());
	std::fprintf(stderr, "B71 batch drain=%llu objects=%llu boundary=%llu state=%llu bindings=%llu"
	             " index=%llu vertex=%llu pending=%llu change=%llu limit=%llu"
	             " multi=%llu mapfail=%llu barrier=%llu timer=%llu\n",
	             b71_batch_drain.Take(), b71_batch_objects.Take(), b71_batch_boundary.Take(),
	             b71_batch_state.Take(), b71_batch_bindings.Take(), b71_batch_index.Take(),
	             b71_batch_vertex.Take(), b71_batch_pending.Take(), b71_batch_change.Take(),
	             b71_batch_limit.Take(), b71_batch_multi.Take(), b71_batch_mapfail.Take(),
	             b71_batch_barrier.Take(), b71_batch_timer.Take());
	std::fprintf(stderr, "B71 gpu pairs=%llu timed_draws=%llu prefix=%llu merged=%llu gpu_args=%llu cpu_args=%llu\n",
	             b71_pairs.Take(), b71_draw_timed.Take(), b71_prefix.Take(),
	             b71_gpu_merged.Take(), b71_gpu_gpu_args.Take(), b71_gpu_cpu_args.Take());
	std::fprintf(stderr, "RAW70 counts barriers=%llu vma_calls=%llu repeat_shape=%llu single=%llu "
	             "set_candidates=%llu set_hits=%llu combined=%llu srt_extra=%llu stream_bytes=%llu stage_bytes=%llu\n",
	             barriers.Take(), vma_calls.Take(), repeat_shape.Take(), single.Take(), attempts.Take(), reuse.Take(),
	             combined.Take(), srt_extra.Take(), stream_bytes.Take(), stage_bytes.Take());
}
} // namespace Raw70

// KYTY_TRACE_LONG_PREP (diagnostic): the preparing thread's ns per part of the draw being prepared (reset per draw).
// 1-7 PrepareBindings' parts (head, set, images, samplers, store, bindless, data; all stages summed),
// 8 FindBuffers, 9 PrepareBda, 10 RebindImages, 11 render targets, 12 RebindBuffers,
// 13-20 PrepareBindlessHeaps' parts (head, requests, tables frame, table uses, heap, refresh, collect, tail),
// 21, 24-25 PrepareBda's (fallback maps, region pass, epoch report),
// 26-29 counts: tracker regions taken, buffers visited, uploads, bytes uploaded,
// 30-32 PrepareBindlessTable's (read and hash, translate, refresh), 33-35 counts: tables read, translated, slots refreshed.
inline thread_local std::array<uint64_t, 43> t_long_prep_parts {};
// The calling thread holds the texture cache's lock (TrackingSpinLock of PerfLockSiteTextureCache): a preparation job must
// not wait for the previous draw's commit then (the commit takes that lock). PREP_WORKER_COMMIT_WAIT_UNDER_TC_LOCK.
inline thread_local uint32_t t_tc_lock_held = 0;
bool LongPrepPartsOn();
// The texture cache's write sequence (project A, A1). Odd while a holder of its lock is inside a
// section that may write image state (every section but the read-only ones, TrackingSpinLock::lock(false)); a reader
// that sees the same even value before and after its reads saw no such section in between (a seqlock; only the lock's
// holder writes it).
inline std::atomic<uint64_t> g_tc_write_seq {0};

// KYTY_TRACE_PERF=1: coarse time accounting (nanoseconds) reported by the GPU thread every ~5 s.
enum class PerfKind : uint32_t { Process, FenceWait, ReadMemory, EagerHit, EagerWait, SyncRead, Count };

inline bool PerfEnabled() {
	static constinit Common::OnceValue<bool> enabled_once;
	const bool enabled = enabled_once.Get([] { return Common::EnvRead::Perf(); });
	return enabled;
}

inline std::atomic<uint64_t>* PerfNanos() {
	static std::atomic<uint64_t> values[static_cast<uint32_t>(PerfKind::Count)] {};
	return values;
}

inline std::atomic<uint64_t>* PerfCalls() {
	static std::atomic<uint64_t> values[static_cast<uint32_t>(PerfKind::Count)] {};
	return values;
}

// Per-64KiB-page counts of BufferCache::ReadMemory calls (KYTY_TRACE_PERF).
inline std::mutex& PerfPageMutex() {
	static std::mutex mutex;
	return mutex;
}
inline std::unordered_map<uint64_t, uint32_t>& PerfReadPages() {
	static std::unordered_map<uint64_t, uint32_t> pages;
	return pages;
}
inline void PerfRecordRead(uint64_t vaddr, uint64_t size) {
	if (!PerfEnabled()) return;
	std::scoped_lock lock(PerfPageMutex());
	PerfReadPages()[(vaddr >> 16u) | (std::min<uint64_t>(size, 0xffffu) << 48u)]++;
}

// KYTY_TRACE_PERF_SAMPLE=1: starts a sampling profiler for the calling thread (perfSampler.cpp).
void PerfSamplerStartForCurrentThread();
// KYTY_TRACE_PERF_SAMPLE=resolve (project 15 N2.0b): the resolve thread's sampler (PERF_SAMPLE_RESOLVE lines).
void PerfSamplerStartForResolveThread();
// Diagnostics (a stuck wait, perfSampler.cpp): STACK_DUMP lines of another thread (a HANDLE) and of the calling thread.
void PerfDumpThreadStack(void* thread_handle, const char* label);
void PerfDumpCurrentStack(const char* label);
// KYTY_TRACE_PERF: a fixed CPU loop's time, the CPU and page faults (perfSampler.cpp; GPU thread, per report).
void CpuProbeReport();

// KYTY_TRACE_PERF: who asked for each synchronous readback (BufferCache::ReadMemory), with the time
// spent in the readbacks that really copied GPU-written bytes and waited for the GPU ("drains").
enum class PerfReason : uint32_t { Other, FaultGame, FaultGpu, SrtWalker, DccMeta, IndirectArgs, Invalidate, Count };

inline PerfReason& PerfCurrentReason() {
	static thread_local PerfReason reason = PerfReason::Other;
	return reason;
}

class PerfReasonScope {
public:
	explicit PerfReasonScope(PerfReason reason): m_previous(PerfCurrentReason()) { PerfCurrentReason() = reason; }
	~PerfReasonScope() { PerfCurrentReason() = m_previous; }
	PerfReasonScope(const PerfReasonScope&)            = delete;
	PerfReasonScope& operator=(const PerfReasonScope&) = delete;

private:
	PerfReason m_previous;
};

struct PerfReasonStats {
	std::atomic<uint64_t> calls {0};
	std::atomic<uint64_t> drains {0};
	std::atomic<uint64_t> drain_nanos {0};
	// PERF sync_time: calls made on the GPU thread itself (run inline), time the caller waited for
	// the GPU thread to pick the command up (queue) and time the GPU thread spent running it (exec).
	std::atomic<uint64_t> gpu_thread_calls {0};
	std::atomic<uint64_t> queue_nanos {0};
	std::atomic<uint64_t> exec_nanos {0};
};

// True on the guest GPU thread (set by GuestGpu::ThreadRun; headers below cannot include graphicsRun.h).
inline bool& PerfIsGpuThread() {
	static thread_local bool flag = false;
	return flag;
}

// PERF locks (KYTY_TRACE_PERF): contended tracker region locks (RegionLock::Wait) and tracker page
// protections (PageManager -> VirtualProtect/mprotect), split by GPU thread [0] and other threads [1].
// The TrackingSpinLock a contended wait was for.
enum PerfLockSite : uint8_t {
	PerfLockSiteRegion = 0,     // a tracker region
	PerfLockSiteBufferLookup,   // BufferCache::m_lookup_lock
	PerfLockSiteTextureCache,   // TextureCache::m_lock
	PerfLockSiteCount
};
struct PerfLockStats {
	std::atomic<uint64_t> region_waits[2] {};
	std::atomic<uint64_t> region_wait_nanos[2] {};
	std::atomic<uint64_t> site_waits[PerfLockSiteCount][2] {};      // every TrackingSpinLock, by PerfLockSite
	std::atomic<uint64_t> site_wait_nanos[PerfLockSiteCount][2] {};
	std::atomic<uint64_t> protects[2] {};
	std::atomic<uint64_t> protect_nanos[2] {};
};

inline PerfLockStats& PerfLocks() {
	static PerfLockStats stats;
	return stats;
}

// KYTY_TRACE_PERF: contended waits for the texture cache's lock by code address (the caller of TrackingSpinLock::lock),
// of the holder (stored at every acquisition) and of the waiter, by the waiter's kind: 0 the GPU thread, 1 the prep
// worker, 2 other threads (PERF tc_lock_holders / tc_lock_waiters, perfSampler.cpp).
inline std::atomic<uintptr_t>& PerfTcOwnerPc() {
	static std::atomic<uintptr_t> pc {0};
	return pc;
}
struct PerfPcSlot {
	std::atomic<uintptr_t> pc {0};
	std::atomic<uint64_t>  waits[3] {};
	std::atomic<uint64_t>  nanos[3] {};
};
constexpr uint32_t PerfPcSlotCount = 512;
inline PerfPcSlot* PerfTcHolders() {
	static PerfPcSlot slots[PerfPcSlotCount];
	return slots;
}
inline PerfPcSlot* PerfTcWaiters() {
	static PerfPcSlot slots[PerfPcSlotCount];
	return slots;
}
inline void PerfNotePcWait(PerfPcSlot* slots, uintptr_t pc, uint32_t kind, uint64_t nanos) {
	for (uint32_t i = 0, h = static_cast<uint32_t>((pc * 0x9E3779B97F4A7C15ull) >> 55u); i < PerfPcSlotCount; i++) {
		auto&     slot  = slots[(h + i) & (PerfPcSlotCount - 1u)];
		uintptr_t found = slot.pc.load(std::memory_order_relaxed);
		if (found == 0 && slot.pc.compare_exchange_strong(found, pc, std::memory_order_relaxed)) found = pc;
		if (found != pc) continue;
		slot.waits[kind].fetch_add(1, std::memory_order_relaxed);
		slot.nanos[kind].fetch_add(nanos, std::memory_order_relaxed);
		return;
	}
}
// Prints and resets the two tables (graphicsRun.cpp's PERF report).
void PerfReportTcLockPcs();

inline PerfReasonStats* PerfReasons() {
	static PerfReasonStats values[static_cast<uint32_t>(PerfReason::Count)];
	return values;
}

// The shader whose resources are being materialized on this thread (KYTY_TRACE_SRT_CLASSES).
inline uint64_t& PerfMaterializeHash() {
	static thread_local uint64_t hash = 0;
	return hash;
}

inline void PerfCount(PerfKind kind) {
	if (PerfEnabled()) PerfCalls()[static_cast<uint32_t>(kind)].fetch_add(1, std::memory_order_relaxed);
}

// KYTY_TRACE_STARTUP: the PerfKind kinds its per-second lines show (busy, fence, rb).
inline Common::StartupTrace::Counter PerfStartupCounter(PerfKind kind) {
	switch (kind) {
		case PerfKind::Process: return Common::StartupTrace::Counter::GpuBusy;
		case PerfKind::FenceWait: return Common::StartupTrace::Counter::GpuFence;
		case PerfKind::ReadMemory: return Common::StartupTrace::Counter::GpuReadback;
		default: return Common::StartupTrace::Counter::Count;
	}
}

class PerfScope {
public:
	// KYTY_LIVE_AB: the GPU thread's fence waits also count for the running live A/B phase (fence_wait_ms).
	// KYTY_TRACE_STARTUP: fence waits count only on the GPU thread (the priority-operation thread waits
	// for the host GPU all the time; its wait is nobody's stall).
	explicit PerfScope(PerfKind kind)
	    : m_kind(kind), m_on(PerfEnabled()),
	      m_live(kind == PerfKind::FenceWait && PerfIsGpuThread() && Common::LiveAb::Enabled()),
	      m_startup(Common::StartupTrace::Enabled() && PerfStartupCounter(kind) != Common::StartupTrace::Counter::Count &&
	                (kind != PerfKind::FenceWait || PerfIsGpuThread())) {
		if (m_on || m_live || m_startup) m_start = std::chrono::steady_clock::now();
	}
	~PerfScope() {
		if (!m_on && !m_live && !m_startup) return;
		const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - m_start)
		                    .count();
		if (m_live) Common::LiveAb::AddFenceWait(static_cast<uint64_t>(ns));
		if (m_startup) Common::StartupTrace::Add(PerfStartupCounter(m_kind), static_cast<uint64_t>(ns));
		if (!m_on) return;
		PerfNanos()[static_cast<uint32_t>(m_kind)].fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
		PerfCalls()[static_cast<uint32_t>(m_kind)].fetch_add(1, std::memory_order_relaxed);
	}
	PerfScope(const PerfScope&)            = delete;
	PerfScope& operator=(const PerfScope&) = delete;

private:
	PerfKind                              m_kind;
	bool                                  m_on;
	bool                                  m_live;
	bool                                  m_startup; // KYTY_TRACE_STARTUP
	std::chrono::steady_clock::time_point m_start {};
};

} // namespace Libs::Graphics

#endif
