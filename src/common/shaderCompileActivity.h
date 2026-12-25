#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace Common::ShaderCompileActivity {

using Clock = std::chrono::steady_clock;

namespace Detail {
inline std::atomic<unsigned> g_active {0};
inline std::atomic<Clock::duration::rep> g_visible_until {0};
inline std::atomic<bool> g_tracing {false};
inline long long Ns(Clock::time_point t) noexcept {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
} // namespace Detail

// Use the same steady clock as SLOW_GPU_FENCE. Frame preparation and overlay
// submission are asynchronous, so correlate by time, not the order of log lines.
inline void TraceFrame(unsigned frame, Clock::time_point now) noexcept {
	static const bool enabled = [] {
		const char* v = std::getenv("KYTY_TRACE_SHADER_BADGE");
		return v == nullptr || (v[0] == '1' && v[1] == 0);
	}();
	if (!enabled) return;
	Detail::g_tracing.store(true, std::memory_order_relaxed);
	std::fprintf(stderr, "BADGE_FRAME frame=%u ns=%lld\n", frame, Detail::Ns(now));
}

inline bool ShowLabel(Clock::time_point now, bool loading, bool precompile) noexcept {
	if (loading) return false;
	const unsigned active = Detail::g_active.load(std::memory_order_acquire);
	const bool held = Detail::g_visible_until.load(std::memory_order_relaxed) > now.time_since_epoch().count();
	if (!precompile && active == 0 && !held) return false;
	if (Detail::g_tracing.load(std::memory_order_relaxed)) {
		std::fprintf(stderr, "BADGE_LABEL ns=%lld active=%u held=%d precompile=%d\n",
		             Detail::Ns(Clock::now()), active, int(held), int(precompile));
	}
	return true;
}

class Scope final {
public:
	explicit Scope(const char* kind = "other") noexcept : m_start(Clock::now()), m_kind(kind) {
		Detail::g_active.fetch_add(1, std::memory_order_relaxed);
	}
	~Scope() {
		using namespace std::chrono_literals;
		const auto now = Clock::now();
		// Keep a noticeable compile visible even if it blocked presentation until completion.
		if (now - m_start >= 75ms) {
			const auto until = (now + 750ms).time_since_epoch().count();
			auto previous = Detail::g_visible_until.load(std::memory_order_relaxed);
			while (previous < until &&
			       !Detail::g_visible_until.compare_exchange_weak(previous, until, std::memory_order_relaxed)) {}
		}
		Detail::g_active.fetch_sub(1, std::memory_order_release);
		if (now - m_start >= 1ms && Detail::g_tracing.load(std::memory_order_relaxed)) {
			std::fprintf(stderr, "BADGE_WORK kind=%s start_ns=%lld end_ns=%lld\n",
			             m_kind, Detail::Ns(m_start), Detail::Ns(now));
		}
	}
	Scope(const Scope&) = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Clock::time_point m_start;
	const char* m_kind;
};

[[nodiscard]] inline bool Visible(Clock::time_point now) noexcept {
	return Detail::g_active.load(std::memory_order_acquire) != 0 ||
	       Detail::g_visible_until.load(std::memory_order_relaxed) > now.time_since_epoch().count();
}

} // namespace Common::ShaderCompileActivity
