#pragma once

#include <atomic>
#include <chrono>

namespace Common::ShaderCompileActivity {

using Clock = std::chrono::steady_clock;

namespace Detail {
inline std::atomic<unsigned> g_active {0};
inline std::atomic<Clock::duration::rep> g_visible_until {0};
} // namespace Detail

class Scope final {
public:
	Scope() noexcept : m_start(Clock::now()) {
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
	}
	Scope(const Scope&) = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Clock::time_point m_start;
};

[[nodiscard]] inline bool Visible(Clock::time_point now) noexcept {
	return Detail::g_active.load(std::memory_order_acquire) != 0 ||
	       Detail::g_visible_until.load(std::memory_order_relaxed) > now.time_since_epoch().count();
}

} // namespace Common::ShaderCompileActivity
