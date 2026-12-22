#pragma once

#include <cstddef>
#include <functional>

namespace sx {

// Number of threads parallel_for may use, the calling thread included. Defaults to the hardware
// concurrency; the SEEDXEL_THREADS environment variable overrides it (1 = everything runs serially).
std::size_t parallel_thread_count();

// Splits [begin, end) into chunks of at most `grain` items and runs fn(chunk_begin, chunk_end) on a shared
// pool. Chunk boundaries depend only on begin, end and grain, never on the thread count, so a loop whose
// chunks write disjoint outputs gives the same result on every machine. Reductions must be combined in
// chunk order by the caller. A nested call runs serially on the calling thread. The first exception thrown
// by a chunk is rethrown here once every running chunk has finished.
void parallel_for(std::size_t begin,
                  std::size_t end,
                  std::size_t grain,
                  const std::function<void(std::size_t, std::size_t)>& fn);

} // namespace sx
