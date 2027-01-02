// crumbs.h — last-activity breadcrumbs (server.breadcrumbs, default on; log-only, no output change). Two fixed rings of
// the last kN events of this process — kEng: steps, graph captures / let-gos, checkpoint saves / restores, [prefix] disk
// jobs, draft calls; kWire: the RDMA transport's calls as its proxy posts them and its completions — each event a
// wall-clock stamp and three ints. Nothing is allocated after start (static arrays); an event is a relaxed fetch_add, a
// clock read and four stores (≈ 30 ns). Read by the server once a second (core/crumbs.cc's C exports, server/crumbs.py:
// sent to the peer ranks) and printed when a peer is gone or this process fails (qlog::fail's hook): what each rank was
// doing last. A slot being written while it is read shows its previous event or is skipped (a per-slot sequence).
#pragma once
#include <time.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#if defined(PLUS_ENVP)  // (an engine build: XX_CRUMBS; a host test without the names: PLUS_CRUMBS)
#include "core/names.h"
#define PLUS_CRUMBS_ENV PLUS_ENV("CRUMBS")
#else
#define PLUS_CRUMBS_ENV "PLUS_CRUMBS"
#endif

namespace plus_crumbs {  // (one set a process: the engine module; not the model's namespace)

enum Ring : int { kEng = 0, kWire = 1 };
enum Kind : int32_t {
  kStep = 1,       // a step's plan launched: a = rows, b = 0 eager · 1 graph · 2 lanes, c = parts
  kStepDone,       // … queued (the host is back; the GPU may still run it)
  kCapture,        // a graph captured: a, b, c = the key's first three values
  kCaptured,       // … instantiated: a = nodes, b = graphs held
  kLetGo,          // graphs destroyed: a = how many, b = 0 LRU · 1 reclaim / clear
  kCkptSave,       // a = slot, b = buffer, c = positions
  kCkptRestore,    // a = slot, b = buffer, c = positions kept before
  kCkptShare,      // a = slot, b = buffer
  kDiskSave,       // a [prefix] job started: a = files, b = pieces
  kDiskLoad,       // a = pieces
  kDiskEnd,        // a = 2 done · 3 failed
  kDraft,          // a round's draft call (core/spec: any engine's drafter): a = sequences
  kDraftDone,
  kRdmaCall,       // the proxy saw call a's doorbell (b = chunk count so far 0: the first), c = bytes of the chunk (KiB)
  kRdmaPosted,     // call a's last chunk posted (b = chunks)
  kRdmaReaped,     // completions taken: a = rail, b = WQEs, c = still outstanding
  kFatal,          // qlog::fail: this process stops
  kKinds
};
struct Ev {
  int64_t ns;  // CLOCK_REALTIME
  int32_t kind, a, b, c;
};
constexpr int kN = 64;  // events kept a ring (a power of two)

struct Rings {
  std::atomic<uint64_t> head[2];
  std::atomic<uint64_t> seq[2][kN];  // slot's event number + 1 (0: being written)
  Ev ev[2][kN];
};
inline Rings& rings() {
  static Rings r{};
  return r;
}
inline std::atomic<bool>& enabled() {  // (XX_CRUMBS=0: off from the start — a measurement's off arm; the server sets it)
  static std::atomic<bool> on{[] {
    const char* e = std::getenv(PLUS_CRUMBS_ENV);
    return !(e && e[0] == '0');
  }()};
  return on;
}
inline int64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
inline void add(int ring, int32_t kind, int32_t a = 0, int32_t b = 0, int32_t c = 0) {
  if (!enabled().load(std::memory_order_relaxed)) return;
  Rings& R = rings();
  const uint64_t i = R.head[ring].fetch_add(1, std::memory_order_relaxed);
  const int s = int(i & (kN - 1));
  R.seq[ring][s].store(0, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  R.ev[ring][s] = Ev{now_ns(), kind, a, b, c};
  R.seq[ring][s].store(i + 1, std::memory_order_release);
}
inline void eng(int32_t kind, int32_t a = 0, int32_t b = 0, int32_t c = 0) { add(kEng, kind, a, b, c); }
inline void wire(int32_t kind, int32_t a = 0, int32_t b = 0, int32_t c = 0) { add(kWire, kind, a, b, c); }

}  // namespace plus_crumbs
