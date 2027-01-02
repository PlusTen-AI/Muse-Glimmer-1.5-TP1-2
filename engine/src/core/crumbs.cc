// crumbs.cc — core/crumbs.h's C exports for the server (server/crumbs.py, ctypes on the engine module itself: no
// binding of the model's) and the dump: this rank's rings and the last activity the server filed here (its own calls,
// each peer's), printed to the log and appended to the breadcrumb file (fsync'd), when a peer is gone (the server asks)
// or this process fails (qlog::fail's hook: a failure inside the engine — e.g. an RDMA completion error — stops the
// process before the server could say anything).
#include "core/crumbs.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "core/log.h"

namespace plus_crumbs {
namespace {
constexpr int kText = 16384;  // a filed text's bytes at most (lines "<ns> <what>")
constexpr int kSlots = 9;      // [0] this rank's server calls, [1 + r] rank r's last activity (world ≤ 8)
struct Filed {
  char text[kText];
  int64_t at = 0;  // when it was filed (CLOCK_REALTIME ns)
};
Filed g_filed[kSlots];
std::mutex g_mu;
int g_rank = -1;
char g_path[512] = "";
std::atomic<bool> g_dumping{false};

const char* kind_name(int k) {
  static const char* n[kKinds] = {"?", "step", "step queued", "graph capture", "graph made", "graphs let go",
                                  "checkpoint save", "checkpoint restore", "checkpoint share", "prefix save",
                                  "prefix load", "prefix job end", "draft", "draft done", "rdma call", "rdma posted",
                                  "rdma completions", "fatal"};
  return k > 0 && k < kKinds ? n[k] : "?";
}
std::string words(const Ev& e) {
  char b[160];
  switch (e.kind) {
    case kStep: std::snprintf(b, sizeof b, "step %d rows · %s · %d part(s)", e.a, e.b == 1 ? "graph" : e.b == 2 ? "lanes" : "eager", e.c); break;
    case kStepDone: std::snprintf(b, sizeof b, "step %d rows queued", e.a); break;
    case kCapture: std::snprintf(b, sizeof b, "graph capture · key %d,%d,%d…", e.a, e.b, e.c); break;
    case kCaptured: std::snprintf(b, sizeof b, "graph made · %d nodes · %d held", e.a, e.b); break;
    case kLetGo: std::snprintf(b, sizeof b, "%d graph(s) let go (%s)", e.a, e.b ? "reclaim / clear" : "LRU"); break;
    case kCkptSave: std::snprintf(b, sizeof b, "checkpoint save · slot %d buffer %d at %d", e.a, e.b, e.c); break;
    case kCkptRestore: std::snprintf(b, sizeof b, "checkpoint restore · slot %d buffer %d (held %d)", e.a, e.b, e.c); break;
    case kCkptShare: std::snprintf(b, sizeof b, "checkpoint share · slot %d ← buffer %d", e.a, e.b); break;
    case kDiskSave: std::snprintf(b, sizeof b, "prefix save · %d file(s), %d piece(s)", e.a, e.b); break;
    case kDiskLoad: std::snprintf(b, sizeof b, "prefix load · %d piece(s)", e.a); break;
    case kDiskEnd: std::snprintf(b, sizeof b, "prefix job %s", e.a == 2 ? "done" : "failed"); break;
    case kDraft: std::snprintf(b, sizeof b, "draft · %d seq(s)", e.a); break;
    case kDraftDone: std::snprintf(b, sizeof b, "draft done"); break;
    case kRdmaCall: std::snprintf(b, sizeof b, "rdma call %d · first chunk %d KiB", e.a, e.c); break;
    case kRdmaPosted: std::snprintf(b, sizeof b, "rdma call %d posted · %d chunk(s)", e.a, e.b); break;
    case kRdmaReaped: std::snprintf(b, sizeof b, "rdma completions · rail %d · %d WQE(s) · %d outstanding", e.a, e.b, e.c); break;
    case kFatal: std::snprintf(b, sizeof b, "fatal"); break;
    default: std::snprintf(b, sizeof b, "%s %d %d %d", kind_name(e.kind), e.a, e.b, e.c);
  }
  return b;
}
// the last n events of a ring, oldest first (a slot mid-write skipped)
int ring_read(int ring, Ev* out, int n) {
  Rings& R = rings();
  const uint64_t h = R.head[ring].load(std::memory_order_acquire);
  const uint64_t lo = h > uint64_t(n) ? h - n : 0;
  int k = 0;
  for (uint64_t i = lo; i < h; i++) {
    const int s = int(i & (kN - 1));
    if (R.seq[ring][s].load(std::memory_order_acquire) != i + 1) continue;
    Ev e = R.ev[ring][s];
    std::atomic_thread_fence(std::memory_order_acquire);
    if (R.seq[ring][s].load(std::memory_order_relaxed) != i + 1) continue;
    out[k++] = e;
  }
  return k;
}
std::string age(int64_t now, int64_t ns) {
  char b[32];
  std::snprintf(b, sizeof b, "%8.2f s ago", double(now - ns) / 1e9);
  return b;
}
// a filed text's lines "<ns> <what>" → "  <age>  <what>" lines
std::string filed_lines(const Filed& f, int64_t now) {
  std::string o;
  const char* p = f.text;
  while (*p) {
    const char* e = std::strchr(p, '\n');
    const size_t n = e ? size_t(e - p) : std::strlen(p);
    std::string l(p, n);
    const size_t sp = l.find(' ');
    if (sp != std::string::npos) o += "  " + age(now, std::atoll(l.c_str())) + "  " + l.substr(sp + 1) + "\n";
    p += n + (e ? 1 : 0);
  }
  return o;
}
void emit(const std::string& s) {
  // the log (stdout, the serve log) and the breadcrumb file, synced: a line a peer's death leaves must reach the disk
  std::fputs(s.c_str(), stdout);
  std::fflush(stdout);
  if (*g_path) {
    const int fd = ::open(g_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
      (void)!::write(fd, s.data(), s.size());
      ::fsync(fd);
      ::close(fd);
    }
  }
}
constexpr int kDumpEng = 6, kDumpWire = 4;  // this rank's engine / transport events a dump shows (bounded: ≤ ~40 lines)
void dump(const char* why, int peer) {
  if (g_dumping.exchange(true)) return;  // (once: a failure while dumping, or the two paths at once)
  const int64_t now = now_ns();
  std::string o = std::string(qlog::color() ? "\033[36m[peer]\033[0m " : "[peer] ") + why + "\n";
  std::lock_guard<std::mutex> lk(g_mu);
  for (int r = 0; r < kSlots - 1; r++) {
    if (r == g_rank || (peer >= 0 && r != peer) || !g_filed[1 + r].at) continue;
    o += "rank " + std::to_string(r) + "'s last activity (sent " + age(now, g_filed[1 + r].at) + "):\n" +
         filed_lines(g_filed[1 + r], now);
  }
  o += "rank " + std::to_string(g_rank) + "'s (this one):\n" + filed_lines(g_filed[0], now);
  for (int ring : {kEng, kWire}) {
    Ev ev[kN];
    const int n = ring_read(ring, ev, ring == kEng ? kDumpEng : kDumpWire);
    for (int i = 0; i < n; i++) o += "  " + age(now, ev[i].ns) + "  " + words(ev[i]) + "\n";
  }
  emit(o);
}
void on_fatal(const char* msg) {
  add(kEng, kFatal);
  char w[600];
  std::snprintf(w, sizeof w, "rank %d stops: %s — its last activity:", g_rank, msg);
  dump(w, -1);
}
[[maybe_unused]] const bool g_hooked = (qlog::fatal_hook() = on_fatal, true);
}  // namespace
}  // namespace plus_crumbs

#define PLUS_CRUMBS_API extern "C" __attribute__((visibility("default")))

// on / off (server.breadcrumbs), this rank, the breadcrumb file ("" = the log only)
PLUS_CRUMBS_API void plus_crumbs_setup(int on, int rank, const char* path) {
  plus_crumbs::enabled().store(on != 0);
  plus_crumbs::g_rank = rank;
  std::snprintf(plus_crumbs::g_path, sizeof plus_crumbs::g_path, "%s", path ? path : "");
}
// the last n (≤ kN) events of ring 0 (engine) or 1 (transport) as text lines "<ns> <what>" into out (cap bytes, NUL)
PLUS_CRUMBS_API int plus_crumbs_text(int ring, int n, char* out, int cap) {
  using namespace plus_crumbs;
  Ev ev[kN];
  const int k = ring_read(ring == 1 ? kWire : kEng, ev, n < kN ? n : kN);
  std::string o;
  for (int i = 0; i < k; i++) o += std::to_string(ev[i].ns) + " " + words(ev[i]) + "\n";
  std::snprintf(out, size_t(cap), "%s", o.c_str());
  return k;
}
// file a text of lines "<ns> <what>": slot −1 = this rank's server calls, r = rank r's last activity (as it sent it)
PLUS_CRUMBS_API void plus_crumbs_file(int rank, const char* text) {
  using namespace plus_crumbs;
  const int s = rank < 0 ? 0 : 1 + rank;
  if (s >= kSlots) return;
  std::lock_guard<std::mutex> lk(g_mu);
  std::snprintf(g_filed[s].text, kText, "%s", text ? text : "");
  g_filed[s].at = now_ns();
}
// the dump (peer ≥ 0: that peer's filed activity only; −1: every peer's)
PLUS_CRUMBS_API void plus_crumbs_dump(const char* why, int peer) { plus_crumbs::dump(why ? why : "", peer); }
