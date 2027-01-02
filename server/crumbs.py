"""crumbs.py — last-activity breadcrumbs (server.breadcrumbs, default true; log-only, no output change): when a node dies
silently, what each rank was doing last.

In memory only, fixed size: every engine call of this rank (its name and arguments, when it started, when it ended) in a
ring of RING slots, and the engine's own rings (core/crumbs.h: steps, graph captures and let-gos, checkpoint and
[prefix] jobs, draft calls, the RDMA transport's calls and completions), read through the engine module's C exports
(core/crumbs.cc, ctypes). Once a second a thread sends this rank's last activity (≤ CALLS calls, ≤ 6 engine and ≤ 4
transport events, as text) to the other ranks over the command link, where it is kept in memory (the engine's filed
slot, so its own failure path prints it too). While everything is well nothing is written anywhere.

One bounded dump (≤ ~40 lines), once a process, to the serve log and the breadcrumb file (fsync'd): when this rank sees
a peer gone (rank 0: a worker's link closed; a worker: rank 0's link dropped) — the peer's last activity (as it last
sent it, oldest first, each line's age) and this rank's own —, or when the engine stops on a failure (qlog::fail, e.g.
an RDMA completion error: core/crumbs.cc's hook prints the same from what was filed).

An engine without the exports (e.g. the server tests' fake engine) keeps the same rings and dump in Python, without
the engine's events."""
import ctypes
import os
import sys
import threading
import time

import qlog

RING = 32      # engine calls kept
CALLS = 8      # … of them in a dump / sent to the peers
SEND_S = 1.0   # seconds between two sends to the peers
TEXT = 16384   # bytes of the engine's rings as text (plus_crumbs_text)


def _summary(name, args):
    try:
        import stall
        return stall.summary(name, args)
    except Exception:  # (a summary must never take the server down)
        return name


class _Tracked:
    """the engine through this: each call's name, arguments, start and end in the ring (four list stores a call)"""

    def __init__(self, eng, c):
        self._eng, self._c, self._fns = eng, c, {}

    def __getattr__(self, name):
        fn = self._fns.get(name)
        if fn is not None:
            return fn
        v = getattr(self._eng, name)
        if not callable(v):
            return v
        c = self._c

        def call(*args, **kw):
            i = c.n
            c.n = i + 1
            s = c.ring[i % RING]
            s[0], s[1], s[2], s[3] = time.time(), name, args, 0.0
            try:
                return v(*args, **kw)
            finally:
                s[3] = time.time()
        self._fns[name] = call
        return call


class Crumbs:
    def __init__(self, mod, rank, path, on=True):
        """mod: the engine module (its file has core/crumbs.cc's exports); rank: this rank; path: the breadcrumb file a
        dump appends to; on: server.breadcrumbs"""
        self.on, self.rank, self.path = bool(on), rank, path
        self.ring = [[0.0, None, (), 0.0] for _ in range(RING)]
        self.n = 0
        self.peers = {}      # rank → (text, when it came): the Python dump's (no engine exports)
        self.dumped = False
        self.lib = None
        f = getattr(mod, "__file__", None)
        if f and f.endswith(".so"):
            try:
                lib = ctypes.CDLL(f)
                lib.plus_crumbs_setup.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
                lib.plus_crumbs_text.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
                lib.plus_crumbs_file.argtypes = [ctypes.c_int, ctypes.c_char_p]
                lib.plus_crumbs_dump.argtypes = [ctypes.c_char_p, ctypes.c_int]
                self.lib = lib
            except (OSError, AttributeError):  # (an engine built before core/crumbs.cc: the Python rings only)
                self.lib = None
        if self.lib is not None:
            self.lib.plus_crumbs_setup(int(self.on), int(rank), path.encode())

    def track(self, eng):
        return _Tracked(eng, self) if self.on else eng

    # ---- text: lines "<ns> <what>" -------------------------------------------------------------------------------
    def calls_text(self):
        n, out = self.n, []
        for i in range(max(0, n - CALLS), n):
            t0, name, args, t1 = list(self.ring[i % RING])
            if name is None:
                continue
            what = _summary(name, args) + (f" · took {t1 - t0:.3f} s" if t1 else " · running")
            out.append(f"{int(t0 * 1e9)} call {what}")
        return "\n".join(out) + ("\n" if out else "")

    def engine_text(self):
        if self.lib is None:
            return ""
        b = ctypes.create_string_buffer(TEXT)
        s = ""
        for ring, k in ((0, 6), (1, 4)):
            self.lib.plus_crumbs_text(ring, k, b, TEXT)
            s += b.value.decode(errors="replace")
        return s

    def snapshot(self):
        return self.calls_text() + self.engine_text()

    def file_peer(self, rank, text):
        """a peer's last activity (its frame on the command link): kept in memory for a dump"""
        if not self.on:
            return
        if self.lib is not None:
            self.lib.plus_crumbs_file(int(rank), str(text).encode())
        else:
            self.peers[int(rank)] = (str(text), time.time())

    # ---- the send thread ---------------------------------------------------------------------------------------
    def start(self, send):
        """send(text): this rank's last activity to the peers (the command link, never on the step path)"""
        if not self.on:
            return

        def run():
            while not self.dumped:
                time.sleep(SEND_S)
                try:
                    if self.lib is not None:
                        self.lib.plus_crumbs_file(-1, self.calls_text().encode())  # (the engine's failure dump)
                    send(self.snapshot())
                except Exception:  # (a link going down: its own watcher says so)
                    return
        threading.Thread(target=run, daemon=True, name="crumbs").start()

    # ---- the dump ----------------------------------------------------------------------------------------------
    def dump(self, why, peer=-1):
        """once: why (e.g. "rank 1 is gone (link closed) — its last activity:"), the peers' (peer ≥ 0: that one's) last
        activity, then this rank's — to the log and the breadcrumb file (fsync'd)"""
        if not self.on or self.dumped:
            return
        self.dumped = True
        if self.lib is not None:
            self.lib.plus_crumbs_file(-1, self.calls_text().encode())
            sys.stdout.flush()
            self.lib.plus_crumbs_dump(why.encode(), int(peer))
            return
        now = time.time()

        def lines(text):
            out = []
            for x in text.splitlines():
                ns, _, what = x.partition(" ")
                try:
                    out.append(f"  {now - int(ns) / 1e9:8.2f} s ago  {what}")
                except ValueError:
                    continue
            return out
        o = [why]
        for r, (text, at) in sorted(self.peers.items()):
            if r == self.rank or (peer >= 0 and r != peer):
                continue
            o.append(f"rank {r}'s last activity (sent {now - at:8.2f} s ago):")
            o += lines(text)
        o.append(f"rank {self.rank}'s (this one):")
        o += lines(self.calls_text())
        qlog.warn("peer", "\n".join(o))
        sys.stdout.flush()
        if self.path:
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    os.write(fd, ("[peer] " + "\n".join(o) + "\n").encode())
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
