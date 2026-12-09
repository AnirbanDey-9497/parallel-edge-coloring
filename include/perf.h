// Hardware performance counters for the calling process, summed over all of
// its threads (ParlayLib workers included), via perf_event_open. Counts user
// space only, so it works with the default perf_event_paranoid=2 on Linux.
// If counters are unavailable (VMs, containers, non-Linux), available()
// is false and values are -1.
#pragma once

#include <string>
#include <vector>

#ifdef __linux__
#include <dirent.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <sys/resource.h>

namespace ec {

inline long peak_rss_mb() {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_maxrss / 1024;  // Linux reports KB
}

struct PerfCounters {
  static constexpr int NEV = 5;
  static const char* name(int i) {
    static const char* n[NEV] = {"cycles", "instructions", "cache_refs", "cache_misses",
                                 "l1d_misses"};
    return n[i];
  }
  std::vector<int> fds;
  bool ok = false;

#ifdef __linux__
  static int open_ev(int i, pid_t tid) {
    struct perf_event_attr a {};
    a.size = sizeof(a);
    a.disabled = 1;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    switch (i) {
      case 0: a.type = PERF_TYPE_HARDWARE; a.config = PERF_COUNT_HW_CPU_CYCLES; break;
      case 1: a.type = PERF_TYPE_HARDWARE; a.config = PERF_COUNT_HW_INSTRUCTIONS; break;
      case 2: a.type = PERF_TYPE_HARDWARE; a.config = PERF_COUNT_HW_CACHE_REFERENCES; break;
      case 3: a.type = PERF_TYPE_HARDWARE; a.config = PERF_COUNT_HW_CACHE_MISSES; break;
      default:
        a.type = PERF_TYPE_HW_CACHE;
        a.config = PERF_COUNT_HW_CACHE_L1D | (PERF_COUNT_HW_CACHE_OP_READ << 8) |
                   (PERF_COUNT_HW_CACHE_RESULT_MISS << 16);
    }
    return (int)syscall(__NR_perf_event_open, &a, tid, -1, -1, 0);
  }
#endif

  // call after the thread pool exists (any parlay call has run)
  void start() {
    stop_close();
#ifdef __linux__
    ok = true;
    std::vector<pid_t> tids;
    if (DIR* d = opendir("/proc/self/task")) {
      while (auto* de = readdir(d))
        if (de->d_name[0] != '.') tids.push_back((pid_t)atoi(de->d_name));
      closedir(d);
    }
    for (pid_t t : tids)
      for (int i = 0; i < NEV; i++) {
        int fd = open_ev(i, t);
        if (fd < 0) { if (i < 2) ok = false; fds.push_back(-1); continue; }
        fds.push_back(fd);
      }
    if (!ok) { stop_close(); return; }
    for (int fd : fds)
      if (fd >= 0) { ioctl(fd, PERF_EVENT_IOC_RESET, 0); ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
#endif
  }

  std::vector<long long> stop() {
    std::vector<long long> v(NEV, -1);
#ifdef __linux__
    if (ok) {
      for (int i = 0; i < NEV; i++) v[i] = 0;
      bool have[NEV] = {};
      for (size_t j = 0; j < fds.size(); j++) {
        int fd = fds[j];
        if (fd < 0) continue;
        ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
        long long x = 0;
        if (read(fd, &x, sizeof(x)) == sizeof(x)) { v[j % NEV] += x; have[j % NEV] = true; }
      }
      for (int i = 0; i < NEV; i++) if (!have[i]) v[i] = -1;
    }
#endif
    stop_close();
    return v;
  }

  void stop_close() {
#ifdef __linux__
    for (int fd : fds) if (fd >= 0) close(fd);
#endif
    fds.clear();
  }
  ~PerfCounters() { stop_close(); }
};

}  // namespace ec
