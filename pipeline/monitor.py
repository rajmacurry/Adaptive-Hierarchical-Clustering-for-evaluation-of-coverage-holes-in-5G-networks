"""CPU and memory measurement of the full_run_* notebooks."""
import threading
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import psutil


class ResourceMonitor:
    def __init__(self, interval_s):
        self.proc = psutil.Process()
        self.interval_s = interval_s
        self.n_cpu = psutil.cpu_count(logical=True)
        self.samples = []   # (t, cpu_s, rss) from the sampler thread, plus start / stop
        self.stages = []    # (area, stage, start snapshot, end snapshot)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _snap(self):
        ct = self.proc.cpu_times()
        return time.perf_counter(), ct.user + ct.system, self.proc.memory_info().rss

    def _run(self):
        while not self._stop.wait(self.interval_s):
            self.samples.append(self._snap())

    def start(self):
        self.start_snap = self._snap()
        self.samples.append(self.start_snap)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        self.stop_snap = self._snap()
        self.samples.append(self.stop_snap)

    @contextmanager
    def stage(self, area, name):
        s0 = self._snap()
        yield
        self.stages.append((area, name, s0, self._snap()))

    def _window(self, s0, s1, t, c, m, mids, pct):
        (t0, c0, m0), (t1, c1, m1) = s0, s1
        wall, cpu = t1 - t0, c1 - c0
        # CPU time is counted in ~15.6 ms ticks on Windows: no CPU % for windows shorter than one interval.
        avg = cpu / wall * 100 if wall >= self.interval_s else np.nan
        in_iv = (mids >= t0) & (mids <= t1)
        peak_cpu = max(pct[in_iv].max(), avg) if in_iv.any() and not np.isnan(avg) else avg
        in_s = (t >= t0) & (t <= t1)
        peak_rss = max(m0, m1, m[in_s].max() if in_s.any() else 0)
        base = self.start_snap[2]
        return dict(
            wall_s=wall, cpu_time_s=cpu,
            avg_cpu_pct=avg, peak_cpu_pct=peak_cpu,
            avg_cpu_pct_norm=avg / self.n_cpu, peak_cpu_pct_norm=peak_cpu / self.n_cpu,
            peak_rss_mb=peak_rss / 2**20, peak_rss_increase_mb=(peak_rss - base) / 2**20,
            n_intervals=int(in_iv.sum()),
        )

    def summary(self):
        """One row per stage, one total per area, and one overall total."""
        t, c, m = (np.array(v, dtype=float) for v in zip(*sorted(self.samples)))
        mids = (t[1:] + t[:-1]) / 2
        pct = np.diff(c) / np.diff(t) * 100
        rows = [dict(area=a, stage=s, **self._window(s0, s1, t, c, m, mids, pct))
                for a, s, s0, s1 in self.stages]
        for area in dict.fromkeys(a for a, *_ in self.stages):
            st = [(s0, s1) for a, _, s0, s1 in self.stages if a == area]
            rows.append(dict(area=area, stage="TOTAL", **self._window(st[0][0], st[-1][1], t, c, m, mids, pct)))
        rows.append(dict(area="ALL", stage="TOTAL", **self._window(self.start_snap, self.stop_snap, t, c, m, mids, pct)))
        return pd.DataFrame(rows)
