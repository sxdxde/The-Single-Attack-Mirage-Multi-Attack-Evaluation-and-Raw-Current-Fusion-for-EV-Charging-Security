"""
pi_monitor.py -- Pi health snapshots (CPU temperature, throttling, CPU frequency, memory).

Uses vcgencmd for temperature, throttling and ARM clock. Memory comes from /proc/meminfo.
get_throttled bits 16-19 are sticky since boot, so a check at the end of a run also shows
throttling that happened at any point during the run.
A run is valid only if get_throttled == 0x0 at its start and end.
"""
import os
import subprocess
import threading
import time


DASH_PIDFILE = os.path.expanduser("~/proj/.pi_dashboard.pid")


def dashboard_running():
    try:
        pid = int(open(DASH_PIDFILE).read().strip())
        return "pi_dashboard.py" in open(f"/proc/{pid}/cmdline").read()
    except Exception:
        return False


def refuse_if_dashboard(test):
    """Timing tests (B, E) must not run while pi_dashboard.py is up: it would add load and disturb the timing."""
    if dashboard_running():
        raise SystemExit(f"Test {test} refused: pi_dashboard.py is running. Run ./stop_pi_dashboard.sh first.")


def _vc(*args):
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"ERR {e}"


def snapshot():
    t = _vc("measure_temp")                       # temp=54.5'C
    th = _vc("get_throttled")                     # throttled=0x0
    clk = _vc("measure_clock", "arm")             # frequency(48)=1800457088
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            mem[k] = int(v.split()[0])
    try:
        temp_c = float(t.split("=")[1].split("'")[0])
    except Exception:
        temp_c = float("nan")
    try:
        throttled = th.split("=")[1]
    except Exception:
        throttled = "ERR"
    try:
        mhz = int(clk.split("=")[1]) / 1e6
    except Exception:
        mhz = float("nan")
    return dict(wall=time.time(), temp_c=temp_c, throttled=throttled, arm_mhz=round(mhz, 1),
                mem_avail_mb=round(mem["MemAvailable"] / 1024, 1),
                mem_used_mb=round((mem["MemTotal"] - mem["MemAvailable"]) / 1024, 1),
                governor=_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                rss_mb=round(_rss_mb(), 1))


def _read(p):
    try:
        return open(p).read().strip()
    except Exception:
        return "n/a"


def _rss_mb():
    try:
        with open(f"/proc/{os.getpid()}/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except Exception:
        pass
    return float("nan")


class Sampler:
    """Background snapshot every `period` s (for the long replay runs; not used inside Test B's timed loop)."""

    def __init__(self, period=5.0):
        self.period, self.samples, self._stop = period, [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.period):
            self.samples.append(snapshot())

    def start(self):
        self.samples.append(snapshot())
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join()
        self.samples.append(snapshot())
        return self.samples


def summarize(samples):
    ok = lambda k: [s[k] for s in samples if s[k] == s[k]]
    return dict(n=len(samples),
                temp_c_min=min(ok("temp_c")), temp_c_max=max(ok("temp_c")),
                arm_mhz_min=min(ok("arm_mhz")), arm_mhz_max=max(ok("arm_mhz")),
                mem_avail_mb_min=min(ok("mem_avail_mb")),
                throttled_values=sorted({s["throttled"] for s in samples}),
                throttled_ok=all(s["throttled"] == "0x0" for s in samples))


if __name__ == "__main__":
    print(snapshot())
