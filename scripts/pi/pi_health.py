"""
pi_health.py -- tiny Pi health reporter. Sends one UDP datagram per second to the Mac dashboard.

Reads CPU temperature, throttling flag, CPU frequency, CPU load per core and RAM used.
Cheap sources only: /sys and /proc, plus one `vcgencmd get_throttled` call per sample (there is no
sysfs source for the throttle flag). Do NOT run it during Test C.

  python3 pi_health.py --host 192.168.2.1 --port 9101 --period 1.0
"""
import argparse
import json
import socket
import subprocess
import time


def read_cpu_times():
    out = []
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                v = [int(x) for x in line.split()[1:]]
                out.append((v[3] + v[4], sum(v)))        # idle+iowait, total
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.2.1")
    ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--period", type=float, default=1.0)
    a = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    prev, seq = read_cpu_times(), 0
    nxt = time.monotonic()
    while True:
        nxt += a.period
        time.sleep(max(0.0, nxt - time.monotonic()))
        cur = read_cpu_times()
        load = [round(100.0 * (1 - (ci - pi) / max(1, ct - pt)), 1) for (pi, pt), (ci, ct) in zip(prev, cur)]
        prev = cur
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            temp = int(f.read()) / 1000.0
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
            mhz = int(f.read()) / 1000.0
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":")
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = int(v.split()[0])
        try:
            thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout.strip().split("=")[1]
        except Exception:
            thr = "ERR"
        msg = dict(t="health", seq=seq, pi_wall=time.time(), temp_c=temp, throttled=thr, arm_mhz=mhz, load=load,
                   ram_used_mb=round((mem["MemTotal"] - mem["MemAvailable"]) / 1024, 1))
        sock.sendto(json.dumps(msg).encode(), (a.host, a.port))
        seq += 1


if __name__ == "__main__":
    main()
