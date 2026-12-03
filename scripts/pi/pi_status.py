"""
pi_status.py -- optional detector status feed (UDP).

  * to pi_dashboard.py on the Pi: 127.0.0.1:9102 (raw step events)
  * optionally ALSO to the Mac dashboard (dashboard_server.py): pass mac="192.168.2.1". The events are translated to
    the Mac dashboard format (run_start / step / run_end) on UDP port 9100.

Off by default. A detector enables it explicitly (pi_replay.py --status [--mac IP], pi_replay_fusion.py --status [--mac IP],
or PI_DASH=1 for pi_receiver.py), so the timing tests (B, E) never pay for it. Fire and forget: datagrams are dropped
if nobody listens.
"""
import json
import socket


class Publisher:
    def __init__(self, enabled=True, host="127.0.0.1", port=9102, mac=None, mac_port=9100, model=""):
        self.enabled = enabled
        self._addr = (host, port)
        self._mac = (mac, mac_port) if mac else None
        self._model = model
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if enabled else None

    def __bool__(self):
        return self.enabled

    def _udp(self, addr, obj):
        try:
            self._sock.sendto(json.dumps(obj).encode(), addr)
        except OSError:
            pass

    def send(self, **kw):
        if not self.enabled:
            return
        self._udp(self._addr, kw)
        if self._mac:
            self._send_mac(kw)

    def _send_mac(self, kw):
        pos = (kw.get("seed") or self._seed) - 42 if (kw.get("seed") or getattr(self, "_seed", None)) else 0
        if kw.get("done"):
            self._udp(self._mac, dict(t="run_end", pos=pos, model=self._model))
            return
        if kw.get("seed"):
            self._seed = kw["seed"]
            pos = self._seed - 42
        if kw["step"] == 0:
            self._udp(self._mac, dict(t="run_start", pos=pos, seed=getattr(self, "_seed", 42 + pos), run_id=pos, n=kw.get("n"),
                                      onset=kw.get("onset"), end=kw.get("end"), rate=kw.get("rate"), ub=kw.get("ub"),
                                      label=kw.get("label"), model=self._model))
        alt = kw.get("onset") is not None and kw["onset"] <= kw["step"] < (kw.get("end") or 0)
        self._udp(self._mac, dict(t="step", pos=pos, model=self._model, seq=kw["step"], y=kw.get("y"), y_orig=kw.get("y_orig"),
                                  altered=int(alt), eoe=kw["eoe"], yhat=kw.get("yhat"), flag=kw["flag"], link_rtt_ms=None))
