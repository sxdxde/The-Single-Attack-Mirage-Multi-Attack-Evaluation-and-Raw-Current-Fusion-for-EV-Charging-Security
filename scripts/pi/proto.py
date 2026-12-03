"""Wire format shared by evse_sender.py, attacker_proxy.py and pi_receiver.py (Test D)."""
import struct

MAGIC = b"FDI1"
HELLO = struct.Struct("<4sII")          # magic, run_id (opaque label), n_steps
MSG = struct.Struct("<Iq15d")           # seq, send_ts_ns (sender monotonic), x[14], y_reported
REPLY = struct.Struct("<IqqddBxxx")     # seq, echoed send_ts_ns, pi_recv_wall_ns, eoe, yhat, flag
END_SEQ = 0xFFFFFFFF


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)
