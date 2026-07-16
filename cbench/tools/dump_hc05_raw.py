#!/usr/bin/env python3
"""Raw byte dump from the HC-05 RFCOMM link — diagnosis tool.

Prints a timestamped hex+ASCII line for every chunk received, so baud
mismatches (garbage bytes with no newlines) are visible.

Usage: python3 dump_hc05_raw.py XX:XX:XX:XX:XX:XX [seconds]
"""
import socket
import sys
import time

mac = sys.argv[1]
dur = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0

s = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM,
                  socket.BTPROTO_RFCOMM)
print(f"connecting to {mac}...", flush=True)
s.connect((mac, 1))
print("connected, dumping raw bytes:", flush=True)
s.settimeout(0.5)

t0 = time.time()
total = 0
while time.time() - t0 < dur:
    try:
        chunk = s.recv(256)
    except socket.timeout:
        continue
    if not chunk:
        print("[remote closed]", flush=True)
        break
    total += len(chunk)
    ts = time.time() - t0
    hx = " ".join(f"{b:02x}" for b in chunk)
    asc = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
    print(f"[{ts:6.2f}s +{len(chunk):3d}] {hx}", flush=True)
    print(f"           ascii: {asc}", flush=True)
s.close()
print(f"total {total} bytes in {dur:.0f} s", flush=True)
