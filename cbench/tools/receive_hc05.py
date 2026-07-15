#!/usr/bin/env python3
"""Receive cbench output from the HC-05 bluetooth module.

Usage:
    python3 receive_hc05.py XX:XX:XX:XX:XX:XX          # bluetooth MAC
    python3 receive_hc05.py /dev/rfcomm0               # bound rfcomm device

With a MAC address it opens an RFCOMM socket (channel 1, the HC-05 SPP
channel) using the Python standard library — no extra packages. The module
must already be *paired* (PIN usually 1234) via bluetoothctl; pairing is
enough, no need to bind rfcomm.

Prints everything received and stops automatically after one complete
benchmark pass (the line starting with "done"), or on Ctrl-C.
"""
import socket
import sys
import time


def read_stream(read_fn, close_fn):
    buf = b""
    lines = []
    seen_banner = False
    try:
        while True:
            chunk = read_fn()
            if not chunk:
                time.sleep(0.05)
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("ascii", "replace").rstrip("\r")
                print(text, flush=True)
                if text.startswith("zeta-filter cbench"):
                    seen_banner = True
                    lines = []
                lines.append(text)
                if seen_banner and text.startswith("done"):
                    return lines
    except KeyboardInterrupt:
        return lines
    finally:
        close_fn()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    target = sys.argv[1]

    if target.startswith("/"):
        f = open(target, "rb", buffering=0)
        lines = read_stream(lambda: f.read(256), f.close)
    else:
        sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM,
                             socket.BTPROTO_RFCOMM)
        print(f"connecting to {target} (RFCOMM channel 1)...", file=sys.stderr)
        sock.connect((target, 1))
        print("connected — waiting for benchmark output "
              "(new pass every 5 s)...", file=sys.stderr)
        sock.settimeout(0.5)

        def rd():
            try:
                return sock.recv(256)
            except socket.timeout:
                return b""

        lines = read_stream(rd, sock.close)

    out = "m4_results.txt"
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nsaved {len(lines)} lines to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
