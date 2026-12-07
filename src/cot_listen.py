"""Print CoT events received over UDP, for checking src/cot.py output without TAK installed.

python -m src.cot_listen                          # TAK SA multicast 239.2.3.1:6969
python -m src.cot_listen --iface 192.168.1.10     # join the group on this interface (its local IPv4 address)
python -m src.cot_listen --url udp://127.0.0.1:6970 --seconds 60 --count-only
"""

import argparse
import signal
import socket
import struct
import time
import xml.etree.ElementTree as ET

from src.cot import DEFAULT_URL, parse_url


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL, help="udp://host:port to listen on (multicast groups are joined)")
    ap.add_argument("--iface", metavar="IP", help="multicast: local IPv4 address of the interface to join on "
                    "(default: the kernel's choice, usually the default route's)")
    ap.add_argument("--seconds", type=float, help="stop after this long")
    ap.add_argument("--raw", action="store_true", help="also print each event's XML")
    ap.add_argument("--count-only", action="store_true", help="print only the totals at exit")
    args = ap.parse_args()
    host, port = parse_url(args.url)
    host = socket.gethostbyname(host)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    multicast = socket.inet_aton(host)[0] in range(224, 240)
    sock.bind(("" if multicast else host, port))
    if multicast:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                        struct.pack("4s4s", socket.inet_aton(host), socket.inet_aton(args.iface or "0.0.0.0")))
    sock.settimeout(0.5)

    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, interrupt)                 # also when started in the background (SIGINT ignored there)
    signal.signal(signal.SIGTERM, interrupt)
    print(f"listening on {args.url}" + (f" via {args.iface}" if args.iface else ""), flush=True)
    end = time.monotonic() + args.seconds if args.seconds else None
    counts, last = {}, None
    try:
        while end is None or time.monotonic() < end:
            try:
                data, src = sock.recvfrom(65536)
            except socket.timeout:
                continue
            if data[:1] == b"\xbf":                         # TAK protocol v1 (protobuf), which ATAK may send on 6969
                counts["TAK protobuf"] = counts.get("TAK protobuf", 0) + 1
                if not args.count_only:
                    print(f"{src[0]}: TAK protobuf ({len(data)} bytes, not decoded)", flush=True)
                continue
            try:
                ev = ET.fromstring(data)
            except ET.ParseError as e:
                print(f"{src[0]}: not XML ({e})")
                continue
            pt = ev.find("point")
            rem = ev.find("detail/remarks")
            counts[ev.get("type")] = counts.get(ev.get("type"), 0) + 1
            last = data
            if not args.count_only:
                where = ("no <point>" if pt is None else
                         f"lat {pt.get('lat')} lon {pt.get('lon')} hae {pt.get('hae')} ce {pt.get('ce')}")
                print(f"{ev.get('uid')} {ev.get('type')} {where} stale {ev.get('stale')} | "
                      f"{rem.text if rem is not None else ''}", flush=True)
                if args.raw:
                    print(data.decode(errors="replace"), flush=True)
    except KeyboardInterrupt:
        pass
    print(f"received {sum(counts.values())} events: {counts}")
    if last is not None and args.count_only:
        print("last event:", last.decode(errors="replace"))


if __name__ == "__main__":
    main()
