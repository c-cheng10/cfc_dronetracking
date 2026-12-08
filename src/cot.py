"""Cursor on Target (CoT) output: confirmed drone tracks to TAK (WinTAK / ATAK / WebTAK / TAK Server) over UDP.

    from src.cot import CameraSite, CotSender
    site = CameraSite(lat=45.4, lon=-75.7, alt_m=70, heading_deg=247, tilt_deg=0)
    cot = CotSender("udp://239.2.3.1:6969", site, session="20261206-143551", iface="192.168.1.10")
    cot.tick()                                        # every window: the camera's own sensor event every SELF_EVERY_S
    cot.track(track_id, cx, cy, width_px, score)      # each voted window with a track (rate-limited per track)
    cot.end_lost(live_track_ids)                      # tracks the tracker dropped: a stale-now event and a delete each
    cot.close()                                       # ends every track still shown, then closes the socket

python -m src.cot --check                             # offline checks plus a loopback send/receive on 127.0.0.1

Where to send. TAK's SA multicast group (DEFAULT_URL) suits ATAK and WinTAK. iTAK on an iPhone, on a home router, got
nothing by multicast but did receive the subnet broadcast to port 4242 (December 7): there, use udp://<subnet>.255:4242
(e.g. udp://192.168.2.255:4242), or the phone's own address, udp://PHONE_IP:4242.

Event types (MIL-STD-2525 function codes as CoT types; MITRE CoTtypes.xml, as tabulated in the cottak crate):
  drone  "a-u-A-M-H-Q": atom, Unknown affiliation, Air, Military, rotary wing (H), drone/RPV/UAV (Q). Unknown, not
         hostile ("h") or suspect ("s"): the detector says "a small multirotor is there", not whose it is; an operator
         reclassifies in TAK. 2525 has a civil rotary-wing type ("a-u-A-C-H") but no civil rotary-wing UAV, and the
         military UAV icon is the one TAK operators expect for counter-UAS tracks.
  camera "a-f-G-E-S": friendly Ground Equipment Sensor, with an ATAK <sensor> detail so TAK draws the field-of-view
         wedge; each drone event carries <link relation="p-p"> to it.
how: "m-a" (machine, tracker) for drones; "h-e" (human, estimated) for the camera, whose position is typed in.
Neither is "m-g" (GPS): the drone position is not a fix.

Position. The camera gives a bearing, not a range. Range is estimated from the apparent width,
    range = drone_size_m / (width_px * pitch_mm / focal_mm)     (small-angle; 0.29 m DJI Mini 4K at 20 px -> 7.7 m)
clamped to [RANGE_MIN_M, RANGE_MAX_M]. drone_size_m is the prop-to-prop width, so the caller passes the box width, not
max(width, height) (the tracker's height gain is twice its width gain). The pixel's ray is built in the camera frame
(right = x, up = y, forward = focal length, all mm on the sensor) and rotated by the tilt T about the right axis (roll
assumed 0): forward_h = f cos T - y sin T, up = f sin T + y cos T; true bearing = heading + atan2(x, forward_h),
elevation angle = atan2(up, hypot(x, forward_h)). The point is projected from the camera along that bearing by the
ground distance range*cos(elev) with the spherical destination-point formula, and hae = camera hae + range*sin(elev).
ce (1-sigma circular error, metres, which TAK draws as a circle) = max(CE_FRACTION * range, CE_MIN_M): the size-based
range is good to a factor of ~2 at best (swept or partial boxes, the drone's pose), so at 0.5x-2x the far-side error is
100% of range; le (vertical error) likewise. Cross-range error is only range x ~2 mrad.
No <track course/speed> on drone events: successive size-based positions jump by ~2x in range between windows, so a
velocity from them would be noise that TAK draws as a vector.

Altitude. hae is height above the WGS-84 ellipsoid, not above mean sea level (a map or phone usually gives MSL).
hae = MSL + N, where N is the geoid undulation (EGM96, Ottawa: N ~ -34 m, so 70 m MSL is ~36 m hae). If the camera's
hae is unknown (UNKNOWN, the default) every event sends hae = le = 9999999.0, CoT's "unknown", and TAK clamps to ground.

Times are wall-clock UTC (also on replays, so TAK shows the events as current); stale = now + STALE_S. TAK clients
compare stale against their own clock, so the laptop must be NTP-synced to within a few seconds of the TAK devices.
A lost track gets an explicit stale-now event (end_lost) rather than lingering until its stale time, then a TAK delete
(t-x-d-d with <__forcedelete/>, delete_event): iTAK kept a stale icon on the map (December 7).
Stdlib only. A CotSender never raises into the detection loop: socket errors are printed (once per errno) and dropped;
the destination is resolved once and the socket is non-blocking, so a dead DNS server or full buffer cannot stall it.
"""

import argparse
import math
import socket
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

DRONE_TYPE = "a-u-A-M-H-Q"
SENSOR_TYPE = "a-f-G-E-S"
DELETE_TYPE = "t-x-d-d"                # TAK tasking: delete the <link>ed item
DRONE_HOW = "m-a"                      # machine, tracker
SENSOR_HOW = "h-e"                     # human, estimated: the camera position is typed in
UNKNOWN = 9999999.0                    # CoT's value for an unknown hae / ce / le
DEFAULT_URL = "udp://239.2.3.1:6969"   # TAK situational-awareness multicast
EARTH_R_M = 6_371_008.8                # mean Earth radius
DRONE_SIZE_M = 0.29                    # DJI Mini 4K across the unfolded props
RANGE_MIN_M, RANGE_MAX_M = 2.0, 2000.0
CE_FRACTION, CE_MIN_M = 1.0, 5.0
STALE_S = 15.0                         # a track vanishes from TAK this long after its last event (lost tracks: end_lost)
SENSOR_RANGE_M = 50.0                  # length of the drawn field-of-view wedge (a 0.29 m drone at 6 px is 26 m away)
SELF_STALE_S = 30.0
SELF_EVERY_S = 10.0
MIN_INTERVAL_S = 0.5                   # at most 2 events per second per track


@dataclass
class CameraSite:
    lat: float                         # degrees
    lon: float
    alt_m: float = UNKNOWN             # height above the WGS-84 ellipsoid (hae, not MSL), metres; UNKNOWN if not known
    heading_deg: float = 0.0           # true bearing of the optical axis
    tilt_deg: float = 0.0              # optical axis above the horizon
    focal_mm: float = 8.0
    pitch_mm: float = 0.015
    width: int = 640
    height: int = 480
    drone_size_m: float = DRONE_SIZE_M

    def settings(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @property
    def alt_known(self):
        return self.alt_m < UNKNOWN

    def fov(self):
        """(horizontal, vertical) field of view, degrees."""
        return tuple(2 * math.degrees(math.atan(n / 2 * self.pitch_mm / self.focal_mm)) for n in (self.width, self.height))


def iso(t):
    """ISO-8601 UTC with milliseconds and Z, as TAK writes it."""
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def destination(lat, lon, bearing_deg, dist_m):
    """Point dist_m from (lat, lon) along the initial true bearing, on a sphere (exact for any distance)."""
    p1, l1, b, d = math.radians(lat), math.radians(lon), math.radians(bearing_deg), dist_m / EARTH_R_M
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540) % 360 - 180


def distance_bearing(lat1, lon1, lat2, lon2):
    """Haversine distance (m) and initial true bearing (deg) from point 1 to point 2."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    d = 2 * EARTH_R_M * math.asin(math.sqrt(min(1.0, a)))
    b = math.degrees(math.atan2(math.sin(dl) * math.cos(p2), math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)))
    return d, b % 360


def ray_angles(site, cx, cy, tilt_deg=0.0):
    """(azimuth, elevation) in degrees of pixel (cx, cy)'s ray, for the optical axis tilt_deg above the horizon (roll 0).
    With tilt_deg=0 these are relative to the optical axis, right and up positive. Exact, not per-axis atan."""
    x = (cx - site.width / 2) * site.pitch_mm                             # mm on the sensor: right
    y = (site.height / 2 - cy) * site.pitch_mm                            # up
    f, t = site.focal_mm, math.radians(tilt_deg)
    fwd_h, up = f * math.cos(t) - y * math.sin(t), f * math.sin(t) + y * math.cos(t)
    return math.degrees(math.atan2(x, fwd_h)), math.degrees(math.atan2(up, math.hypot(x, fwd_h)))


def estimate(site, cx, cy, width_px):
    """Where a drone seen at pixel (cx, cy), width_px wide, probably is. Returns a dict for drone_event."""
    az, el = ray_angles(site, cx, cy)                                     # relative to the optical axis (remarks)
    az_t, elev = ray_angles(site, cx, cy, site.tilt_deg)                  # relative to true north and the horizon
    pixel_rad = site.pitch_mm / site.focal_mm
    rng = site.drone_size_m / (max(width_px, 0.5) * pixel_rad)
    rng = min(max(rng, RANGE_MIN_M), RANGE_MAX_M)
    true_bearing = (site.heading_deg + az_t) % 360
    lat, lon = destination(site.lat, site.lon, true_bearing, rng * math.cos(math.radians(elev)))
    ce = max(CE_FRACTION * rng, CE_MIN_M)
    if site.alt_known:
        hae, le = site.alt_m + rng * math.sin(math.radians(elev)), ce
    else:
        hae = le = UNKNOWN
    return {"lat": lat, "lon": lon, "hae": hae, "ce": ce, "le": le,
            "range_m": rng, "azimuth": az, "elevation": el, "bearing": true_bearing, "elev_angle": elev}


XML_DECL = b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'


def _xml(ev):
    return XML_DECL + ET.tostring(ev, encoding="unicode").encode()


def _event(uid, kind, how, lat, lon, hae, ce, le, now, stale_s):
    ev = ET.Element("event", version="2.0", uid=uid, type=kind, how=how,
                    time=iso(now), start=iso(now), stale=iso(now + timedelta(seconds=stale_s)))
    ET.SubElement(ev, "point", lat=f"{lat:.7f}", lon=f"{lon:.7f}", hae=f"{hae:.1f}", ce=f"{ce:.1f}", le=f"{le:.1f}")
    return ev, ET.SubElement(ev, "detail")


def drone_event(uid, callsign, est, score=None, sensor_uid=None, now=None, stale_s=STALE_S):
    """CoT XML (bytes) for one drone track position from estimate(). stale_s=0 ends the track (TAK removes it)."""
    now = now or datetime.now(timezone.utc)
    ev, detail = _event(uid, DRONE_TYPE, DRONE_HOW, est["lat"], est["lon"], est["hae"], est["ce"], est["le"], now, stale_s)
    ET.SubElement(detail, "contact", callsign=callsign)
    if sensor_uid:
        ET.SubElement(detail, "link", uid=sensor_uid, relation="p-p", type=SENSOR_TYPE)
    ET.SubElement(detail, "remarks").text = (
        f"event camera UAS detection; GRU score {'n/a' if score is None else f'{score:.2f}'}; azimuth "
        f"{est['azimuth']:+.1f} deg (true bearing {est['bearing']:.1f}), elevation {est['elevation']:+.1f} deg; "
        f"estimated range {est['range_m']:.0f} m; bearing-only, range estimated from apparent size")
    return _xml(ev)


def sensor_event(uid, callsign, site, now=None, stale_s=SELF_STALE_S):
    """CoT XML (bytes) for the camera itself, with ATAK's <sensor> detail (TAK draws the field-of-view wedge)."""
    now = now or datetime.now(timezone.utc)
    alt, le = (site.alt_m, 5.0) if site.alt_known else (UNKNOWN, UNKNOWN)
    ev, detail = _event(uid, SENSOR_TYPE, SENSOR_HOW, site.lat, site.lon, alt, 5.0, le, now, stale_s)
    ET.SubElement(detail, "contact", callsign=callsign)
    fov, vfov = site.fov()
    ET.SubElement(detail, "sensor", azimuth=f"{site.heading_deg % 360:.1f}", fov=f"{fov:.1f}", vfov=f"{vfov:.1f}",
                  elevation=f"{site.tilt_deg:.1f}", roll="0", range=f"{SENSOR_RANGE_M:.0f}", displayMagneticReference="0")
    ET.SubElement(detail, "remarks").text = (f"event camera (drone detector); heading {site.heading_deg:.1f} deg true, "
                                             f"tilt {site.tilt_deg:+.1f} deg, horizontal field of view {fov:.1f} deg")
    return _xml(ev)


def delete_event(target_uid, target_type, now=None, stale_s=20.0):
    """CoT XML (bytes) telling TAK to remove target_uid from the map: type t-x-d-d, the target in <link>, <__forcedelete/>."""
    now = now or datetime.now(timezone.utc)
    ev, detail = _event(f"{target_uid}-delete-{int(now.timestamp() * 1000)}", DELETE_TYPE, "h-g-i-g-o", 0.0, 0.0,
                        UNKNOWN, UNKNOWN, UNKNOWN, now, stale_s)
    ET.SubElement(detail, "link", uid=target_uid, relation="none", type=target_type)
    ET.SubElement(detail, "__forcedelete")
    return _xml(ev)


def parse_url(url):
    """udp://host:port -> (host, port). Only UDP (unicast or multicast)."""
    u = urlparse(url)
    if u.scheme != "udp" or not u.hostname or not u.port:
        raise ValueError(f"--cot wants udp://host:port, e.g. {DEFAULT_URL}; got {url!r}")
    return u.hostname, u.port


class CotSender:
    """Sends CoT over UDP. Rate-limited per track; never raises after construction (errors are printed and dropped).
    The destination is resolved once here; if that fails the sender prints why and stays off (sends nothing).
    iface: the local IPv4 address of the interface multicast goes out on (else the kernel picks the default route's)."""

    def __init__(self, url, site, session, min_interval_s=MIN_INTERVAL_S, self_every_s=SELF_EVERY_S, clock=time.monotonic,
                 iface=None):
        host, port = parse_url(url)
        self.url, self.site, self.session = url, site, session
        self.min_interval_s, self.self_every_s, self.clock = min_interval_s, self_every_s, clock
        self.sensor_uid = f"cfc-camera-{session}"
        self.last_sent, self.last_est = {}, {}                              # per uid: wall time, estimate (for end events)
        self.last_self = None
        self.sent = self.dropped = self.errors = self.ended = 0
        self._reported = set()
        self.sock, self.addr, self.enabled = None, None, False
        try:
            ip = socket.gethostbyname(host)                                  # once: sendto(hostname) looks it up every call
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)  # a subnet broadcast URL (iTAK: :4242)
            if socket.inet_aton(ip)[0] in range(224, 240):                   # multicast
                self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
                if iface:
                    self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(iface))
            self.sock.setblocking(False)                                     # a full buffer drops, never waits
            self.addr, self.enabled = (ip, port), True
        except OSError as e:
            print(f"CoT: cannot set up {url}{f' on interface {iface}' if iface else ''} ({e}); CoT output is off")

    def uid(self, track_id):
        return f"cfc-drone-{self.session}-{track_id}"

    def _send(self, data):
        if not self.enabled:
            return False
        try:
            self.sock.sendto(data, self.addr)
            self.sent += 1
            return True
        except OSError as e:                                                 # BlockingIOError included
            self.errors += 1
            kind = getattr(e, "errno", None) or type(e).__name__
            if kind not in self._reported:
                self._reported.add(kind)
                print(f"CoT: send to {self.url} failed ({e}); continuing without it")
            return False

    def tick(self):
        """The camera's own sensor event: at the first call and every self_every_s after."""
        now = self.clock()
        if self.last_self is None or now - self.last_self >= self.self_every_s:
            self.last_self = now
            try:
                return self._send(sensor_event(self.sensor_uid, "CFC-CAM", self.site))
            except Exception as e:                                           # never into the detection loop
                self.errors += 1
                print(f"CoT: sensor event failed ({e})")
        return False

    def track(self, track_id, cx, cy, width_px, score=None):
        """One drone track's position, unless this track sent less than min_interval_s ago. True if sent.
        width_px: the box width (the drone's prop-to-prop extent, matching drone_size_m)."""
        try:
            uid, now = self.uid(track_id), self.clock()
            if uid in self.last_sent and now - self.last_sent[uid] < self.min_interval_s:
                self.dropped += 1
                return False
            est = estimate(self.site, cx, cy, width_px)
            self.last_sent[uid], self.last_est[uid] = now, (track_id, est)
            return self._send(drone_event(uid, f"UAS-{track_id}", est, score, self.sensor_uid))
        except Exception as e:
            self.errors += 1
            print(f"CoT: track event failed ({e})")
            return False

    def end_lost(self, live_ids):
        """For each track sent before and no longer in live_ids: a stale-now event, then a delete (iTAK keeps stale icons)."""
        try:
            live = {self.uid(i) for i in live_ids}
            for uid in [u for u in self.last_est if u not in live]:
                track_id, est = self.last_est.pop(uid)
                self.last_sent.pop(uid, None)
                stale = self._send(drone_event(uid, f"UAS-{track_id}", est, None, self.sensor_uid, stale_s=0))
                if self._send(delete_event(uid, DRONE_TYPE)) or stale:
                    self.ended += 1
        except Exception as e:
            self.errors += 1
            print(f"CoT: end event failed ({e})")

    def close(self):
        self.end_lost(())
        try:
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------- checks
def _parse(data):
    ev = ET.fromstring(data)
    assert ev.tag == "event" and ev.get("version") == "2.0", ev.attrib
    for a in ("uid", "type", "how", "time", "start", "stale"):
        assert ev.get(a), f"event missing {a}"
    pt = ev.find("point")
    for a in ("lat", "lon", "hae", "ce", "le"):
        assert pt is not None and pt.get(a) is not None, f"point missing {a}"
    ts = [datetime.strptime(ev.get(a), "%Y-%m-%dT%H:%M:%S.%fZ") for a in ("time", "start", "stale")]
    assert ts[0] <= ts[1] <= ts[2], ts                                       # stale == start: an end event
    assert ev.find("detail/contact").get("callsign")
    return ev


def _ray(site, cx, cy, tilt_deg):
    """Reference for ray_angles: the camera-frame ray as a vector, rotated by the tilt with a rotation matrix."""
    x, y, f = (cx - site.width / 2) * site.pitch_mm, (site.height / 2 - cy) * site.pitch_mm, site.focal_mm
    t = math.radians(tilt_deg)
    east, north, up = x, f * math.cos(t) - y * math.sin(t), f * math.sin(t) + y * math.cos(t)   # heading 0
    return math.degrees(math.atan2(east, north)), math.degrees(math.asin(up / math.sqrt(east**2 + north**2 + up**2)))


def check():
    site = CameraSite(lat=45.0, lon=-75.0, alt_m=100.0, heading_deg=90.0)
    px = site.pitch_mm / site.focal_mm
    side10 = site.drone_size_m / (10.0 * px)                                # the width that reads as 10 m
    # 10 m due east: on the optical axis (pixel centre), heading 90
    est = estimate(site, site.width / 2, site.height / 2, side10)
    d, b = distance_bearing(site.lat, site.lon, est["lat"], est["lon"])
    assert abs(d - 10) < 0.01 and abs(b - 90) < 0.01, (d, b)
    assert est["lon"] > site.lon and abs(est["lat"] - site.lat) < 1e-6 and abs(est["hae"] - 100) < 1e-6
    assert est["ce"] == 10.0 and est["le"] == 10.0                          # 100% of 10 m
    # ray angles: the image corner at tilt 0 (x 4.8 mm, y 3.6 mm, f 8 mm) is 21.1 deg up, not atan(3.6/8) = 24.2
    az0, el0 = ray_angles(site, site.width, 0)
    assert abs(el0 - math.degrees(math.atan2(3.6, math.hypot(8, 4.8)))) < 1e-9 and abs(el0 - 21.1) < 0.01, el0
    assert abs(az0 - math.degrees(math.atan2(4.8, 8))) < 1e-9
    for tilt in (0.0, 10.0, 35.0, -20.0):                                  # against an independent rotation
        for cx, cy in ((640, 0), (0, 480), (320, 240), (600, 40), (17, 300)):
            a, e = ray_angles(site, cx, cy, tilt)
            ra, re = _ray(site, cx, cy, tilt)
            assert abs(a - ra) < 1e-9 and abs(e - re) < 1e-9, (tilt, cx, cy, a, ra, e, re)
    assert abs(ray_angles(site, 320, 240, 25.0)[1] - 25) < 1e-9                # the optical axis is at the tilt
    # off axis with tilt: bearing and ground distance follow the rotated ray
    site2 = CameraSite(lat=45.0, lon=-75.0, alt_m=100.0, heading_deg=350.0, tilt_deg=10.0)
    est2 = estimate(site2, site2.width - 1, 40, site2.drone_size_m / (2 * px) / 100)  # 200 m
    d2, b2 = distance_bearing(site2.lat, site2.lon, est2["lat"], est2["lon"])
    az_t, el_t = _ray(site2, site2.width - 1, 40, 10.0)
    assert abs(est2["range_m"] - 200) < 0.01 and abs(est2["ce"] - 200) < 0.01
    assert abs(b2 - (350 + az_t) % 360) < 0.01 and abs(d2 - 200 * math.cos(math.radians(el_t))) < 0.05, (b2, d2)
    assert abs(est2["hae"] - (100 + 200 * math.sin(math.radians(el_t)))) < 1e-6
    # unknown camera altitude: hae and le are CoT's unknown for the drone and the camera
    site3 = CameraSite(lat=45.0, lon=-75.0, heading_deg=0.0)
    est3 = estimate(site3, 320, 100, side10)
    assert not site3.alt_known and est3["hae"] == est3["le"] == UNKNOWN
    pt3 = _parse(sensor_event("cfc-camera-s", "CFC-CAM", site3)).find("point")
    assert float(pt3.get("hae")) == float(pt3.get("le")) == UNKNOWN
    # clamps
    big = CameraSite(lat=45.0, lon=-75.0, drone_size_m=10.0)                # 10 m at 1 px is 5.3 km
    assert estimate(site, 320, 240, 1e6)["range_m"] == RANGE_MIN_M and estimate(big, 320, 240, 1)["range_m"] == RANGE_MAX_M
    # destination round trip at 1 km
    lat, lon = destination(45, -75, 247, 1000)
    d3, b3 = distance_bearing(45, -75, lat, lon)
    assert abs(d3 - 1000) < 0.01 and abs(b3 - 247) < 0.01
    # XML
    ev = _parse(drone_event("cfc-drone-s-1", "UAS-1", est, 2.5, "cfc-camera-s"))
    assert ev.get("type") == DRONE_TYPE and ev.get("how") == DRONE_HOW and float(ev.find("point").get("ce")) >= 5
    assert "bearing-only, range estimated from apparent size" in ev.find("detail/remarks").text
    assert ev.find("detail/track") is None, "no course/speed from noisy size-based positions"
    assert ev.find("detail/link").get("uid") == "cfc-camera-s" and ev.find("detail/link").get("relation") == "p-p"
    sev = _parse(sensor_event("cfc-camera-s", "CFC-CAM", site))
    sen = sev.find("detail/sensor")
    assert sev.get("type") == SENSOR_TYPE and sev.get("how") == SENSOR_HOW and sev.find("detail/track") is None
    assert float(sen.get("azimuth")) == 90.0 and abs(float(sen.get("fov")) - 61.9) < 0.05 and abs(float(sen.get("vfov")) - 48.5) < 0.05
    # sender: stable uid, rate limit, loopback receive, end events
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    clock = [0.0]
    tx = CotSender(f"udp://localhost:{rx.getsockname()[1]}", site, "test", clock=lambda: clock[0])
    assert tx.addr[0] == "127.0.0.1" and tx.sock.gettimeout() == 0.0, "resolved once, non-blocking"
    assert tx.uid(7) == tx.uid(7) == "cfc-drone-test-7" and tx.uid(7) != tx.uid(8)
    assert tx.tick() and not tx.tick()                                       # sensor event once per 10 s
    assert tx.track(7, 320, 240, side10, 3.0)
    clock[0] = 0.25
    assert not tx.track(7, 330, 240, side10, 3.0), "rate limit: 0.25 s after the last"
    assert tx.track(8, 100, 240, side10, 3.0), "the limit is per track"
    clock[0] = 0.6
    assert tx.track(7, 330, 240, side10, 3.0)
    tx.end_lost([7])                                                         # track 8 is gone: stale-now, then delete
    assert set(tx.last_est) == {tx.uid(7)} and set(tx.last_sent) == {tx.uid(7)}, "lost tracks pruned"
    assert tx.ended == 1, "one track ended, counted once"
    got = [_parse(rx.recvfrom(65536)[0]) for _ in range(5)]
    assert [g.get("uid") for g in got] == ["cfc-camera-test", "cfc-drone-test-7", "cfc-drone-test-8", "cfc-drone-test-7",
                                           "cfc-drone-test-8"]
    assert got[4].get("stale") == got[4].get("start") and got[3].get("stale") > got[3].get("start")
    dele = ET.fromstring(rx.recvfrom(65536)[0])                              # the delete for track 8
    assert dele.get("type") == DELETE_TYPE and dele.get("uid") != "cfc-drone-test-8" and dele.find("point") is not None
    assert dele.find("detail/link").attrib == {"uid": "cfc-drone-test-8", "relation": "none", "type": DRONE_TYPE}
    assert dele.find("detail/__forcedelete") is not None
    got.append(dele)
    rx.close()
    # never raises: a bad socket is logged, not raised, and counted
    tx.sock.close()
    print("(the next line, a failed send, is expected)")
    assert not tx.track(9, 320, 240, 10, 1.0) and tx.errors == 1
    tx.site = None                                                           # a sensor event that raises
    tx.last_self = -100.0
    print("(the next line, a failed sensor event, is expected)")
    assert not tx.tick() and tx.errors == 2, "tick counts its errors"
    # an unresolvable host: one message at construction, then the sender is off and never looks it up again
    print("(the next line, an unresolvable host, is expected)")
    off = CotSender("udp://tak-server-does-not-exist.invalid:6969", site, "test")
    assert not off.enabled and not off.tick() and not off.track(1, 320, 240, 10) and off.errors == 0
    off.close()
    print(f"src.cot check passed: 10 m east -> {d:.3f} m at {b:.3f} deg; corner elevation {el0:.2f} deg; 200 m case "
          f"bearing {b2:.2f} deg, ground {d2:.1f} m, ce {est2['ce']:.0f} m; loopback received {len(got)} events "
          f"(1 end event and its delete), rate limit and uids OK")
    print(drone_event("cfc-drone-test-7", "UAS-7", est, 3.0, "cfc-camera-test").decode())
    print(sensor_event("cfc-camera-test", "CFC-CAM", site).decode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="offline checks and a loopback send/receive")
    if ap.parse_args().check:
        check()
    else:
        ap.print_help()
