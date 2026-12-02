"""The event camera through OpenEB (Metavision SDK): open it and iterate its events. Shared by src/live_demo.py and
src/focus_check.py. Tested with a SilkyEvCam Gen3.1 (640x480) on OpenEB 5.2."""

import time


def open_camera(biases=None):
    """First camera found -> (device, width, height). biases {name: value} are set before streaming starts."""
    from metavision_core.event_io.raw_reader import initiate_device
    device = initiate_device("")
    if biases:
        set_biases(device, biases)
    geometry = device.get_i_geometry()
    return device, geometry.get_width(), geometry.get_height()


def set_biases(device, biases):
    """Set each bias and read it back; an unknown name or a refused value raises, so a run never starts on settings
    other than the ones asked for. On the SilkyEvCam Gen3.1 the defaults are bias_diff 299, bias_diff_on 384,
    bias_diff_off 221: the ON threshold grows with bias_diff_on - bias_diff and the OFF threshold with bias_diff -
    bias_diff_off, so moving both towards bias_diff makes the sensor more sensitive (more events, more noise)."""
    ll = device.get_i_ll_biases()
    if ll is None:
        raise RuntimeError("this camera exposes no bias control")
    known = ll.get_all_biases()
    for name, value in biases.items():
        if name not in known:
            raise ValueError(f"unknown bias {name}; this camera has {sorted(known)}")
        ll.set(name, int(value))
        if ll.get(name) != int(value):
            raise RuntimeError(f"{name}: asked for {value}, camera reports {ll.get(name)}")


def read_biases(device):
    """{name: value} as the camera reports them now, or {} if it has no bias control."""
    ll = device.get_i_ll_biases()
    return dict(ll.get_all_biases()) if ll is not None else {}


def parse_biases(items):
    """['bias_diff_on=360', ...] -> {'bias_diff_on': 360}."""
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not value.strip().lstrip("-").isdigit():
            raise ValueError(f"--bias wants NAME=INTEGER, got {item!r}")
        out[name.strip()] = int(value)
    return out


class IdlePoll:
    """The camera's HAL event stream, except poll_buffer() sleeps until a buffer is waiting. OpenEB's reader asks for
    the next buffer in a loop without pausing, and its bindings never release the GIL, so on the reader thread it held
    the GIL nearly all the time and starved the main loop: with a still scene each window took 2 s instead of 20 ms."""

    def __init__(self, stream):
        self.stream = stream

    def poll_buffer(self):
        while (status := self.stream.poll_buffer()) == 0:              # 0: no buffer yet; 1: one waiting; -1: stopped
            time.sleep(0.001)
        return status

    def __getattr__(self, name):
        return getattr(self.stream, name)


def device_events(device, delta_t):
    """EventsIterator over an opened camera, delta_t us of events at a time, sleeping while no data is waiting."""
    from metavision_core.event_io import EventsIterator
    it = EventsIterator.from_device(device, delta_t=delta_t)
    it.reader.i_events_stream = IdlePoll(it.reader.i_events_stream)
    return it
