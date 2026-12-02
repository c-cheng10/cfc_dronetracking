"""The event camera through OpenEB (Metavision SDK): open it and iterate its events. Shared by src/live_demo.py and
src/focus_check.py. Tested with a SilkyEvCam Gen3.1 (640x480) on OpenEB 5.2."""

import time


def open_camera():
    """First camera found -> (device, width, height)."""
    from metavision_core.event_io.raw_reader import initiate_device
    device = initiate_device("")
    geometry = device.get_i_geometry()
    return device, geometry.get_width(), geometry.get_height()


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
