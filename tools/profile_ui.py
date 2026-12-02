"""Profile the interactive operations of the main window: wall time, number of renders, render time.

Run inside WSL:  .venv/bin/python tools/profile_ui.py     (a window appears for a few seconds)
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6 import QtWidgets  # noqa: E402

from app import render as R  # noqa: E402
from app.evaluate import compute_metrics  # noqa: E402
from app.model import default_scene  # noqa: E402
from app.ui import MainWindow  # noqa: E402

app = QtWidgets.QApplication(sys.argv)
t0 = time.perf_counter()
window = MainWindow(default_scene())
window.resize(1680, 980)
window.show()


def spin(ms):
    end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.002)


spin(1200)
print(f"start-up until first result: {1000 * (time.perf_counter() - t0):.0f} ms (result ready: {window.last_result is not None})")

stats = {"n": 0, "t": 0.0}
orig_render = window.view.render


def counted_render(*args, **kwargs):
    t = time.perf_counter()
    try:
        return orig_render(*args, **kwargs)
    finally:
        stats["n"] += 1
        stats["t"] += time.perf_counter() - t


window.view.render = counted_render


def timed(label, fn):
    """Wall time of the call plus the coalesced render(s) it triggers (event loop runs for a moment)."""
    stats.update(n=0, t=0.0)
    t = time.perf_counter()
    fn()
    app.processEvents()
    call = time.perf_counter() - t
    spin(200)
    print(f"{label:<44} total {1000 * call:7.1f} ms | renders {stats['n']:3d} | render time {1000 * stats['t']:7.1f} ms")


scene = window.controller.scene
ids = [s.id for s in scene.sensors]
view = window.view

timed("one frame, everything visible", lambda: view.render())
window.act_fov.setChecked(False)
timed("one frame, FoV volumes hidden", lambda: view.render())
window.act_fov.setChecked(True)
timed("set_selection sensor0 -> sensor3", lambda: window.controller.set_selection("sensor", ids[3]))
timed("set_selection sensor3 -> sensor0", lambda: window.controller.set_selection("sensor", ids[0]))
result = window.last_result
metrics = compute_metrics(result, scene)
timed("metrics_panel.show_metrics (final)", lambda: window.metrics_panel.show_metrics(metrics, False))
timed("view.set_result (same grid, in place)", lambda: view.set_result(result))
timed("props.rebuild (vehicle, nothing selected)", lambda: window.props.rebuild(scene, (None, None)))
timed("view.sync_scene() (nothing changed)", lambda: view.sync_scene())


def add_sensor():
    window.add_sensor(7)


def undo():
    window.controller.undo()


def redo():
    window.controller.redo()


def toggle_last():
    sensor = scene.sensors[-1]
    window.set_object_enabled("sensor", sensor.id, not sensor.enabled)


timed("add sensor", add_sensor)
timed("undo", undo)
timed("redo", redo)
timed("undo again", undo)
timed("enable/disable last sensor", toggle_last)
timed("switch coverage mode", lambda: window.set_coverage_mode("types"))
window.set_coverage_mode("redundancy")

sensor = scene.sensors[0]
window.controller.set_selection("sensor", sensor.id)
app.processEvents()
x, y, _ = view._to_display(R.handle_position(scene, "sensor", sensor.id))
x, y = int(x), int(y)
keys = view.iren.interactor
keys.SetEventPosition(x, y)
keys.InvokeEvent("LeftButtonPressEvent")


def drag_step():
    keys.SetEventPosition(x + 20, y + 10)
    keys.InvokeEvent("MouseMoveEvent")


timed("drag: one mouse-move event", drag_step)
keys.InvokeEvent("LeftButtonReleaseEvent")
spin(300)
timed("drag finished: final result arrives", lambda: None)
timed("camera orbit: one mouse-move event", lambda: (keys.SetEventPosition(400, 400), keys.InvokeEvent("MouseMoveEvent")))
print(f"actors in view: {len(view._actors)}")
view.shutdown()
window.controller.shutdown()
