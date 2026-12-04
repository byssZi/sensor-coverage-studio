"""Application state: the scene, undo/redo history, evaluation requests and the current selection."""
from __future__ import annotations

import copy
import threading
import time

from PySide6 import QtCore

from .evaluate import evaluate
from .model import Scene, new_id


class EvalWorker(QtCore.QThread):
    """Evaluates the most recent request only, outside the GUI thread."""

    result = QtCore.Signal(object, int, bool)  # EvalResult (or Exception), token, preview

    def __init__(self):
        super().__init__()
        self._cond = threading.Condition()
        self._pending = None
        self._stop = False

    def submit(self, scene: Scene, res: float, token: int, preview: bool):
        with self._cond:
            self._pending = (copy.deepcopy(scene), res, token, preview)
            self._cond.notify_all()

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self.wait(5000)

    def run(self):
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                scene, res, token, preview = self._pending
                self._pending = None
            try:
                outcome = evaluate(scene, res)
            except Exception as exc:  # keep the window alive and show the problem in the status bar
                outcome = exc
            self.result.emit(outcome, token, preview)


class Controller(QtCore.QObject):
    """Owns the scene. Panels and the 3D view never modify it without going through begin_edit()/touch()."""

    sceneChanged = QtCore.Signal(bool, str, str)  # structural, kind ('sensor'|'obstacle'|'vehicle'|'analysis'), id
    selectionChanged = QtCore.Signal(str, str)
    resultReady = QtCore.Signal(object, bool)  # EvalResult, preview
    historyChanged = QtCore.Signal()
    statusMessage = QtCore.Signal(str, int)

    UNDO_LIMIT = 100
    COALESCE_S = 1.2

    def __init__(self, scene: Scene, parent=None):
        super().__init__(parent)
        self.scene = scene
        self.selection = (None, None)
        self.last_result = None
        self._undo: list = []
        self._redo: list = []
        self._coalesce_key = None
        self._coalesce_time = 0.0
        self._token = 0
        self._received_token = 0  # token of the last result that reached the GUI
        self._pending_preview = False
        self._worker = EvalWorker()
        self._worker.result.connect(self._on_result)
        self._worker.start()
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._dispatch)

    # ------------------------------------------------------------------ editing
    def begin_edit(self, key: str, coalesce: bool = False):
        """Remember the current state so the change that follows can be undone."""
        now = time.perf_counter()
        if coalesce and key == self._coalesce_key and now - self._coalesce_time < self.COALESCE_S:
            self._coalesce_time = now
            return
        self._undo.append(self.scene.to_dict())
        del self._undo[:-self.UNDO_LIMIT]
        self._redo.clear()
        self._coalesce_key, self._coalesce_time = key, now
        self.historyChanged.emit()

    def touch(self, structural: bool = False, kind: str = "", obj_id: str = ""):
        """The scene changed: notify the view and panels, then schedule an evaluation."""
        self.sceneChanged.emit(structural, kind, obj_id)
        self.schedule(preview=not structural)

    def schedule(self, preview: bool = False):
        self._pending_preview = self._pending_preview and preview
        self._timer.start(30 if preview else 80)

    def _dispatch(self):
        preview = self._pending_preview
        self._pending_preview = False
        self._token += 1
        res = self.scene.analysis.preview_res if preview else self.scene.analysis.grid_res
        self._worker.submit(self.scene, res, self._token, preview)

    def _on_result(self, result, token, preview):
        self._received_token = token
        if isinstance(result, Exception):
            self.statusMessage.emit(f"计算失败: {result}", 10000)
            return
        self.last_result = result
        self.resultReady.emit(result, preview)

    def busy(self) -> bool:
        """True while an evaluation is scheduled, running, or still on its way to the GUI."""
        return self._timer.isActive() or self._received_token < self._token

    def evaluate_now(self):
        return evaluate(self.scene)

    def undo(self):
        return self._restore(self._undo, self._redo)

    def redo(self):
        return self._restore(self._redo, self._undo)

    def can_undo(self):
        return bool(self._undo)

    def can_redo(self):
        return bool(self._redo)

    def _restore(self, source, sink):
        if not source:
            return False
        sink.append(self.scene.to_dict())
        state = source.pop()
        self.scene.__dict__.update(Scene.from_dict(state).__dict__)
        self._coalesce_key = None
        if self.selection[0] and self.scene.find(*self.selection) is None:
            self.set_selection(None, None)
        self.sceneChanged.emit(True, "", "")
        self.historyChanged.emit()
        self.schedule()
        return True

    # ------------------------------------------------------------------ objects
    def set_selection(self, kind, obj_id):
        self.selection = (kind or None, obj_id or None)
        self.selectionChanged.emit(kind or "", obj_id or "")

    def add_sensor(self, sensor):
        self.begin_edit(f"add:{sensor.id}")
        self.scene.sensors.append(sensor)
        self.set_selection("sensor", sensor.id)
        self.touch(structural=True)

    def add_obstacle(self, obstacle):
        self.begin_edit(f"add:{obstacle.id}")
        self.scene.obstacles.append(obstacle)
        self.set_selection("obstacle", obstacle.id)
        self.touch(structural=True)

    def delete_object(self, kind, obj_id):
        if self.scene.find(kind, obj_id) is None:
            return
        self.begin_edit(f"delete:{kind}:{obj_id}")
        attr = "sensors" if kind == "sensor" else "obstacles"
        setattr(self.scene, attr, [o for o in getattr(self.scene, attr) if o.id != obj_id])
        if self.selection == (kind, obj_id):
            self.set_selection(None, None)
        self.touch(structural=True)

    def duplicate_sensor(self, sensor_id):
        source = self.scene.find("sensor", sensor_id)
        if source is None:
            return
        clone = copy.deepcopy(source)
        clone.id = new_id("s")
        clone.name = f"{source.name} 副本"
        clone.pose.x += 0.2
        self.add_sensor(clone)

    def load(self, scene: Scene):
        self.scene.__dict__.update(scene.__dict__)
        self._undo.clear()
        self._redo.clear()
        self._coalesce_key = None
        self.last_result = None
        self.set_selection(None, None)
        self.sceneChanged.emit(True, "", "")
        self.historyChanged.emit()
        self.schedule()

    def shutdown(self):
        self._timer.stop()
        self._worker.stop()
