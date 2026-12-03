"""Explicit terminal-driven mock task execution. This module has no robot I/O."""
import json

from .command_schema import Intent, ObjectSelection, ValidationStatus
from .stop_detector import OperationState


class MockWorkflow:
    def __init__(self):
        self.active = None
        self.selection = None
        self.returning = None

    @staticmethod
    def _emit(event, command):
        print("[MOCK TASK] " + json.dumps({
            "event": event, "command_id": command.command_id, "intent": command.intent.value,
        }))

    def start(self, command, operation, latched):
        if command.validation_status != ValidationStatus.READY or command.intent not in {
            Intent.SET_TABLE, Intent.POUR, Intent.CLEAR_TABLE, Intent.SELECT_OBJECT,
            Intent.MOVE_OBJECT, Intent.FETCH_TISSUE, Intent.WIPE_TABLE,
        }:
            return None
        if latched or self.active is not None or self.returning or operation != OperationState.IDLE.value:
            self._emit("BUSY", command)
            return None
        self.active = command
        self._emit("STARTED", command)
        print("[MOCK TASK] Finish in the terminal with complete or fail before the next task.")
        return (OperationState.POURING.value if command.intent == Intent.POUR
                else OperationState.MOVING.value)

    def progress(self):
        if self.active is not None:
            self._emit("IN_PROGRESS", self.active)

    def begin_return(self, *, pour_only):
        if pour_only:
            if self.returning or self.active is None or self.active.intent != Intent.POUR:
                return False
            self._emit("POUR_UPRIGHT", self.active)
            self.returning = "CONTAINER"
        else:
            self.finish("INTERRUPTED")
            self.selection = None
            self.returning = "HOME"
        return True

    def complete_return(self):
        print(f"[MOCK RETURN] ARRIVED_{self.returning}")
        if self.returning == "CONTAINER":
            self.finish("POUR_ENDED_EARLY")
        self.returning = None

    def finish(self, event):
        if self.active is None:
            return False
        command, self.active = self.active, None
        if event == "COMPLETED" and command.intent == Intent.SELECT_OBJECT:
            self.selection = ObjectSelection(command.object_id, "mock_completed_voice_selection",
                                             command.command_id)
        if event == "COMPLETED" and command.intent == Intent.CLEAR_TABLE:
            self.selection = None
        self._emit(event, command)
        return True
