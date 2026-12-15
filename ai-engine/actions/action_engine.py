import subprocess
import time


# Fist may only be pointed at one of these actions.
CONFIGURABLE_ACTIONS = {
    "mute_toggle",
    "next_slide",
    "media_play_pause",
    "stop_interaction",
}

DEFAULT_FIST_ACTION = "mute_toggle"


class PynputExecutor:
    """Press one allow-listed key. Nothing else reaches the operating system."""

    _KEYS = {
        "right": "right",
        "media_play_pause": "media_play_pause",
        "media_volume_mute": "media_volume_mute",
    }

    def press(self, key_name):
        if key_name not in self._KEYS:
            raise ValueError(f"Refused unsafe key: {key_name}")

        from pynput.keyboard import Controller, Key

        key = getattr(Key, self._KEYS[key_name])
        keyboard = Controller()
        keyboard.press(key)
        keyboard.release(key)


class ActionEngine:
    """Map a stable gesture to one safe computer action."""

    def __init__(
        self,
        executor=None,
        fist_action=DEFAULT_FIST_ACTION,
        cooldown_seconds=2.0,
        clock=None,
    ):
        self.executor = executor if executor is not None else PynputExecutor()
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock or time.time
        self._last_fire = {}
        self._listener = None

        self.controls_enabled = False
        self.air_mouse_mode = False
        self.interaction_paused = False
        self.last_action_message = "Controls are off. Press C to enable."

        self.set_fist_action(fist_action)
        self._actions = {
            "stop_interaction": {
                "enabled": True,
                "run": self._stop_interaction,
            },
            "mute_toggle": {
                "enabled": True,
                "run": self._mute,
            },
            "unmute": {
                "enabled": True,
                "run": self._unmute,
            },
            "next_slide": {
                "enabled": True,
                "run": self._next_slide,
            },
            "media_play_pause": {
                "enabled": True,
                "run": self._play_pause,
            },
            "enter_air_mouse": {
                "enabled": True,
                "run": self._enter_air_mouse,
            },
            # Pinch detection is not built yet, so the click stays off.
            "mouse_click": {
                "enabled": False,
                "run": self._mouse_click,
            },
        }

    def set_fist_action(self, action_name):
        if action_name not in CONFIGURABLE_ACTIONS:
            raise ValueError(
                f"Fist cannot run '{action_name}'. "
                f"Choose one of: {sorted(CONFIGURABLE_ACTIONS)}"
            )
        self.fist_action = action_name
        self.mapping = {
            "OPEN_PALM": "unmute",
            "OPEN PALM": "unmute",
            "FIST": self.fist_action,
            "PEACE": "next_slide",
            "PEACE SIGN": "next_slide",
            "THUMBS_UP": "media_play_pause",
            "THUMBS UP": "media_play_pause",
            "INDEX_FINGER": "enter_air_mouse",
            "PINCH": "mouse_click",
        }

    def toggle_controls(self):
        self.controls_enabled = not self.controls_enabled
        if not self.controls_enabled:
            self.air_mouse_mode = False
        self.last_action_message = (
            "Controls on"
            if self.controls_enabled
            else "Controls off"
        )
        return self.controls_enabled

    def emergency_stop(self):
        self.controls_enabled = False
        self.air_mouse_mode = False
        self.interaction_paused = True
        self.last_action_message = "Emergency stop. Controls are off."

    def start_emergency_listener(self):
        """Escape disables controls even when another app is in front."""
        try:
            from pynput import keyboard
        except ImportError:
            self.last_action_message = "Emergency key unavailable."
            return

        def on_press(key):
            if key == keyboard.Key.esc:
                self.emergency_stop()

        try:
            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.start()
        except Exception as exc:
            self._listener = None
            self.last_action_message = f"Emergency key unavailable: {exc}"

    def stop_emergency_listener(self):
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def execute(self, gesture_name):
        if not self.controls_enabled:
            return "CONTROLS OFF"

        action_name = self.mapping.get(gesture_name)
        if action_name is None:
            return "NO MAPPING"

        action = self._actions.get(action_name)
        if action is None or not action["enabled"]:
            self.last_action_message = f"{action_name} is not active yet"
            return "INACTIVE"

        now = self._clock()
        last = self._last_fire.get(action_name, 0)
        quick = action_name in {"mute_toggle", "unmute"}
        if not quick and now - last < self.cooldown_seconds:
            return "COOLDOWN ACTIVE"

        try:
            message = action["run"]()
        except Exception as exc:
            self.last_action_message = f"Action failed: {exc}"
            return "ACTION FAILED"

        self._last_fire[action_name] = now
        self.last_action_message = message
        return "ACTION TRIGGERED"

    def _stop_interaction(self):
        self.air_mouse_mode = False
        self.interaction_paused = True
        return "Interaction stopped"

    def _set_muted(self, muted):
        value = "true" if muted else "false"
        subprocess.run(
            ["osascript", "-e", f"set volume output muted {value}"],
            capture_output=True,
            text=True,
            check=True,
        )

    def _mute(self):
        self._set_muted(True)
        return "Muted"

    def _unmute(self):
        self._set_muted(False)
        return "Sound on"

    def _next_slide(self):
        self.executor.press("right")
        return "Next slide"

    def _play_pause(self):
        self.executor.press("media_play_pause")
        return "Play/pause media"

    def _enter_air_mouse(self):
        self.interaction_paused = False
        self.air_mouse_mode = True
        return "Air mouse armed. Cursor movement is not active yet."

    def _mouse_click(self):
        raise RuntimeError("Mouse click is not active yet")
