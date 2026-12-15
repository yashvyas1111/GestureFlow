import time


class GestureCooldown:

    def __init__(self, cooldown_seconds=2):
        self.cooldown_seconds = cooldown_seconds
        self.last_trigger_time = 0

    def can_trigger(self):

        current_time = time.time()

        if current_time - self.last_trigger_time >= self.cooldown_seconds:
            self.last_trigger_time = current_time
            return True

        return False