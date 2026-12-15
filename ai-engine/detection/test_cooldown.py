from gesture_cooldown import GestureCooldown
import time

cooldown = GestureCooldown(cooldown_seconds=2)

for i in range(6):

    if cooldown.can_trigger():
        print("Action Triggered!")
    else:
        print("Cooldown Active!")

    time.sleep(1)