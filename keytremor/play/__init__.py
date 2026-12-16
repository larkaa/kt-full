"""`keytremor play`: a browser game where the laptop's motion sensor guesses what you type.

Runs a small web server on 127.0.0.1 and opens the game in your browser. Three steps:

1. Calibrate: type the sentences on screen (about 3 minutes). The browser reports each key and
   its time; the motion sensor records the vibrations. Saved as a normal session under data/.
2. Train: a residual CNN learns your keystrokes (accelerometer + gyroscope).
3. Play: type anything. Each key's letter is guessed from the vibration window alone.

Honesty rule: in the default mode the browser tells the game WHEN a key went down (so the
display lines up), and the sensor alone decides WHICH key it was. --sensor-only also finds the
keystrokes from the vibrations, which is harder and misses some keys.

    keytremor play [--port 8765] [--no-browser] [--sensor-only] [--retrain] [--sudo]
"""

from keytremor.play.server import add_args, main  # noqa: F401
