# Jutsu Cam

Show a V sign to your webcam and vanish in a cloud of smoke, leaving a wooden log behind. Snap your fingers and crumble to dust, or burst into a flock of crows. Repeat the gesture to come back. Works in Zoom and any other app that can use the OBS Virtual Camera.

```
webcam → jutsu-cam → OBS Virtual Camera → Zoom
```

![V sign: smoke, then a log](docs/log.png)

![Snap: crumbling to dust](docs/snap.png)

![Two fingers raised together: a flock of crows](docs/crows.png)

![Both hands up: absolute cinema](docs/cinema.png)

Everything runs on your Mac. Nothing is recorded or uploaded.

## One-time setup

1. Install [uv](https://docs.astral.sh/uv/) and [OBS](https://obsproject.com) 30 or later. Open OBS once, press **Start Virtual Camera**, approve the camera extension, then stop it and quit OBS.
2. Run the check from Terminal.app and allow camera access when macOS asks:

   ```bash
   uv run jutsu-cam --check
   ```

3. Click the green camera icon in the menu bar while the camera is on, and turn off:
   - **Reactions** gestures: macOS answers a V sign with balloons.
   - **Center Stage**, **Portrait** and **Studio Light**: they change the picture, so the remembered room no longer matches.
4. In Zoom's video settings, choose **OBS Virtual Camera**, turn off virtual background and blur, and turn on HD.

## Every call

```bash
uv run jutsu-cam
```

Stay where you are. After about two seconds the terminal says `ready`, and the gestures work.

The app needs a picture of the room without you in it, so it takes what it can see and fills in the part behind you. A plain wall comes out right; a bookshelf looks smudged. Whenever you move, it replaces the guess with the real thing, and the terminal says how much is still guessed. To finish the picture before a call, lean to each side or step away for a moment.

| Key | Action |
|---|---|
| `1` to `5` | Trigger an effect without its gesture; the terminal lists which is which |
| `v` | Same as `1` |
| `r` | Forget the room and look again, if the picture behind you came out wrong (not with `--background`) |
| `q` | Quit |

Useful flags: `--preview` shows a mirrored window, `--camera brio` picks another webcam by name, `--size 1280x720` lowers the resolution, and `--debug` prints frame times and gesture readings. `--help` lists the rest.

### Using your own picture instead

```bash
uv run jutsu-cam --background ~/Pictures/beach.jpg
```

While you are hidden, people see this picture instead of the room. It works from the first second, with nothing to learn. JPEG, PNG, HEIC (iPhone photos) and most other picture formats work. The picture is trimmed to fill the frame.

- **A photo of your empty room**, taken with this webcam from the same spot, hides you without a visible change. Its brightness is matched to the room each time you vanish.
- **Any other picture** is a change of scene: the room turns into it as you vanish, and turns back when you return.

## Effects

| `--effect` | Gesture | What happens |
|---|---|---|
| `log` | V sign | Substitution jutsu: smoke, then a log drops where you were |
| `smoke` | V sign | Smoke, then an empty room |
| `snap` | Finger snap | Thanos snap: a flash, then you crumble to dust while still moving |
| `crows` | Index and middle finger raised, pressed together | You turn black and scatter into a flock of crows, face last |
| `cinema` | Both open palms up, one on each side | Black and white, film bars and the caption ABSOLUTE CINEMA; ends by itself after 5.5 seconds |

All are on by default, and `log` gets the V sign. To pick, repeat the flag: `--effect smoke --effect snap`. While you are hidden, only the gesture that hid you brings you back.

The V sign and the crows sign differ only in the gap between the two fingers, so spread them clearly for one and close them for the other.

### Snapping so the camera sees it

Hold your hand up at chest height or higher, with the thumb and middle finger visible and pressed together for a moment. Then snap, and leave the hand there briefly. The app compares your hand before and after, because the snap itself is too fast for a webcam. Sound is not used.

If it misses, run with `--debug`. It prints what it saw, such as `released: apart 0.72 (needs 0.55), curled 0.15 (needs 0.25)`. Those limits are at the top of the `Snap` class in `gestures.py`.

## Good to know

- OBS must not be running its own virtual camera at the same time.
- While you are hidden, people see the remembered room or your picture (with the log), never live video. If you quit while hidden, the camera stops; it does not show you.
- The app follows slow changes in light. If you move the laptop, it notices and starts looking again by itself, but not while you are hidden.
- The `cinema` caption is mirrored in the `--preview` window only. Others read it the right way around.

## Adding an effect

1. Create `src/jutsu_cam/effects/<name>.py` with a subclass of `VanishEffect`. Set `name`, `gesture` and `duration`, and implement `draw()`, which returns the frame for a moment in the transition. `smoke.py` is the example, and `substitution.py` shows how to build on it and leave something behind.
2. Add the class to the tuple in `src/jutsu_cam/effects/__init__.py`.

For an effect that does not hide you, subclass `Effect` directly, as `cinema.py` does. New gestures go in `gestures.py`: a function for a pose you hold, like `is_v_sign`, or a class for a movement, like `Snap`. List them in `GESTURES`. If two effects share a gesture, the first one listed wins; choose with `--effect <name>`.

The log is drawn by `tools/draw_log.py`. To use your own picture, replace `src/jutsu_cam/assets/log.png` with any upright PNG that has a transparent background.

## Development

```bash
uv run pytest
uv run ruff check .
```
