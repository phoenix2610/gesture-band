# Gesture Band

Play drums, guitar, piano and violin in the air in front of a webcam, or sing into the microphone. Your hands are tracked with MediaPipe, and every sound is synthesized live, with no sample files.

![Drums, air guitar, piano and violin, played in front of a webcam](docs/demo.gif)

*Drums, air guitar, piano and violin. The full recording is on [my portfolio](https://www.tathyadubey.online/work/gesture).*

## Run

Needs Python 3.12 (MediaPipe has no wheels for 3.14 yet), a webcam, and speakers or headphones.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# MediaPipe's hand model (7.8 MB, Apache 2.0)
mkdir -p models
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

.venv/bin/python main.py
```

Options: `--camera N`, `--width` / `--height`, `--audio-device NAME_OR_INDEX`, and `--blocksize` (default 256; lower means less latency).

## Switching instruments

Snap your fingers: a left-hand snap goes to the next instrument and a right-hand snap goes back. Keys `1`-`5` work too.

A snap is too fast for a webcam to catch in motion, so it is detected as two poses in a row, each held long enough to show up even at a low frame rate:

1. **Ready:** the thumb pressed against the middle fingertip with the middle finger out, and the hand held still for 0.12 s. A green ring shows that the snap is armed.
2. **Snapped:** the middle finger down in the palm, apart from the thumb, within 0.6 s.

Because the hand has to be still to arm, a relaxed thumb brushing the middle finger mid-song never switches instruments. Every distance is divided by the palm length, so it works near the camera or far from it.

## The instruments

**Drums.** Eight pads in two 2x2 clusters, one per hand. A pad plays when a fingertip slides into it, or when the tip strikes down fast and suddenly decelerates over it, the moment a real stick would meet the head. That lets you keep tapping the same pad. The stroke's speed sets the loudness, and an open palm on the hi-hat plays it open. The kit is synthesized: a pitch-swept kick, a tone-plus-noise snare, and TR-808-style cymbals from six detuned square waves.

**Air guitar.** Eight chords on the left (Em, G, C, D, Am, E, A, F), latched by hovering over them so the chord hand can rest. Six strings on the right. Every string a fingertip crosses is plucked at the moment within the frame it was crossed, so a fast swipe is a strum, a slow one is an arpeggio, and an upward swipe plays high to low. Karplus-Strong string synthesis with body resonances, plus overdrive (`o`) and palm mute (`m`).

**Piano.** Two octaves played with four fingers on each hand. A key is pressed by a finger dropping relative to *its own knuckle*, so moving the whole hand to reach other keys never plays anything. Additive synthesis with slightly stretched partials, two detuned strings per note, a two-stage decay and a hammer thump. Sustain pedal on `p`, octave shift on `-` / `=`.

**Violin.** A fingerboard of four strings (G, D, A, E) with 13 positions each, and a bowing area. Moving a hand sideways through the bowing area is the bow: its speed sets the loudness, so a note lasts as long as you keep bowing. The tone is a band-limited sawtooth through violin body resonances, with vibrato. `c` switches to continuous pitch for slides.

**Singing.** Live pitch detection from the microphone with YIN, implemented here with an FFT. A scrolling pitch graph is coloured by how in tune you are, next to a tuner needle. Hover toggles add a synth that follows your voice, autotune, an octave below, and harmonies a third and a fifth above. Use headphones with the synth on.

## How it fits together

| File | What it does |
|---|---|
| `main.py` | Camera loop, HUD, mode switching, keys |
| `hand_tracker.py` | Threaded webcam capture that always processes the newest frame, plus MediaPipe hand landmarks |
| `gestures.py` | The two-pose snap detector |
| `audio_engine.py` | Low-latency stereo mixer on `sounddevice`: constant-power panning, choke groups, soft clipping |
| `drum_synth.py`, `guitar_synth.py`, `piano_synth.py`, `synth_voice.py` | The synthesizers |
| `pitch.py` | YIN pitch detection on the microphone |
| `instruments/` | One class per instrument, all on the same `Instrument` interface |

Sounds are rendered once at startup, so switching instruments is instant. Drop a WAV named after a pad into `sounds/drums/` (for example `snare.wav`) to replace that drum.

Written on Arch Linux. On Linux it asks the webcam driver to hold its frame rate in dim light (through `v4l2-ctl`, if installed) and plays through PipeWire or PulseAudio when available.
