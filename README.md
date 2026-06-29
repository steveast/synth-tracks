# synth-tracks

Procedural music generators in pure Python — no samples, no vocals, just
oscillators (sine + saw) rendered straight to a WAV file. Each generator
synthesises a full, several‑minutes‑long instrumental track from scratch:
drums, bass, chords, leads, effects and arrangement are all computed, not
sampled.

Four styles, one shared synthesis engine:

| Script | Style | Default length |
|--------|-------|----------------|
| `trance_gen.py`  | Uplifting / progressive **trance** (Armin van Buuren / Tiësto vibe) | ~10 min |
| `focus_gen.py`   | Warm **lo‑fi / downtempo** for background coding | ~5 min |
| `dub_gen.py`     | Hypnotic **dub techno** with a dynamic, breathing arrangement | ~5 min |
| `ambient_gen.py` | Beatless **ambient / drone** for deep focus | ~5 min |

Low‑level utilities (FFT filter, Schroeder reverb, ping‑pong delay, stereo
mixer, oscillators) live in `trance_gen.py` and are reused by the others.

## Requirements

Python 3 and **numpy** — nothing else.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Every generator writes a stereo 44.1 kHz / 16‑bit WAV and shares the same
core flags: `--minutes` (length, the arrangement scales to fit), `--seed`
(varies the random layers), and `--out` (output path).

```bash
python3 trance_gen.py                       # trance.wav, ~10 min, 138 BPM
python3 focus_gen.py  --minutes 1           # quick lo-fi preview (~10 s render)
python3 dub_gen.py    --minutes 10          # 10-min dub techno, two full arcs
python3 ambient_gen.py --minutes 30 --out deep.wav
```

Play the result with any audio player:

```bash
ffplay -autoexit trance.wav     # or: mpv trance.wav   /   aplay trance.wav
mpv --loop dub.wav              # loop a background track all day
```

### Background radio (`play.sh`)

For "put it on and code for an hour", `play.sh` is an endless radio: it renders
a track, plays it, and pre‑renders the next one (with a fresh seed, so it never
repeats) in the background while the current one plays — no long wait up front,
near‑gapless. Needs `mpv`.

```bash
./play.sh                 # dub, 1 hour, 8-min tracks
./play.sh focus           # warm lo-fi for an hour
./play.sh dub 120 10      # dub, 2 hours, 10-min tracks
# args: ./play.sh [style] [total_minutes] [per_track_minutes]
# style: focus | dub | trance | ambient        Stop with Ctrl-C.
```

Tip: add an alias to your shell rc — `alias music='~/path/to/play.sh'` — then
just run `music dub`.

### trance_gen.py — uplifting trance

Big‑room anthem: four‑on‑the‑floor kick, offbeat rolling bass, the signature
**trance gate** (a sustained supersaw chord chopped by a 16‑step gate),
16th‑note arpeggio with ping‑pong delay, an anthemic supersaw lead, an
emotional breakdown, a build‑up with a riser and snare roll, and a drop
climax — glued with sidechain pumping. Key of A minor, `Am – F – C – G`.

| Flag | Meaning | Default |
|------|---------|---------|
| `--bpm` | tempo | `138` |
| `--seed` | RNG seed | `0` |
| `--out` | output WAV | `trance.wav` |

Tweak: `MELODY` (lead theme), `PROGRESSION` (chords), `GATE_PATTERN` (gate
rhythm), `SECTIONS` (arrangement), timbres in the `Synth` class.

### focus_gen.py — lo‑fi for background work

Warm, unobtrusive downtempo that doesn't pull focus: soft kick, FM Rhodes
chords, additive pads, smooth sub bass, dark swung shaker and a sparse mallet
melody. No drops — steady groove, drumless "breathers" and a gentle fade‑out.
Built as five distinct "minutes" (each with its own progression, melody and
layers) so it doesn't get stale.

| Flag | Meaning | Default |
|------|---------|---------|
| `--bpm` | tempo | `85` |
| `--minutes` | length (arrangement scales) | `5` |
| `--noise` | vinyl crackle / hiss amount, `0..1` | `0` (off) |
| `--seed` | RNG seed | `0` |
| `--out` | output WAV | `focus.wav` |

Tweak: `CHORDS` + `PROG_A…D`, `MOTIF_A/B`, `SECTIONS`, class `ChillSynth`.

### dub_gen.py — hypnotic dub techno

Steady ~122 BPM pulse (Basic Channel / Deepchord flavour): soft four‑on‑floor
kick, deep sub / rolling bass, and an offbeat chord stab drowned in dub
feedback delay and reverb, with a slowly breathing filter. No bells, no bright
noise hats. The arrangement breathes — intro → build → groove → breakdown
(kick drops out) → build (filter sweeps up) → peak → outro; longer tracks run
that arc several times (multiple peaks).

| Flag | Meaning | Default |
|------|---------|---------|
| `--bpm` | tempo | `122` |
| `--minutes` | length (arrangement scales / tiles) | `5` |
| `--seed` | RNG seed | `0` |
| `--out` | output WAV | `dub.wav` |

Tweak: `DUB_PROG` (chords), `SECTIONS` (energy/filter/stab pattern per part),
class `DubSynth`.

### ambient_gen.py — ambient / drone

Beatless ambient for deep focus (Brian Eno / Stars of the Lid): a slowly
evolving drone bass, additive pads whose overtones breathe via per‑partial
LFOs, a high shimmer layer, sparse FM bells and a long lush reverb. Lush chords
diatonic to C major, so overlapping tails blur consonantly.

| Flag | Meaning | Default |
|------|---------|---------|
| `--minutes` | length | `5` |
| `--seed` | RNG seed | `0` |
| `--out` | output WAV | `ambient.wav` |

Tweak: `AMBIENT_PROG` (chords), `CHORD_DUR` (change rate), class `AmbientSynth`
(`drone`, `pad`, `shimmer`, `bell`).

## How it works

Each script builds full‑length float32 stereo buffers, renders every note /
hit into them with a small stereo mixer, applies bus effects (sidechain
ducking, delay, reverb), then normalises and soft‑limits the master before
writing 16‑bit PCM. Synthesis is all classic DSP: detuned supersaws, FM for
Rhodes/bells, additive sines for pads, pitch‑swept sines for kicks, filtered
noise for hats, and Schroeder comb reverb. Filtering is done in the frequency
domain (FFT) to stay fast over multi‑minute renders.

Generated `*.wav` files and the virtualenv are gitignored — clone, install
numpy, and render your own.
