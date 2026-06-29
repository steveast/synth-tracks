#!/usr/bin/env python3
"""
Генератор dub techno без слов — гипнотический, но динамичный фон под работу.

Ровный пульс ~122 BPM с движением по энергии: мягкий кик «четыре-на-полу»,
глубокий суб/роллинг-бас и фирменный аккорд-стаб на офф-битах в дабовом
фидбэк-эхе и ревере. Форма дышит — интро, нарастание, плотный грув,
брейкдаун (кик уходит), билд с восходящим фильтром, пик, спад. Никаких
колоколов и ярких шумовых хэтов — только тёмная мягкая перкуссия.

Низкоуровневые утилиты переиспользуются из trance_gen.py.

Зависимости: numpy
Запуск (из каталога репозитория):
    python3 dub_gen.py                   # dub.wav, ~5 мин, 122 BPM
    python3 dub_gen.py --minutes 1.5     # быстрый предпросмотр с аркой
    python3 dub_gen.py --bpm 120 --seed 4 --out flow.wav
"""

import argparse
import gc
import wave

import numpy as np

from trance_gen import SR, midi_to_freq, mix_in, reverb_wet, Synth

# Минорная даб-прогрессия: (MIDI суб-баса, аккорд-стаб в среднем регистре).
# Меняется раз в CHORD_BARS тактов.
DUB_PROG = [
    (33, [60, 64, 67, 72]),  # Am7
    (38, [57, 62, 65, 69]),  # Dm7
    (41, [60, 65, 69, 72]),  # Fmaj7
    (40, [59, 62, 67, 71]),  # Em7
]

CHORD_BARS = 8

# Форма с динамикой по энергии. (имя, тактов, параметры). ~152 такта ≈ 5 мин @122.
#   kick  — бочка «четыре-на-полу»
#   bass  — "simple" (1 и 3, тянется) | "roll" (роллинг по офф-битам)
#   stab  — "none" | "half" (2 офф-бита) | "full" (4) | "roll" (8, плотно)
#   hat   — тёмный мягкий хэт по офф-битам
#   perc  — тихий рим на 2 и 4
#   flo/fhi — диапазон «дышащего» фильтра стаба, Гц
#   sweep — фильтр едет вверх через всю секцию (для билда)
SECTIONS = [
    ("intro",   8, dict(kick=1, bass="simple", stab="none", hat=0, perc=0, flo=500,  fhi=900)),
    ("build1", 16, dict(kick=1, bass="simple", stab="half", hat=1, perc=0, flo=600,  fhi=1400)),
    ("groove1",24, dict(kick=1, bass="roll",   stab="full", hat=1, perc=1, flo=700,  fhi=1800)),
    ("break",  16, dict(kick=0, bass="simple", stab="full", hat=0, perc=0, flo=500,  fhi=1100)),
    ("build2", 16, dict(kick=1, bass="roll",   stab="full", hat=1, perc=1, flo=600,  fhi=2300, sweep=1)),
    ("peak",   32, dict(kick=1, bass="roll",   stab="roll", hat=1, perc=1, flo=1100, fhi=2400)),
    ("groove2",24, dict(kick=1, bass="roll",   stab="full", hat=1, perc=1, flo=700,  fhi=1800)),
    ("outro",  16, dict(kick=1, bass="simple", stab="half", hat=0, perc=0, flo=500,  fhi=900)),
]


class DubSynth:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def kick(self, dur=0.45):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = 46.0 + 60.0 * np.exp(-t * 22.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        return np.sin(ph) * np.exp(-t * 7.0) * 0.9

    def sub(self, midi, dur):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = midi_to_freq(midi)
        sig = np.sin(2 * np.pi * f * t) + 0.15 * np.sin(2 * np.pi * 2 * f * t)
        env = Synth.ar_env(n, attack=0.01, release=0.1)
        return Synth.lowpass(sig, 320.0) * env * 0.8

    def stab(self, notes, dur, cutoff):
        """Короткий аккорд-стаб (расстроенные пилы) с заданным срезом фильтра."""
        n = int(dur * SR)
        t = np.arange(n) / SR
        out = np.zeros((n, 2))
        for m in notes:
            f = midi_to_freq(m)
            for det, pan in ((-0.004, 0.4), (0.004, 0.6)):
                fr = f * (1.0 + det)
                saw = 2.0 * ((fr * t) % 1.0) - 1.0
                out[:, 0] += saw * (1 - pan)
                out[:, 1] += saw * pan
        out = Synth.lowpass(out, cutoff)
        env = Synth.pluck_env(n, attack=0.005, decay=dur * 0.4)
        return out * env[:, None] / len(notes)

    def hat(self, dur=0.06):
        """Тёмный мягкий хэт (не яркий шип)."""
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = np.diff(self.rng.standard_normal(n), prepend=0.0)
        return Synth.lowpass(noise * np.exp(-t * 40.0), 3500.0) * 0.4

    def rim(self, dur=0.12):
        n = int(dur * SR)
        t = np.arange(n) / SR
        tone = np.sin(2 * np.pi * 340 * t) * np.exp(-t * 45.0)
        noise = self.rng.standard_normal(n) * np.exp(-t * 70.0) * 0.25
        return (tone + noise) * 0.5


def stab_positions(pattern):
    """Позиции стаба внутри такта (в долях) для разных рисунков."""
    if pattern == "half":
        return [1.5, 3.5]
    if pattern == "full":
        return [0.5, 1.5, 2.5, 3.5]
    if pattern == "roll":
        pos = []
        for k in range(4):
            pos += [k + 0.5, k + 0.75]
        return pos
    return []


def dub_delay(x, delay_s, feedback=0.5, mix=0.5, taps=12):
    """Дабовое пинг-понг фидбэк-эхо; хвост темнеет."""
    d = int(delay_s * SR)
    if d <= 0:
        return x
    wet = np.zeros_like(x)
    cur = x.copy()
    for k in range(1, taps):
        cur = np.roll(cur, d, axis=0)
        cur[:d] = 0.0
        cur = cur[:, ::-1].copy()
        wet += (feedback ** k) * cur
    wet = Synth.lowpass(wet, 2500.0).astype(np.float32)
    return x + mix * wet


def build_track(seed, minutes, bpm):
    syn = DubSynth(seed)
    beat = 60.0 / bpm
    bar = 4 * beat

    # подогнать форму под длину: длинные треки проходят арку несколько раз
    # (несколько билдов/брейкдаунов/пиков), а не одну растянутую арку
    base_total = sum(s[1] for s in SECTIONS)
    target_bars = max(8, round(minutes * 60.0 / bar))
    reps = max(1, round(target_bars / base_total))
    seq = SECTIONS * reps
    scale = target_bars / (base_total * reps)
    sections = [(name, max(2, round(b * scale)), p) for name, b, p in seq]

    total_bars = sum(s[1] for s in sections)
    total = int(total_bars * bar * SR) + int(6.0 * SR)

    drums = np.zeros((total, 2), dtype=np.float32)
    mel = np.zeros((total, 2), dtype=np.float32)
    stab_bus = np.zeros((total, 2), dtype=np.float32)
    rev_send = np.zeros((total, 2), dtype=np.float32)

    kick_starts = []
    gbar = 0

    for name, bars, p in sections:
        for lb in range(bars):
            base = int(gbar * bar * SR)
            root, notes = DUB_PROG[(gbar // CHORD_BARS) % len(DUB_PROG)]

            if p["kick"]:
                for k in range(4):
                    s = base + int(k * beat * SR)
                    mix_in(drums, syn.kick(), s, gain=0.62)
                    kick_starts.append(s)

            if p["bass"] == "simple":
                for k in (0, 2):
                    mix_in(mel, syn.sub(root, beat * 2.0), base + int(k * beat * SR), gain=0.8)
            elif p["bass"] == "roll":
                for k in range(4):  # роллинг-бас по офф-битам
                    mix_in(mel, syn.sub(root, beat * 0.5),
                           base + int((k + 0.5) * beat * SR), gain=0.7)

            # «дышащий» фильтр стаба: ровный LFO либо подъём через секцию (билд)
            if p.get("sweep"):
                cutoff = p["flo"] + (p["fhi"] - p["flo"]) * (lb / max(1, bars - 1))
            else:
                lfo = 0.5 + 0.5 * np.sin(2 * np.pi * gbar / 24.0)
                cutoff = p["flo"] + (p["fhi"] - p["flo"]) * lfo

            for pos in stab_positions(p["stab"]):
                s = base + int(pos * beat * SR)
                sig = syn.stab(notes, beat * 0.5, cutoff)
                mix_in(stab_bus, sig, s, gain=0.35)
                mix_in(rev_send, sig, s, gain=0.3)

            if p["hat"]:
                for k in range(4):
                    pan = 0.5 + 0.12 * (syn.rng.random() - 0.5) * 2
                    mix_in(drums, syn.hat(), base + int((k + 0.5) * beat * SR),
                           pan=pan, gain=0.12)

            if p["perc"]:
                for k in (1, 3):
                    mix_in(drums, syn.rim(), base + int(k * beat * SR), gain=0.3)

            gbar += 1

    # стабы -> дабовое эхо -> в мелодическую шину
    mel += dub_delay(stab_bus, beat * 0.75, feedback=0.5, mix=0.5)
    del stab_bus
    gc.collect()

    # лёгкий сайдчейн (в брейкдауне киков нет — шина свободно «вздыхает»)
    if kick_starts:
        env = np.ones(total, dtype=np.float32)
        dl = int(beat * SR)
        te = np.arange(dl) / SR
        duck = (0.55 + 0.45 * (1.0 - np.exp(-te * 12.0))).astype(np.float32)
        for ks in kick_starts:
            e = min(ks + dl, total)
            env[ks:e] = np.minimum(env[ks:e], duck[:e - ks])
        mel *= env[:, None]

    wet = reverb_wet(rev_send)
    del rev_send
    gc.collect()

    master = drums + mel + 0.5 * wet
    del drums, mel, wet
    gc.collect()

    fi = int(min(3.0, total / SR * 0.05) * SR)
    fo = int(min(8.0, total / SR * 0.12) * SR)
    master[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    master[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    peak = float(np.max(np.abs(master)))
    if peak > 0:
        master /= peak
    # мягкий лимитер с малым приводом — бережём динамику между секциями
    master = np.tanh(master * 1.1) / np.tanh(1.1) * 0.9
    return master


def write_wav(path, audio):
    data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Генератор dub techno для фона под работу")
    ap.add_argument("--bpm", type=int, default=122, help="темп, BPM (по умолч. 122)")
    ap.add_argument("--minutes", type=float, default=5.0, help="длина трека в минутах")
    ap.add_argument("--seed", type=int, default=0, help="зерно ГСЧ для вариаций")
    ap.add_argument("--out", default="dub.wav", help="путь к выходному WAV")
    args = ap.parse_args()

    audio = build_track(args.seed, args.minutes, args.bpm)
    write_wav(args.out, audio)
    print(f"OK: {args.out}  ({audio.shape[0] / SR / 60:.1f} мин, {args.bpm} BPM, seed={args.seed})")


if __name__ == "__main__":
    main()
