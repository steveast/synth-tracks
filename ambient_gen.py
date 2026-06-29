#!/usr/bin/env python3
"""
Генератор эмбиента/дрона без слов — для глубокого погружения в работу.

Никакого бита и ритма: медленно эволюционирующий дрон-бас, тёплые аддитивные
пэды с «дышащими» обертонами, высокий воздушный шиммер, редкие FM-колокольчики
и длинный пышный ревер. Аккорды лушевые и все диатоничны до-мажору — наложения
блюрятся консонансно (стиль Brian Eno / Stars of the Lid).

Низкоуровневые утилиты (фильтр, микс) переиспользуются из trance_gen.py.

Зависимости: numpy
Запуск (из каталога репозитория):
    python3 ambient_gen.py                  # ambient.wav, ~5 мин
    python3 ambient_gen.py --minutes 1.5    # быстрый предпросмотр
    python3 ambient_gen.py --minutes 30 --out deep.wav
"""

import argparse
import gc
import wave

import numpy as np

from trance_gen import SR, midi_to_freq, mix_in, Synth

# Лушевые аккорды, все диатоничны до-мажору. (MIDI дрон-баса, ноты пэда/шиммера).
AMBIENT_PROG = [
    (36, [48, 52, 55, 59, 64]),  # Cmaj7(add9)
    (33, [45, 52, 55, 60, 64]),  # Am7(add9)
    (41, [41, 53, 57, 60, 65]),  # Fmaj7
    (43, [43, 50, 55, 59, 62]),  # G(add)
    (40, [40, 52, 55, 59, 62]),  # Em7
    (38, [38, 53, 57, 60, 62]),  # Dm7(add9)
]

CHORD_DUR = 12.0  # длительность одного аккорда, c (с наложением хвостов)


class AmbientSynth:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _swell(n, attack, release):
        """Длинная плавная огибающая — для кроссфейда аккордов."""
        t = np.arange(n) / SR
        dur = n / SR
        a = np.clip(t / attack, 0.0, 1.0)
        r = np.clip((dur - t) / release, 0.0, 1.0)
        return a * r

    def drone(self, root, dur):
        """Низкий дрон: расстроенные синусы + квинта + суб, медленное биение/тремоло."""
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = midi_to_freq(root)
        out = np.zeros((n, 2))
        for fr, a in ((f, 1.0), (f * 1.003, 0.9), (f * 0.997, 0.9),
                      (f * 1.5, 0.4), (f / 2, 0.5)):
            s = np.sin(2 * np.pi * fr * t)
            out[:, 0] += s * a
            out[:, 1] += s * a
        out[:, 0] *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.05 * t)        # медленное тремоло
        out[:, 1] *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.06 * t + 1.0)
        out = Synth.lowpass(out, 1200.0)
        return out * self._swell(n, 2.5, 4.0)[:, None] / 3.0

    def pad(self, notes, dur):
        """Аддитивный пэд: у каждой гармоники свой медленный LFO — тембр «дышит»."""
        n = int(dur * SR)
        t = np.arange(n) / SR
        out = np.zeros((n, 2))
        for j, m in enumerate(notes):
            f = midi_to_freq(m)
            for h, a in ((1, 1.0), (2, 0.35), (3, 0.15), (4, 0.08)):
                ph = 2 * np.pi * f * h * t
                lfo = 0.7 + 0.3 * np.sin(2 * np.pi * (0.03 + 0.01 * h + 0.005 * j) * t + j)
                out[:, 0] += np.sin(ph * (1 - 0.001)) * a * lfo
                out[:, 1] += np.sin(ph * (1 + 0.001)) * a * lfo
        out = Synth.lowpass(out, 2200.0)
        return out * self._swell(n, 3.0, 4.5)[:, None] / (len(notes) * 1.6)

    def shimmer(self, notes, dur):
        """Высокий воздушный слой октавой выше, с медленным тремоло."""
        n = int(dur * SR)
        t = np.arange(n) / SR
        out = np.zeros((n, 2))
        for m in notes:
            f = midi_to_freq(m + 12)
            out[:, 0] += np.sin(2 * np.pi * f * (1 - 0.0015) * t)
            out[:, 1] += np.sin(2 * np.pi * f * (1 + 0.0015) * t)
        out *= (0.6 + 0.4 * np.sin(2 * np.pi * 0.08 * t))[:, None]
        out = Synth.lowpass(out, 5000.0)
        return out * self._swell(n, 4.0, 5.0)[:, None] / (len(notes) * 1.5)

    def bell(self, midi, dur):
        """FM-колокольчик с длинным затуханием (моно — панорама/ревер снаружи)."""
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = midi_to_freq(midi)
        idx = 4.0 * np.exp(-t * 2.5)
        car = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * 3.5 * t))
        amp = np.exp(-t * 1.1) * (1.0 - np.exp(-t * 80.0))
        return Synth.lowpass(car * amp, 6000.0) * 0.5


def long_reverb(x):
    """Длинный пышный ревер (гребёнки Шрёдера с большими задержками)."""
    combs = [(2473, 0.86), (2971, 0.85), (3463, 0.84), (4001, 0.83)]
    wet = np.zeros_like(x)
    for d, g in combs:
        cur = x.copy()
        acc = np.zeros_like(x)
        for k in range(1, 32):  # g^31 при g~0.85 ≈ 0.006
            cur = np.roll(cur, d, axis=0)
            cur[:d] = 0.0
            acc += (g ** k) * cur
        wet += acc
    wet /= len(combs)
    wet = Synth.lowpass(wet, 4500.0).astype(np.float32)
    wet[:, 1] = np.roll(wet[:, 1], int(0.013 * SR))  # псевдо-стерео
    return wet


def build_track(seed, minutes):
    syn = AmbientSynth(seed)
    total_sec = minutes * 60.0
    total = int(total_sec * SR) + int(8.0 * SR)  # хвост под ревер

    dry = np.zeros((total, 2), dtype=np.float32)
    rev = np.zeros((total, 2), dtype=np.float32)

    n_chords = int(np.ceil(total_sec / CHORD_DUR))
    seg = CHORD_DUR + 5.0  # наложение хвостов соседних аккордов
    for i in range(n_chords):
        root, notes = AMBIENT_PROG[i % len(AMBIENT_PROG)]
        s = int(i * CHORD_DUR * SR)

        d = syn.drone(root, seg)
        mix_in(dry, d, s, gain=0.9)
        mix_in(rev, d, s, gain=0.3)

        if i >= 1:  # пэд вступает со второго аккорда
            p = syn.pad(notes, seg)
            mix_in(dry, p, s, gain=0.8)
            mix_in(rev, p, s, gain=0.5)

        if i >= 3:  # шиммер добавляет высоту позже
            sh = syn.shimmer(notes, seg)
            mix_in(dry, sh, s, gain=0.45)
            mix_in(rev, sh, s, gain=0.7)

    # редкие колокольчики в средней части трека
    tcur = total_sec * 0.18
    tend = total_sec * 0.85
    while tcur < tend:
        ci = int(tcur / CHORD_DUR) % len(AMBIENT_PROG)
        notes = AMBIENT_PROG[ci][1]
        m = int(self_choice(syn.rng, notes)) + (12 if syn.rng.random() < 0.6 else 0)
        b = syn.bell(m, dur=float(syn.rng.uniform(3.5, 5.5)))
        s = int(tcur * SR)
        pan = float(syn.rng.uniform(0.25, 0.75))
        mix_in(dry, b, s, pan=pan, gain=0.32)
        mix_in(rev, b, s, pan=pan, gain=0.6)
        tcur += float(syn.rng.uniform(5.0, 9.0))

    wet = long_reverb(rev)
    del rev
    gc.collect()

    master = dry * 0.6 + wet * 0.85
    del dry, wet
    gc.collect()

    # плавные заход и уход
    fi = int(5.0 * SR)
    fo = int(10.0 * SR)
    master[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    master[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    peak = float(np.max(np.abs(master)))
    if peak > 0:
        master /= peak
    master = np.tanh(master * 1.2) / np.tanh(1.2) * 0.9  # мягко, динамику бережём
    return master


def self_choice(rng, seq):
    return seq[int(rng.integers(0, len(seq)))]


def write_wav(path, audio):
    data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Генератор эмбиента/дрона для работы")
    ap.add_argument("--minutes", type=float, default=5.0, help="длина трека в минутах")
    ap.add_argument("--seed", type=int, default=0, help="зерно ГСЧ для вариаций")
    ap.add_argument("--out", default="ambient.wav", help="путь к выходному WAV")
    args = ap.parse_args()

    audio = build_track(args.seed, args.minutes)
    write_wav(args.out, audio)
    print(f"OK: {args.out}  ({audio.shape[0] / SR / 60:.1f} мин, seed={args.seed})")


if __name__ == "__main__":
    main()
