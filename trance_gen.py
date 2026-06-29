#!/usr/bin/env python3
"""
Генератор uplifting/progressive транса без слов — в духе Armin van Buuren / Tiësto.

Полностью процедурно синтезирует ~10-минутный анфем и пишет в WAV. Слоёв много:

  - кик «четыре-на-полу» с питч-свипом и роллинг-бас на офф-битах;
  - trance-gate: сустейн-аккорд supersaw, рубленый 16-долевым гейтом;
  - 16-долевое арпеджио с пинг-понг дилеем;
  - ведущая мелодия-лид (supersaw + октава-«шайн») — анфемная тема;
  - эмоциональный брейкдаун: пэды + суб + мелодия в ревере, без кика;
  - билд-ап: возврат кика в half-time, ускоряющийся snare-ролл и райзер;
  - дроп-климакс со всеми слоями, сайдчейн-«пампинг», крэши;
  - алгоритмический ревер (гребёнки Шрёдера) и мягкий лимитер на мастере.

Никаких сэмплов и вокала — всё из синусов и пилы.

Зависимости: numpy
Запуск:
    python3 trance_gen.py                       # trance.wav, ~10 мин, 138 BPM
    python3 trance_gen.py --bpm 134 --seed 7
    python3 trance_gen.py --out anthem.wav
"""

import argparse
import gc
import wave

import numpy as np

SR = 44100  # частота дискретизации, Гц


# ----------------------------------------------------------------------------
# музыкальная теория
# ----------------------------------------------------------------------------
def midi_to_freq(n):
    """MIDI-нота -> частота в Гц (A4 = 69 = 440 Гц)."""
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


# Прогрессия i–VI–III–VII в ля-миноре (Am – F – C – G) — основа uplifting-транса.
# На такт: (имя, MIDI корня баса, MIDI-ноты аккорда для пэда/гейта).
PROGRESSION = [
    ("Am", 45, [57, 60, 64, 69]),  # A2 / A3 C4 E4 A4
    ("F",  41, [53, 57, 60, 65]),  # F2 / F3 A3 C4 F4
    ("C",  48, [55, 60, 64, 67]),  # C3 / G3 C4 E4 G4
    ("G",  43, [55, 59, 62, 67]),  # G2 / G3 B3 D4 G4
]

# Анфемная тема (8 тактов = 32 доли) над Am–F–C–G. Пары (MIDI, длительность в долях).
MELODY = [
    (69, 1), (72, 1), (76, 2),   # Am: A4 C5 E5
    (77, 2), (76, 1), (72, 1),   # F:  F5 E5 C5
    (76, 2), (79, 1), (76, 1),   # C:  E5 G5 E5
    (74, 2), (71, 1), (74, 1),   # G:  D5 B4 D5
    (76, 1), (81, 1), (84, 2),   # Am: E5 A5 C6
    (81, 2), (79, 1), (77, 1),   # F:  A5 G5 F5
    (79, 2), (76, 1), (79, 1),   # C:  G5 E5 G5
    (74, 4),                     # G:  D5 (длинная, разрешение)
]

# Гейт-паттерн trance-gate: 16 шагов на такт (1 — нота звучит, 0 — пауза).
GATE_PATTERN = [1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]


# ----------------------------------------------------------------------------
# движок синтеза
# ----------------------------------------------------------------------------
class Synth:
    def __init__(self, bpm, seed):
        self.rng = np.random.default_rng(seed)
        self.bpm = bpm
        self.beat = 60.0 / bpm
        self.bar = 4 * self.beat

    # --- огибающие ---
    @staticmethod
    def pluck_env(n, attack=0.003, decay=0.3):
        t = np.arange(n) / SR
        a = np.clip(t / max(attack, 1e-6), 0.0, 1.0)
        d = np.exp(-np.maximum(t - attack, 0.0) / max(decay, 1e-6))
        return a * d

    @staticmethod
    def ar_env(n, attack=0.01, release=0.06):
        """Атака + сустейн + спад в конце — для лида и пэдов."""
        t = np.arange(n) / SR
        dur = n / SR
        a = np.clip(t / max(attack, 1e-6), 0.0, 1.0)
        r = np.clip((dur - t) / max(release, 1e-6), 0.0, 1.0)
        return a * r

    # --- фильтр (FFT, без IIR-цикла на питоне) ---
    @staticmethod
    def _lp_mono(x, cutoff):
        n = len(x)
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, 1.0 / SR)
        H = 1.0 / np.sqrt(1.0 + (f / cutoff) ** 4)  # двухполюсный спад
        return np.fft.irfft(X * H, n=n)

    @classmethod
    def lowpass(cls, x, cutoff):
        if x.ndim == 1:
            return cls._lp_mono(x, cutoff)
        return np.stack([cls._lp_mono(x[:, 0], cutoff),
                         cls._lp_mono(x[:, 1], cutoff)], axis=1)

    # --- осцилляторы ---
    @staticmethod
    def saw(freq, n):
        t = np.arange(n) / SR
        return 2.0 * ((freq * t) % 1.0) - 1.0

    @staticmethod
    def supersaw(freq, n, detune=0.018, voices=7, spread=1.0):
        """Расстроенный стерео-supersaw: голоса разнесены по панораме."""
        t = np.arange(n) / SR
        left = np.zeros(n)
        right = np.zeros(n)
        for i in range(voices):
            d = (i - (voices - 1) / 2.0) / max((voices - 1) / 2.0, 1.0)
            f = freq * (1.0 + detune * d)
            s = 2.0 * ((f * t) % 1.0) - 1.0
            pan = 0.5 + 0.5 * d * spread
            left += s * np.cos(pan * np.pi / 2)
            right += s * np.sin(pan * np.pi / 2)
        return np.stack([left, right], axis=1) / voices * 1.4

    # --- инструменты ---
    def kick(self, dur=0.34):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = 48.0 + 110.0 * np.exp(-t * 32.0)
        phase = 2 * np.pi * np.cumsum(f) / SR
        body = np.sin(phase) * np.exp(-t * 6.5)
        click = np.exp(-t * 130.0) * np.sin(2 * np.pi * 1300 * t) * 0.45
        return body + click

    def bass(self, root_midi, dur):
        n = int(dur * SR)
        freq = midi_to_freq(root_midi)
        saw = self.saw(freq, n)
        sub = np.sin(2 * np.pi * (freq / 2.0) * np.arange(n) / SR)
        sig = 0.55 * saw + 0.6 * sub
        sig = self.lowpass(sig, 700.0)
        return sig * self.pluck_env(n, attack=0.004, decay=dur * 0.55)

    def sub_note(self, root_midi, dur):
        """Чистая суб-октава под брейкдаун."""
        n = int(dur * SR)
        f = midi_to_freq(root_midi - 12)
        sig = np.sin(2 * np.pi * f * np.arange(n) / SR) * 0.6
        return sig * self.ar_env(n, attack=0.05, release=0.25)

    def pad(self, notes, dur):
        n = int(dur * SR)
        out = np.zeros((n, 2))
        for m in notes:
            out += self.supersaw(midi_to_freq(m), n, detune=0.015, voices=7)
        out = self.lowpass(out, 3400.0)
        return out * self.ar_env(n, attack=0.35, release=0.4)[:, None] / len(notes)

    def gate_chord(self, notes, nbars, pattern):
        """Сустейн-аккорд supersaw, нарезанный 16-долевым гейтом — trance-gate."""
        n = int(nbars * self.bar * SR)
        chord = np.zeros((n, 2))
        for m in notes:
            chord += self.supersaw(midi_to_freq(m), n, detune=0.016, voices=6)
        chord = self.lowpass(chord, 6500.0) / len(notes)

        env = np.zeros(n)
        step = self.bar / len(pattern)
        sl = int(step * SR)
        te = np.arange(sl) / SR
        seg = (np.clip(te / 0.004, 0, 1) *
               np.clip((sl / SR - te) / 0.02, 0, 1))  # мягкие края шага
        for bi in range(nbars):
            for si, on in enumerate(pattern):
                if not on:
                    continue
                s = int((bi * self.bar + si * step) * SR)
                e = min(s + sl, n)
                env[s:e] = np.maximum(env[s:e], seg[:e - s])
        return chord * env[:, None]

    def arp(self, midi, dur):
        n = int(dur * SR)
        s = self.supersaw(midi_to_freq(midi), n, detune=0.02, voices=5)
        s = self.lowpass(s, 5200.0)
        return s * self.pluck_env(n, attack=0.002, decay=dur * 0.5)[:, None]

    def lead(self, midi, dur):
        """Ведущий supersaw + октава-«шайн» — анфемная мелодия."""
        n = int(dur * SR)
        base = self.supersaw(midi_to_freq(midi), n, detune=0.016, voices=7)
        shine = self.supersaw(midi_to_freq(midi + 12), n, detune=0.02, voices=5) * 0.3
        out = self.lowpass(base + shine, 7500.0)
        return out * self.ar_env(n, attack=0.012, release=0.06)[:, None]

    def clap(self, dur=0.26):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = self.rng.standard_normal((n, 2))
        env = np.exp(-t * 16.0)[:, None]
        return self.lowpass(noise * env, 5500.0) * 0.8

    def hat(self, dur=0.05, is_open=False):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = np.diff(self.rng.standard_normal(n), prepend=0.0)
        env = np.exp(-t * (16.0 if is_open else 45.0))
        return noise * env

    def crash(self, dur=1.8):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = self.rng.standard_normal((n, 2))
        return self.lowpass(noise * np.exp(-t * 2.6)[:, None], 9000.0) * 0.7

    def riser(self, dur):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = self.rng.standard_normal((n, 2))
        env = ((t / dur) ** 2)[:, None]  # крещендо к дропу
        return self.lowpass(noise, 8000.0) * env


# ----------------------------------------------------------------------------
# эффекты на шине
# ----------------------------------------------------------------------------
def ping_pong_delay(x, delay_s, feedback=0.42, mix=0.3, taps=12):
    """Стерео-дилей с перебросом каналов — «эхо» арпеджио."""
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
    return x + mix * wet


def high_shelf(x, freq=3500.0, gain_db=5.0):
    """Мягкий подъём верха для «воздуха» — фирменный яркий тембр транса."""
    g = 10.0 ** (gain_db / 20.0)
    out = np.empty_like(x)
    f = np.fft.rfftfreq(x.shape[0], 1.0 / SR)
    H = (1.0 + (g - 1.0) / (1.0 + (freq / np.maximum(f, 1.0)) ** 2)).astype(np.float32)
    for c in range(2):
        out[:, c] = np.fft.irfft(np.fft.rfft(x[:, c]) * H, n=x.shape[0])
    return out


def reverb_wet(x):
    """Алгоритмический ревер (параллельные гребёнки Шрёдера). Возвращает только хвост."""
    combs = [(1789, 0.80), (1999, 0.78), (2333, 0.76), (2731, 0.74)]
    wet = np.zeros_like(x)
    for d, g in combs:
        cur = x.copy()
        acc = np.zeros_like(x)
        for k in range(1, 22):  # g^21 ~ 0.004 — дальше неслышно
            cur = np.roll(cur, d, axis=0)
            cur[:d] = 0.0
            acc += (g ** k) * cur
        wet += acc
    wet /= len(combs)
    wet = Synth.lowpass(wet, 5500.0).astype(np.float32)   # тёмный хвост
    wet[:, 1] = np.roll(wet[:, 1], int(0.009 * SR))        # псевдо-стерео
    return wet


# ----------------------------------------------------------------------------
# аранжировка
# ----------------------------------------------------------------------------
# (имя секции, число тактов, множество активных элементов). ~344 такта ≈ 10 мин @138.
SECTIONS = [
    ("intro_a",   24, {"kick", "hat"}),
    ("intro_b",   16, {"kick", "hat", "bass"}),
    ("intro_c",   16, {"kick", "hat", "ohat", "bass", "arp"}),
    ("build1",    16, {"kick", "hat", "ohat", "bass", "arp", "pad", "clap"}),
    ("drop1",     32, {"kick", "hat16", "ohat", "clap", "bass", "gate", "arp", "lead", "crash"}),
    ("drop1b",    16, {"kick", "hat16", "ohat", "clap", "bass", "gate", "arp"}),
    ("break_in",  16, {"kick", "clap", "bass", "pad", "arp"}),
    ("break_a",   40, {"pad", "sub", "lead_soft"}),
    ("break_b",   16, {"pad", "sub", "lead_soft", "arp"}),
    ("build2",    16, {"kick_half", "pad", "lead", "riser", "snareroll"}),
    ("maindrop",  32, {"kick", "hat16", "ohat", "clap", "bass", "gate", "arp", "lead", "crash"}),
    ("maindrop2", 40, {"kick", "hat16", "ohat", "clap", "bass", "gate", "arp", "lead"}),
    ("maindrop3", 32, {"kick", "hat16", "ohat", "clap", "bass", "gate", "arp", "lead", "crash"}),
    ("outro_a",   16, {"kick", "hat", "ohat", "bass", "arp"}),
    ("outro_b",   16, {"kick", "hat", "bass"}),
]


def mix_in(buf, sig, start, pan=0.5, gain=1.0):
    """Подмешать сигнал в стерео-буфер. mono -> панорама, stereo -> как есть."""
    n = sig.shape[0]
    if start >= buf.shape[0]:
        return
    end = start + n
    if end > buf.shape[0]:
        n = buf.shape[0] - start
        sig = sig[:n]
        end = buf.shape[0]
    if sig.ndim == 1:
        buf[start:end, 0] += sig * np.cos(pan * np.pi / 2) * gain
        buf[start:end, 1] += sig * np.sin(pan * np.pi / 2) * gain
    else:
        buf[start:end] += sig * gain


def build_track(bpm, seed):
    syn = Synth(bpm, seed)
    beat, bar = syn.beat, syn.bar

    total_bars = sum(s[1] for s in SECTIONS)
    total = int(total_bars * bar * SR) + int(2.0 * SR)  # хвост под затухание

    drums = np.zeros((total, 2), dtype=np.float32)    # без сайдчейна
    mel = np.zeros((total, 2), dtype=np.float32)      # мелодика, под сайдчейн
    arp_bus = np.zeros((total, 2), dtype=np.float32)  # арп -> дилей -> mel
    rev_send = np.zeros((total, 2), dtype=np.float32) # шина ревера

    kick_starts = []
    gbar = 0

    def place_lead(base_bar, nbars, gain, rev_amt, octave=0):
        """Уложить анфемную мелодию, зациклив её на длину секции."""
        tb = 0.0
        total_b = nbars * 4
        while tb < total_b:
            for midi, beats in MELODY:
                if tb >= total_b:
                    break
                if midi is not None:
                    s = int((base_bar * bar + tb * beat) * SR)
                    sig = syn.lead(midi + octave, beats * beat * 0.96)
                    mix_in(mel, sig, s, gain=gain)
                    mix_in(rev_send, sig, s, gain=gain * rev_amt)
                tb += beats

    def place_snareroll(base_bar, nbars):
        """Ускоряющийся snare-ролл с крещендо к дропу."""
        total_b = nbars * 4
        schedule = [(0.0, total_b * 0.5, 1.0),
                    (total_b * 0.5, total_b * 0.75, 0.5),
                    (total_b * 0.75, total_b, 0.25)]
        for a, b, step in schedule:
            tb = a
            while tb < b:
                g = 0.28 + 0.5 * (tb / total_b)
                s = int((base_bar * bar + tb * beat) * SR)
                mix_in(drums, syn.clap(0.12), s, gain=g)
                tb += step

    for name, nbars, active in SECTIONS:
        base_bar = gbar

        # --- события уровня секции ---
        if "lead" in active:
            place_lead(base_bar, nbars, gain=0.5, rev_amt=0.25)
        if "lead_soft" in active:
            place_lead(base_bar, nbars, gain=0.42, rev_amt=0.6)
        if "snareroll" in active:
            place_snareroll(base_bar, nbars)
        if "riser" in active:
            mix_in(rev_send, syn.riser(nbars * bar), int(base_bar * bar * SR), gain=0.18)
            mix_in(drums, syn.riser(nbars * bar), int(base_bar * bar * SR), gain=0.4)
        if "crash" in active:
            mix_in(drums, syn.crash(), int(base_bar * bar * SR), gain=0.6)

        # --- события уровня такта ---
        for lb in range(nbars):
            base = int(gbar * bar * SR)
            _, root, chord = PROGRESSION[gbar % len(PROGRESSION)]

            if "kick" in active:
                for b in range(4):
                    s = base + int(b * beat * SR)
                    mix_in(drums, syn.kick(), s, gain=0.95)
                    kick_starts.append(s)
            if "kick_half" in active:
                for b in (0, 2):  # half-time под билд
                    s = base + int(b * beat * SR)
                    mix_in(drums, syn.kick(), s, gain=0.9)
                    kick_starts.append(s)

            if "clap" in active:
                for b in (1, 3):
                    mix_in(drums, syn.clap(), base + int(b * beat * SR), gain=0.5)

            if "hat" in active:
                for b in range(4):
                    s = base + int((b + 0.5) * beat * SR)
                    pan = 0.5 + 0.12 * (syn.rng.random() - 0.5) * 2
                    mix_in(drums, syn.hat(), s, pan=pan, gain=0.3)
            if "hat16" in active:
                for i in range(16):
                    s = base + int(i * (beat / 4.0) * SR)
                    pan = 0.5 + 0.12 * (syn.rng.random() - 0.5) * 2
                    mix_in(drums, syn.hat(), s, pan=pan, gain=0.3 if i % 2 else 0.14)
            if "ohat" in active:
                mix_in(drums, syn.hat(0.2, is_open=True),
                       base + int(3.5 * beat * SR), gain=0.22)

            if "bass" in active:
                for b in range(4):
                    s = base + int((b + 0.5) * beat * SR)
                    mix_in(mel, syn.bass(root, beat * 0.5 * 0.95), s, gain=0.8)
            if "sub" in active:
                mix_in(mel, syn.sub_note(root, bar), base, gain=0.6)

            if "pad" in active:
                mix_in(mel, syn.pad(chord, bar), base, gain=0.4)
                mix_in(rev_send, syn.pad(chord, bar), base, gain=0.4 * 0.4)
            if "gate" in active:
                g = syn.gate_chord(chord, 1, GATE_PATTERN)
                mix_in(mel, g, base, gain=0.42)
                mix_in(rev_send, g, base, gain=0.42 * 0.2)

            if "arp" in active:
                seq = chord + [m + 12 for m in chord]
                for i in range(16):
                    m = seq[i % len(seq)] + 12
                    s = base + int(i * (beat / 4.0) * SR)
                    mix_in(arp_bus, syn.arp(m, beat / 4.0 * 0.9), s, gain=0.3)

            gbar += 1

    # арп через пинг-понг дилей -> в мелодическую шину
    mel += ping_pong_delay(arp_bus, beat * 0.75, feedback=0.42, mix=0.3)
    del arp_bus
    gc.collect()

    # сайдчейн: провал громкости мелодической шины на каждом кике
    if kick_starts:
        env = np.ones(total, dtype=np.float32)
        dl = int(beat * SR)
        te = np.arange(dl) / SR
        duck = (0.22 + 0.78 * (1.0 - np.exp(-te * 11.0))).astype(np.float32)
        for ks in kick_starts:
            e = min(ks + dl, total)
            env[ks:e] = np.minimum(env[ks:e], duck[:e - ks])
        mel *= env[:, None]

    # ревер с шины
    wet = reverb_wet(rev_send)
    del rev_send
    gc.collect()

    master = drums + mel + 0.5 * wet
    del drums, mel, wet
    gc.collect()

    # «воздух» + нормализация + мягкий лимитер
    master = high_shelf(master, freq=3500.0, gain_db=5.0)
    peak = float(np.max(np.abs(master)))
    if peak > 0:
        master /= peak
    master = np.tanh(master * 1.7) / np.tanh(1.7) * 0.97
    return master


def write_wav(path, audio):
    data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Генератор uplifting-транса (Armin/Tiësto-style)")
    ap.add_argument("--bpm", type=int, default=138, help="темп, BPM (по умолч. 138)")
    ap.add_argument("--seed", type=int, default=0, help="зерно ГСЧ для вариаций")
    ap.add_argument("--out", default="trance.wav", help="путь к выходному WAV")
    args = ap.parse_args()

    audio = build_track(args.bpm, args.seed)
    write_wav(args.out, audio)
    dur = audio.shape[0] / SR
    print(f"OK: {args.out}  ({dur / 60:.1f} мин, {args.bpm} BPM, seed={args.seed})")


if __name__ == "__main__":
    main()
