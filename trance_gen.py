#!/usr/bin/env python3
"""
Генератор транса без слов.

Полностью процедурно синтезирует инструментальный trance-трек и пишет в WAV:
четыре-на-полу кик, офф-бит роллинг-бас, supersaw-пэды и стабы, 16-е арпеджио
с пинг-понг дилеем, сайдчейн-«пампинг», брейкдаун, билд-ап с райзером и дроп.

Никаких сэмплов и вокала — всё считается из синусов и пилы.

Зависимости: numpy
Запуск:
    python3 trance_gen.py                      # trance.wav, 138 BPM, A-minor
    python3 trance_gen.py --bpm 140 --seed 7
    python3 trance_gen.py --out mix.wav --bpm 132
"""

import argparse
import wave

import numpy as np

SR = 44100  # частота дискретизации, Гц


# ----------------------------------------------------------------------------
# музыкальная теория
# ----------------------------------------------------------------------------
def midi_to_freq(n):
    """MIDI-нота -> частота в Гц (A4 = 69 = 440 Гц)."""
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


# Прогрессия i–VI–III–VII в ля-миноре (Am – F – C – G) — классика uplifting-транса.
# Для каждого такта: (имя, MIDI корня баса, MIDI-ноты аккорда для пэда/стаба).
PROGRESSION = [
    ("Am", 45, [57, 60, 64, 69]),  # A2 / A3 C4 E4 A4
    ("F",  41, [53, 57, 60, 65]),  # F2 / F3 A3 C4 F4
    ("C",  48, [55, 60, 64, 67]),  # C3 / G3 C4 E4 G4
    ("G",  43, [55, 59, 62, 67]),  # G2 / G3 B3 D4 G4
]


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
        """Резкая атака + экспоненциальный спад — для баса, арпа, стабов."""
        t = np.arange(n) / SR
        a = np.clip(t / max(attack, 1e-6), 0.0, 1.0)
        d = np.exp(-np.maximum(t - attack, 0.0) / max(decay, 1e-6))
        return a * d

    @staticmethod
    def pad_env(n, attack=0.25, release=0.3):
        """Мягкая атака и спад в конце ноты — для пэдов."""
        t = np.arange(n) / SR
        dur = n / SR
        a = np.clip(t / max(attack, 1e-6), 0.0, 1.0)
        r = np.clip((dur - t) / max(release, 1e-6), 0.0, 1.0)
        return a * r

    # --- фильтры (FFT, чтобы не гонять IIR в питоновском цикле) ---
    @staticmethod
    def _lp_mono(x, cutoff):
        n = len(x)
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, 1.0 / SR)
        # двухполюсный спад по амплитуде
        H = 1.0 / np.sqrt(1.0 + (f / cutoff) ** 4)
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
            pan = 0.5 + 0.5 * d * spread  # центральный голос — по центру
            left += s * np.cos(pan * np.pi / 2)
            right += s * np.sin(pan * np.pi / 2)
        out = np.stack([left, right], axis=1) / voices
        return out * 1.4

    # --- инструменты ---
    def kick(self, dur=0.34):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = 48.0 + 110.0 * np.exp(-t * 32.0)          # питч-свип сверху вниз
        phase = 2 * np.pi * np.cumsum(f) / SR
        body = np.sin(phase) * np.exp(-t * 6.5)
        click = np.exp(-t * 130.0) * np.sin(2 * np.pi * 1300 * t) * 0.45
        return body + click

    def bass(self, root_midi, dur):
        n = int(dur * SR)
        freq = midi_to_freq(root_midi)
        saw = self.saw(freq, n)
        sub = np.sin(2 * np.pi * (freq / 2.0) * np.arange(n) / SR)  # суб-октава
        sig = 0.5 * saw + 0.75 * sub
        sig = self.lowpass(sig, 700.0)
        return sig * self.pluck_env(n, attack=0.004, decay=dur * 0.55)

    def pad(self, notes, dur):
        n = int(dur * SR)
        out = np.zeros((n, 2))
        for m in notes:
            out += self.supersaw(midi_to_freq(m), n, detune=0.015, voices=7)
        out = self.lowpass(out, 2600.0)
        return out * self.pad_env(n, attack=0.3, release=0.35)[:, None] / len(notes)

    def stab(self, notes, dur):
        n = int(dur * SR)
        out = np.zeros((n, 2))
        for m in notes:
            out += self.supersaw(midi_to_freq(m + 12), n, detune=0.02, voices=6)
        out = self.lowpass(out, 4200.0)
        return out * self.pluck_env(n, attack=0.003, decay=dur * 0.5)[:, None] / len(notes)

    def arp(self, midi, dur):
        n = int(dur * SR)
        s = self.supersaw(midi_to_freq(midi), n, detune=0.02, voices=5)
        s = self.lowpass(s, 3600.0)
        return s * self.pluck_env(n, attack=0.002, decay=dur * 0.5)[:, None]

    def clap(self, dur=0.26):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = self.rng.standard_normal((n, 2))
        env = np.exp(-t * 16.0)[:, None]
        return self.lowpass(noise * env, 5500.0) * 0.8

    def hat(self, dur=0.05, is_open=False):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = np.diff(self.rng.standard_normal(n), prepend=0.0)  # грубый ВЧ
        env = np.exp(-t * (16.0 if is_open else 45.0))
        return noise * env

    def crash(self, dur=1.6):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = self.rng.standard_normal((n, 2))
        return self.lowpass(noise * np.exp(-t * 2.8)[:, None], 9000.0) * 0.7

    def riser(self, dur):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = self.rng.standard_normal((n, 2))
        env = ((t / dur) ** 2)[:, None]  # крещендо к дропу
        return self.lowpass(noise, 8000.0) * env


# ----------------------------------------------------------------------------
# эффекты на шине
# ----------------------------------------------------------------------------
def ping_pong_delay(x, delay_s, feedback=0.45, mix=0.33, taps=12):
    """Стерео-дилей с перебросом каналов — фирменное «эхо» арпеджио."""
    d = int(delay_s * SR)
    if d <= 0:
        return x
    wet = np.zeros_like(x)
    cur = x.copy()
    for k in range(1, taps):
        cur = np.roll(cur, d, axis=0)
        cur[:d] = 0.0
        cur = cur[:, ::-1].copy()  # L<->R на каждом повторе
        wet += (feedback ** k) * cur
    return x + mix * wet


# ----------------------------------------------------------------------------
# аранжировка
# ----------------------------------------------------------------------------
# (имя секции, число тактов, активные элементы)
SECTIONS = [
    ("intro",  8, {"kick", "hat", "bass"}),
    ("build1", 8, {"kick", "hat", "bass", "pad", "arp", "clap"}),
    ("break",  8, {"pad", "arp"}),                                  # брейкдаун без кика
    ("build2", 4, {"kick", "hat", "pad", "arp", "clap", "riser"}),  # билд-ап + райзер
    ("drop",  16, {"kick", "hat", "bass", "pad", "arp", "stab", "clap", "crash"}),
    ("outro",  8, {"kick", "hat", "bass"}),
]


def mix_in(buf, sig, start, pan=0.5, gain=1.0):
    """Подмешать сигнал в стерео-буфер. mono -> панорама, stereo -> как есть."""
    n = sig.shape[0]
    end = start + n
    if start >= buf.shape[0]:
        return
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

    drums = np.zeros((total, 2))   # без сайдчейна
    mel = np.zeros((total, 2))     # бас+пэд+стаб, под сайдчейн
    arp_bus = np.zeros((total, 2)) # арп отдельно — под дилей, потом в mel
    fx = np.zeros((total, 2))      # райзер/крэш

    kick_starts = []
    gbar = 0  # сквозной номер такта (для аккорда)

    for name, nbars, active in SECTIONS:
        for _ in range(nbars):
            base = int(gbar * bar * SR)
            _, root, chord = PROGRESSION[gbar % len(PROGRESSION)]

            if "kick" in active:
                for b in range(4):
                    s = base + int(b * beat * SR)
                    mix_in(drums, syn.kick(), s, gain=0.95)
                    kick_starts.append(s)

            if "clap" in active:
                for b in (1, 3):  # бэкбит на 2 и 4
                    mix_in(drums, syn.clap(), base + int(b * beat * SR), gain=0.5)

            if "hat" in active:
                for b in range(4):  # закрытый хэт на офф-битах
                    s = base + int((b + 0.5) * beat * SR)
                    pan = 0.5 + 0.12 * (syn.rng.random() - 0.5) * 2
                    mix_in(drums, syn.hat(), s, pan=pan, gain=0.3)
                # открытый хэт на последнем офф-бите такта
                mix_in(drums, syn.hat(0.2, is_open=True),
                       base + int(3.5 * beat * SR), gain=0.22)

            if "bass" in active:
                for b in range(4):  # роллинг-бас на офф-битах
                    s = base + int((b + 0.5) * beat * SR)
                    mix_in(mel, syn.bass(root, beat * 0.5 * 0.95), s, gain=0.8)

            if "pad" in active:
                mix_in(mel, syn.pad(chord, bar), base, gain=0.45)

            if "stab" in active:
                for b in range(4):
                    mix_in(mel, syn.stab(chord, beat * 0.9),
                           base + int(b * beat * SR), gain=0.4)

            if "arp" in active:
                seq = chord + [m + 12 for m in chord]  # тоны аккорда в 1.5 октавы
                for i in range(16):  # 16-е ноты
                    m = seq[i % len(seq)] + 12  # арп на октаву выше для яркости
                    s = base + int(i * (beat / 4.0) * SR)
                    mix_in(arp_bus, syn.arp(m, beat / 4.0 * 0.9), s, gain=0.32)

            if "riser" in active and _ == 0:  # один райзер на всю секцию build2
                mix_in(fx, syn.riser(nbars * bar), base, gain=0.4)

            if "crash" in active and _ == 0:  # крэш в начале дропа
                mix_in(fx, syn.crash(), base, gain=0.6)

            gbar += 1

    # арп через пинг-понг дилей -> в мелодическую шину
    mel += ping_pong_delay(arp_bus, beat * 0.75, feedback=0.42, mix=0.3)

    # сайдчейн: провал громкости мелодической шины на каждом кике
    if kick_starts:
        env = np.ones(total)
        dl = int(beat * SR)
        te = np.arange(dl) / SR
        duck = 0.22 + 0.78 * (1.0 - np.exp(-te * 11.0))
        for ks in kick_starts:
            e = min(ks + dl, total)
            env[ks:e] = np.minimum(env[ks:e], duck[:e - ks])
        mel *= env[:, None]

    master = drums + mel + fx

    # нормализация + мягкий лимитер
    peak = np.max(np.abs(master))
    if peak > 0:
        master /= peak
    master = np.tanh(master * 1.3) / np.tanh(1.3) * 0.97
    return master


def write_wav(path, audio):
    data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Генератор инструментального транса")
    ap.add_argument("--bpm", type=int, default=138, help="темп, BPM (по умолч. 138)")
    ap.add_argument("--seed", type=int, default=0, help="зерно ГСЧ для повторяемости")
    ap.add_argument("--out", default="trance.wav", help="путь к выходному WAV")
    args = ap.parse_args()

    audio = build_track(args.bpm, args.seed)
    write_wav(args.out, audio)
    dur = audio.shape[0] / SR
    print(f"OK: {args.out}  ({dur:.1f} c, {args.bpm} BPM, seed={args.seed})")


if __name__ == "__main__":
    main()
