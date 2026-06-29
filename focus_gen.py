#!/usr/bin/env python3
"""
Генератор фоновой музыки для программирования — тёплый lo-fi / downtempo без слов.

Ровный неброский грув, который не отвлекает: мягкий кик, Rhodes-аккорды
(FM-электропиано), тёплые аддитивные пэды, гладкий суб-бас, шейкер,
винил-хруст для уюта и редкая ненавязчивая мелодия-маллет. Никаких резких
билдов и дропов — только спокойное развитие и лёгкий ревер.

Низкоуровневые утилиты (фильтр, ревер, дилей, микс) переиспользуются из
trance_gen.py — этот модуль добавляет «тёплые» тембры и расслабленную форму.

Зависимости: numpy
Запуск (из каталога репозитория):
    python3 focus_gen.py                       # focus.wav, ~8 мин, 85 BPM
    python3 focus_gen.py --bpm 80 --seed 3
    python3 focus_gen.py --out coding.wav
"""

import argparse
import gc
import wave

import numpy as np

from trance_gen import SR, midi_to_freq, mix_in, reverb_wet, Synth

# Аккорды (тёплые септаккорды в до-мажоре/ля-миноре): имя -> (бас, аккорд Rhodes, пэд).
CHORDS = {
    "Cmaj7": (36, [48, 52, 55, 59], [55, 59, 64]),
    "Dm7":   (38, [50, 53, 57, 60], [53, 57, 60]),
    "Em7":   (40, [52, 55, 59, 62], [55, 59, 62]),
    "Fmaj7": (41, [53, 57, 60, 64], [57, 60, 64]),
    "G7":    (43, [50, 53, 55, 59], [53, 59, 62]),
    "Am7":   (45, [48, 52, 55, 57], [52, 55, 60]),
}

# Четыре прогрессии — каждая «минута» идёт по своей, чтобы гармония не приедалась.
PROG_A = ["Dm7", "G7", "Cmaj7", "Am7"]     # ii–V–I–vi
PROG_B = ["Fmaj7", "Em7", "Dm7", "Cmaj7"]  # нисходящая, мечтательная
PROG_C = ["Cmaj7", "Am7", "Fmaj7", "G7"]   # I–vi–IV–V
PROG_D = ["Am7", "Em7", "Fmaj7", "G7"]     # vi–iii–IV–V, с лёгкой тоской

# Две редкие мелодии-маллета (до-мажорная пентатоника, много пауз). (MIDI|None, доли).
MOTIF_A = [
    (None, 2), (79, 1), (81, 1),
    (76, 2), (None, 2),
    (74, 1), (72, 1), (None, 2),
    (None, 4),
    (81, 1), (79, 1), (76, 2),
    (None, 2), (72, 2),
    (74, 2), (76, 2),
    (None, 4),
]
MOTIF_B = [
    (72, 2), (76, 2),
    (None, 2), (74, 2),
    (79, 1), (76, 1), (72, 2),
    (None, 4),
    (81, 2), (79, 2),
    (76, 1), (74, 1), (None, 2),
    (72, 2), (69, 2),
    (None, 4),
]


class ChillSynth:
    """Тёплые тембры для фоновой музыки."""

    def __init__(self, bpm, seed):
        self.rng = np.random.default_rng(seed)
        self.bpm = bpm
        self.beat = 60.0 / bpm
        self.bar = 4 * self.beat

    # --- Rhodes (FM-электропиано) ---
    def rhodes(self, midi, dur):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = midi_to_freq(midi)
        amp = np.exp(-t * 1.8) * (1.0 - np.exp(-t * 120.0))  # быстрая атака, долгий спад
        out = np.zeros((n, 2))
        for ch, det in ((0, -0.003), (1, 0.003)):  # лёгкий хорус-разброс по каналам
            fd = f * (1.0 + det)
            idx = 3.0 * np.exp(-t * 14.0) + 0.4           # «колокольная» атака тембра
            car = np.sin(2 * np.pi * fd * t + idx * np.sin(2 * np.pi * fd * t))
            out[:, ch] = car
        out *= amp[:, None]
        return Synth.lowpass(out, 3500.0) * 0.5

    def rhodes_chord(self, notes, dur):
        out = None
        for m in notes:
            s = self.rhodes(m, dur)
            out = s if out is None else out + s
        return out / len(notes)

    # --- тёплый аддитивный пэд ---
    def pad(self, notes, dur):
        n = int(dur * SR)
        t = np.arange(n) / SR
        out = np.zeros((n, 2))
        for m in notes:
            f = midi_to_freq(m)
            for h, a in ((1, 1.0), (2, 0.3), (3, 0.12)):
                ph = 2 * np.pi * f * h * t
                out[:, 0] += np.sin(ph * (1 - 0.0008)) * a
                out[:, 1] += np.sin(ph * (1 + 0.0008)) * a
        out = Synth.lowpass(out, 2000.0)
        env = Synth.ar_env(n, attack=0.6, release=0.9)
        return out * env[:, None] / (len(notes) * 1.4)

    # --- гладкий суб-бас ---
    def sub(self, midi, dur):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = midi_to_freq(midi)
        sig = np.sin(2 * np.pi * f * t) + 0.2 * np.sin(2 * np.pi * 2 * f * t)
        env = Synth.ar_env(n, attack=0.02, release=0.1)
        return Synth.lowpass(sig, 450.0) * env * 0.7

    # --- мягкий кик без щелчка ---
    def kick(self, dur=0.4):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = 44.0 + 55.0 * np.exp(-t * 24.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        return np.sin(ph) * np.exp(-t * 9.0) * 0.8

    # --- лёгкий рим/снэр на бэкбит ---
    def rim(self, dur=0.13):
        n = int(dur * SR)
        t = np.arange(n) / SR
        tone = np.sin(2 * np.pi * 330 * t) * np.exp(-t * 45.0)
        noise = self.rng.standard_normal(n) * np.exp(-t * 55.0) * 0.4
        return (tone + noise) * 0.45

    # --- мягкий шейкер ---
    def shaker(self, dur=0.08):
        n = int(dur * SR)
        t = np.arange(n) / SR
        noise = np.diff(self.rng.standard_normal(n), prepend=0.0)
        sig = noise * np.exp(-t * 32.0)
        return Synth.lowpass(sig, 3500.0) * 0.4  # тёмный мягкий «тс», не шип

    # --- маллет/калимба (мелодия) ---
    def mallet(self, midi, dur):
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = midi_to_freq(midi)
        sig = (np.sin(2 * np.pi * f * t)
               + 0.5 * np.sin(2 * np.pi * 2 * f * t)
               + 0.22 * np.sin(2 * np.pi * 3 * f * t))
        env = np.exp(-t * 5.0) * (1.0 - np.exp(-t * 200.0))
        return Synth.lowpass(sig * env, 4500.0) * 0.4

    # --- винил-хруст + лёгкий шипящий фон (общий уровень задаётся снаружи) ---
    def crackle(self, dur):
        n = int(dur * SR)
        out = np.zeros(n)
        k = int(dur * 45)  # редкие щелчки
        idx = self.rng.integers(0, n, k)
        out[idx] = self.rng.standard_normal(k) * self.rng.random(k)
        out = Synth.lowpass(out, 4500.0) * 0.16
        hiss = Synth.lowpass(self.rng.standard_normal(n), 5000.0) * 0.012
        return out + hiss


# Пять «минут», каждая со своим характером (прогрессия / мелодия / слои).
# (имя, число тактов, активные слои, прогрессия, мелодия|None). ~105 тактов ≈ 5 мин @85.
SECTIONS = [
    ("m1-groove",  21, {"pad", "crackle", "sub", "kick", "rim", "hat", "rhodes"}, PROG_A, None),
    ("m2-melody",  21, {"pad", "crackle", "sub", "kick", "rim", "hat", "rhodes", "mallet"}, PROG_A, MOTIF_A),
    ("m3-breathe", 21, {"pad", "crackle", "sub", "rhodes", "mallet"}, PROG_B, MOTIF_B),
    ("m4-groove",  21, {"pad", "crackle", "sub", "kick", "rim", "hat", "rhodes", "mallet"}, PROG_C, MOTIF_B),
    ("m5-resolve", 13, {"pad", "crackle", "sub", "kick", "rim", "hat", "rhodes"}, PROG_D, None),
    ("m5-fade",     8, {"pad", "crackle", "sub", "rhodes"}, PROG_A, None),
]

SWING = 0.12  # доля свинга для офф-бит шейкера


def tame_low(x, freq=150.0, gain_db=-5.0):
    """Мягкий лоу-шелф: убирает гул/бубнёж в самом низу, не трогая бас целиком."""
    g = 10.0 ** (gain_db / 20.0)
    f = np.fft.rfftfreq(x.shape[0], 1.0 / SR)
    H = (1.0 - (1.0 - g) / (1.0 + (f / freq) ** 2)).astype(np.float32)
    out = np.empty_like(x)
    for c in range(2):
        out[:, c] = np.fft.irfft(np.fft.rfft(x[:, c]) * H, n=x.shape[0])
    return out


def build_track(bpm, seed, minutes=8.0, noise=0.25):
    syn = ChillSynth(bpm, seed)
    beat, bar = syn.beat, syn.bar

    # пропорционально сжать/растянуть форму под целевую длину (минимум 2 такта на секцию)
    base_total = sum(s[1] for s in SECTIONS)
    target_bars = max(8, round(minutes * 60.0 / bar))
    scale = target_bars / base_total
    sections = [(name, max(2, round(nb * scale)), active, prog, motif)
                for name, nb, active, prog, motif in SECTIONS]

    total_bars = sum(s[1] for s in sections)
    total = int(total_bars * bar * SR) + int(3.0 * SR)

    drums = np.zeros((total, 2), dtype=np.float32)
    mel = np.zeros((total, 2), dtype=np.float32)
    tex = np.zeros((total, 2), dtype=np.float32)      # текстура (хруст) — без сайдчейна
    rev_send = np.zeros((total, 2), dtype=np.float32)

    kick_starts = []
    gbar = 0

    def place_motif(base_bar, nbars, synth_fn, gain, rev_amt, motif):
        tb = 0.0
        total_b = nbars * 4
        while tb < total_b:
            for midi, beats in motif:
                if tb >= total_b:
                    break
                if midi is not None:
                    s = int((base_bar * bar + tb * beat) * SR)
                    sig = synth_fn(midi, beats * beat * 0.9)
                    mix_in(mel, sig, s, gain=gain)
                    mix_in(rev_send, sig, s, gain=gain * rev_amt)
                tb += beats

    for name, nbars, active, prog, motif in sections:
        base_bar = gbar

        if "crackle" in active:
            mix_in(tex, syn.crackle(nbars * bar), int(base_bar * bar * SR), gain=noise)
        if "mallet" in active and motif is not None:
            place_motif(base_bar, nbars, syn.mallet, gain=0.5, rev_amt=0.6, motif=motif)

        for lb in range(nbars):
            base = int(gbar * bar * SR)
            root, voicing, padnotes = CHORDS[prog[lb % len(prog)]]

            if "kick" in active:
                for b in (0, 2):  # мягкий кик на 1 и 3
                    s = base + int(b * beat * SR)
                    mix_in(drums, syn.kick(), s, gain=0.7)
                    kick_starts.append(s)

            if "rim" in active:
                for b in (1, 3):  # бэкбит на 2 и 4
                    mix_in(drums, syn.rim(), base + int(b * beat * SR), gain=0.5)

            if "hat" in active:
                for b in range(4):  # мягкий шейкер только на офф-битах, со свингом
                    pos = b + 0.5 + SWING * 0.5
                    pan = 0.5 + 0.1 * (syn.rng.random() - 0.5) * 2
                    mix_in(drums, syn.shaker(), base + int(pos * beat * SR), pan=pan, gain=0.12)

            if "sub" in active:  # одна ровная нота на такт, без накопления хвостов
                mix_in(mel, syn.sub(root, bar * 0.96), base, gain=0.45)

            if "pad" in active:
                mix_in(mel, syn.pad(padnotes, bar), base, gain=0.35)
                mix_in(rev_send, syn.pad(padnotes, bar), base, gain=0.35 * 0.45)

            if "rhodes" in active:
                ch = syn.rhodes_chord(voicing, beat * 2.4)        # на счёт 1, тянется
                mix_in(mel, ch, base, gain=0.4)
                mix_in(rev_send, ch, base, gain=0.4 * 0.4)
                ch2 = syn.rhodes_chord(voicing, beat * 1.4)       # синкопа на «и» 3-й доли
                s2 = base + int(2.5 * beat * SR)
                mix_in(mel, ch2, s2, gain=0.28)
                mix_in(rev_send, ch2, s2, gain=0.28 * 0.4)

            gbar += 1

    # лёгкий сайдчейн: едва заметный «пульс» мелодики под кик
    if kick_starts:
        env = np.ones(total, dtype=np.float32)
        dl = int(beat * 0.8 * SR)
        te = np.arange(dl) / SR
        duck = (0.78 + 0.22 * (1.0 - np.exp(-te * 14.0))).astype(np.float32)
        for ks in kick_starts:
            e = min(ks + dl, total)
            env[ks:e] = np.minimum(env[ks:e], duck[:e - ks])
        mel *= env[:, None]

    wet = reverb_wet(rev_send)
    del rev_send
    gc.collect()

    master = drums + mel + tex + 0.6 * wet
    del drums, mel, tex, wet
    gc.collect()

    master = tame_low(master, freq=150.0, gain_db=-5.0)  # убрать бубнёж в низах

    # фейд-ин/аут — мягкий заход и уход (короче для коротких треков)
    dur_s = total / SR
    fi = int(min(4.0, dur_s * 0.08) * SR)
    fo = int(min(8.0, dur_s * 0.15) * SR)
    master[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    master[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    # тёплый мастер: лёгкий лимитер без подъёма верха
    peak = float(np.max(np.abs(master)))
    if peak > 0:
        master /= peak
    master = np.tanh(master * 1.4) / np.tanh(1.4) * 0.92
    return master


def write_wav(path, audio):
    data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Генератор фоновой lo-fi музыки для работы")
    ap.add_argument("--bpm", type=int, default=85, help="темп, BPM (по умолч. 85)")
    ap.add_argument("--seed", type=int, default=0, help="зерно ГСЧ для вариаций")
    ap.add_argument("--minutes", type=float, default=5.0, help="длина трека в минутах")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="уровень винил-хруста/шипа, 0..1 (по умолч. 0 — выключен)")
    ap.add_argument("--out", default="focus.wav", help="путь к выходному WAV")
    args = ap.parse_args()

    audio = build_track(args.bpm, args.seed, args.minutes, args.noise)
    write_wav(args.out, audio)
    dur = audio.shape[0] / SR
    print(f"OK: {args.out}  ({dur / 60:.1f} мин, {args.bpm} BPM, seed={args.seed})")


if __name__ == "__main__":
    main()
