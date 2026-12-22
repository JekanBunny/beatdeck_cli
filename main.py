#!/usr/bin/env python3
"""
DeckBeat — вибрация контроллера Steam Deck / Linux в такт системному звуку.

Работает без sudo (если у пользователя есть доступ к /dev/input/event* через uaccess,
как на SteamOS и Bazzite). Захватывает системный звук через PipeWire/PulseAudio
(`parec --device=@DEFAULT_MONITOR@`), автоматически подстраивается под громкость
и темп (BPM) музыки и отправляет тактильные импульсы через Linux evdev FF_RUMBLE.
"""

from __future__ import annotations

import argparse
import collections
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import evdev
import numpy as np
from evdev import InputDevice, ecodes, ff


SAMPLE_RATE = 48000
FFT_SIZE = 2048
HOP_SIZE = 512  # ~10.7 мс при 48 кГц
BYTES_PER_SAMPLE = 4  # float32le
SILENCE_RMS = 0.0018

BASS_RANGE = (35.0, 145.0)
MID_RANGE = (145.0, 4200.0)


@dataclass
class BeatResult:
    triggered: bool
    strong: int       # 0..65535 (низкочастотный мотор)
    weak: int         # 0..65535 (высокочастотный мотор)
    duration_ms: int
    bass_energy: float
    mid_energy: float
    flux: float
    threshold: float
    bpm: float | None
    kind: str         # "kick", "snare", "cont", ""


def list_rumble_devices() -> list[InputDevice]:
    """Возвращает все доступные устройства с поддержкой FF_RUMBLE."""
    found: list[InputDevice] = []
    for path in sorted(evdev.list_devices()):
        try:
            dev = InputDevice(path)
            caps = dev.capabilities()
            if ecodes.EV_FF in caps and ecodes.FF_RUMBLE in caps.get(ecodes.EV_FF, []):
                found.append(dev)
            else:
                dev.close()
        except OSError:
            continue
    return found


def pick_rumble_device(explicit_path: str | None = None) -> InputDevice:
    """Выбирает лучший контроллер с вибрацией (предпочитая Steam Deck / Xbox pad)."""
    if explicit_path:
        dev = InputDevice(explicit_path)
        caps = dev.capabilities()
        if ecodes.EV_FF not in caps or ecodes.FF_RUMBLE not in caps.get(ecodes.EV_FF, []):
            dev.close()
            raise RuntimeError(f"Устройство {explicit_path} ({dev.name}) не поддерживает FF_RUMBLE.")
        return dev

    devices = list_rumble_devices()
    if not devices:
        raise RuntimeError(
            "Контроллер с поддержкой FF_RUMBLE не найден.\n"
            "Проверьте, что Steam запущен / контроллер активен, "
            "и у вас есть права на /dev/input/event* (или укажите --device)."
        )

    def score(dev: InputDevice) -> int:
        name = dev.name.lower()
        if "microsoft x-box 360" in name or "xbox" in name:
            return 3
        if "steam" in name or "valve" in name:
            return 2
        return 1

    devices.sort(key=score, reverse=True)
    chosen = devices[0]
    for other in devices[1:]:
        other.close()
    return chosen


class RumbleController:
    """Потокобезопасное управление вибрацией через evdev FF_RUMBLE с переиспользованием слота."""

    def __init__(self, device: InputDevice, intensity: float = 1.0) -> None:
        self.device = device
        self.intensity = max(0.05, min(2.5, intensity))
        self._effect_id: int = -1
        self._lock = threading.Lock()
        self._active_until = 0.0
        self._last_update = 0.0
        self._closed = False

    @property
    def name(self) -> str:
        return f"{self.device.name} ({self.device.path})"

    def _upload_and_play(self, strong: int, weak: int, duration_ms: int) -> None:
        strong = max(0, min(0xFFFF, int(strong * self.intensity)))
        weak = max(0, min(0xFFFF, int(weak * self.intensity)))
        duration_ms = max(20, min(1000, int(duration_ms)))

        if strong == 0 and weak == 0:
            self.stop()
            return

        rumble = ff.Rumble(strong_magnitude=strong, weak_magnitude=weak)
        effect = ff.Effect(
            ecodes.FF_RUMBLE,
            self._effect_id,
            0,
            ff.Trigger(0, 0),
            ff.Replay(duration_ms, 0),
            ff.EffectType(ff_rumble_effect=rumble),
        )
        new_id = self.device.upload_effect(effect)
        self._effect_id = new_id
        self.device.write(ecodes.EV_FF, self._effect_id, 1)
        now = time.monotonic()
        self._last_update = now
        self._active_until = now + duration_ms / 1000.0

    def trigger(self, strong: int, weak: int, duration_ms: int, min_interval: float = 0.018) -> None:
        with self._lock:
            if self._closed:
                return
            now = time.monotonic()
            if now - self._last_update < min_interval:
                return
            try:
                self._upload_and_play(strong, weak, duration_ms)
            except OSError:
                # На случай переподключения контроллера сбросим слот
                self._effect_id = -1

    def stop(self) -> None:
        with self._lock:
            if self._closed or self._effect_id < 0:
                return
            try:
                self.device.write(ecodes.EV_FF, self._effect_id, 0)
            except OSError:
                pass
            self._active_until = 0.0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._effect_id >= 0:
                try:
                    self.device.write(ecodes.EV_FF, self._effect_id, 0)
                except OSError:
                    pass
                try:
                    self.device.erase_effect(self._effect_id)
                except OSError:
                    pass
                self._effect_id = -1
            try:
                self.device.close()
            except OSError:
                pass

    def run_self_test(self) -> None:
        print(f"Тест вибрации на: {self.name}")
        print("  1/3 Сильный мотор (бас)...")
        self.trigger(0xB000, 0, 260, min_interval=0.0)
        time.sleep(0.45)
        print("  2/3 Слабый мотор (снейр/верха)...")
        self.trigger(0, 0xD000, 260, min_interval=0.0)
        time.sleep(0.45)
        print("  3/3 Двойной ритмичный удар (как кик-бас)...")
        for _ in range(3):
            self.trigger(0xD000, 0x6000, 75, min_interval=0.0)
            time.sleep(0.32)
        self.stop()
        print("Тест завершён!")


class BeatDetector:
    """Адаптивный FFT + Spectral Flux анализатор ритма для музыки и игр."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        fft_size: int = FFT_SIZE,
        sensitivity: float = 1.35,
        mode: str = "beat",
    ) -> None:
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.sensitivity = max(0.4, min(3.5, sensitivity))
        self.mode = mode

        self._ring = np.zeros(fft_size, dtype=np.float32)
        self._window = np.hanning(fft_size).astype(np.float32)
        self._window_norm = float(np.sum(self._window)) or 1.0

        freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
        self._bass_mask = (freqs >= BASS_RANGE[0]) & (freqs <= BASS_RANGE[1])
        self._mid_mask = (freqs > MID_RANGE[0]) & (freqs <= MID_RANGE[1])

        self._prev_bass_mag = np.zeros(int(np.sum(self._bass_mask)), dtype=np.float32)
        self._prev_mid_mag = np.zeros(int(np.sum(self._mid_mask)), dtype=np.float32)

        # ~2 секунды истории для адаптивного порога и нормализации
        history_len = int(2.0 * sample_rate / HOP_SIZE)
        self._bass_flux_hist: collections.deque[float] = collections.deque(maxlen=history_len)
        self._mid_flux_hist: collections.deque[float] = collections.deque(maxlen=history_len)
        self._bass_energy_hist: collections.deque[float] = collections.deque(maxlen=history_len)
        self._mid_energy_hist: collections.deque[float] = collections.deque(maxlen=history_len)

        # История битов для оценки темпа (BPM)
        self._beat_times: collections.deque[float] = collections.deque(maxlen=14)
        self._last_beat_time = 0.0
        self._last_snare_time = 0.0
        self._prev_bass_flux = 0.0

        # Огибающая для режима continuous
        self._env_strong = 0.0
        self._env_weak = 0.0
        self._bpm: float | None = None

    def _update_bpm(self, now: float) -> None:
        if self._beat_times:
            dt = now - self._beat_times[-1]
            if dt > 2.2:
                # Долгая пауза — сбрасываем темп
                self._beat_times.clear()
                self._bpm = None
        self._beat_times.append(now)

        if len(self._beat_times) < 4:
            return
        intervals = np.diff(np.array(self._beat_times, dtype=np.float64))
        valid = intervals[(intervals >= 0.27) & (intervals <= 1.05)]
        if len(valid) >= 3:
            median_ibi = float(np.median(valid))
            bpm = 60.0 / median_ibi
            if 55.0 <= bpm <= 220.0:
                if self._bpm is None:
                    self._bpm = bpm
                else:
                    self._bpm = 0.75 * self._bpm + 0.25 * bpm

    def _adaptive_cooldown(self) -> float:
        if self._bpm is None:
            return 0.165
        ibi = 60.0 / self._bpm
        # ~45% от длительности такта: не теряет быстрые бочки и не двоит медленные
        return max(0.135, min(0.32, 0.45 * ibi))

    def process(self, chunk: np.ndarray, now: float | None = None) -> BeatResult:
        if now is None:
            now = time.monotonic()

        n = len(chunk)
        if n >= self.fft_size:
            self._ring[:] = chunk[-self.fft_size:]
        else:
            self._ring[:-n] = self._ring[n:]
            self._ring[-n:] = chunk

        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms < SILENCE_RMS:
            # Тишина — плавно затухаем и не засоряем историю
            self._prev_bass_mag.fill(0.0)
            self._prev_mid_mag.fill(0.0)
            self._prev_bass_flux = 0.0
            self._env_strong *= 0.65
            self._env_weak *= 0.65
            return BeatResult(
                triggered=False,
                strong=0,
                weak=0,
                duration_ms=0,
                bass_energy=0.0,
                mid_energy=0.0,
                flux=0.0,
                threshold=0.0,
                bpm=self._bpm,
                kind="",
            )

        spec = np.abs(np.fft.rfft(self._ring * self._window)) / self._window_norm
        bass_mag = spec[self._bass_mask]
        mid_mag = spec[self._mid_mask]

        bass_energy = float(np.sqrt(np.mean(bass_mag * bass_mag)))
        mid_energy = float(np.sqrt(np.mean(mid_mag * mid_mag)))

        # Полуволновое выпрямление разницы спектра (Spectral Flux)
        bass_flux = float(np.sum(np.maximum(0.0, bass_mag - self._prev_bass_mag)))
        mid_flux = float(np.sum(np.maximum(0.0, mid_mag - self._prev_mid_mag)))

        self._prev_bass_mag = bass_mag.copy()
        self._prev_mid_mag = mid_mag.copy()

        self._bass_flux_hist.append(bass_flux)
        self._mid_flux_hist.append(mid_flux)
        self._bass_energy_hist.append(bass_energy)
        self._mid_energy_hist.append(mid_energy)

        # Прогрев истории (~0.25 с)
        if len(self._bass_flux_hist) < 20:
            self._prev_bass_flux = bass_flux
            return BeatResult(
                triggered=False,
                strong=0,
                weak=0,
                duration_ms=0,
                bass_energy=bass_energy,
                mid_energy=mid_energy,
                flux=bass_flux,
                threshold=0.0,
                bpm=self._bpm,
                kind="",
            )

        bf_arr = np.fromiter(self._bass_flux_hist, dtype=np.float32)
        mf_arr = np.fromiter(self._mid_flux_hist, dtype=np.float32)
        be_arr = np.fromiter(self._bass_energy_hist, dtype=np.float32)
        me_arr = np.fromiter(self._mid_energy_hist, dtype=np.float32)

        bass_thresh = max(0.0045, float(np.mean(bf_arr) + self.sensitivity * np.std(bf_arr)))
        mid_thresh = max(0.012, float(np.mean(mf_arr) + (self.sensitivity + 0.55) * np.std(mf_arr)))

        bass_ref = max(0.008, float(np.percentile(be_arr, 92)))
        mid_ref = max(0.004, float(np.percentile(me_arr, 92)))
        bass_norm = min(1.0, bass_energy / bass_ref)
        mid_norm = min(1.0, mid_energy / mid_ref)

        if self.mode == "continuous":
            # Плавное следование за басом и серединой + быстрая атака
            target_s = bass_norm ** 1.35
            target_w = (mid_norm ** 1.6) * 0.85
            self._env_strong = max(target_s, self._env_strong * 0.78)
            self._env_weak = max(target_w, self._env_weak * 0.72)

            # Отмечаем пики только для отображения BPM
            cooldown = self._adaptive_cooldown()
            is_kick = (
                bass_flux > bass_thresh
                and bass_flux >= self._prev_bass_flux * 0.9
                and (now - self._last_beat_time) >= cooldown
            )
            if is_kick:
                self._last_beat_time = now
                self._update_bpm(now)
                self._env_strong = min(1.0, max(self._env_strong, 0.55 + 0.45 * bass_norm))

            self._prev_bass_flux = bass_flux
            strong_val = int(self._env_strong * 0xFFFF) if self._env_strong > 0.08 else 0
            weak_val = int(self._env_weak * 0xFFFF) if self._env_weak > 0.08 else 0
            return BeatResult(
                triggered=is_kick,
                strong=strong_val,
                weak=weak_val,
                duration_ms=75,
                bass_energy=bass_energy,
                mid_energy=mid_energy,
                flux=bass_flux,
                threshold=bass_thresh,
                bpm=self._bpm,
                kind="cont" if (strong_val or weak_val) else "",
            )

        # --- Режим BEAT: чёткие ритмичные импульсы ---
        cooldown = self._adaptive_cooldown()
        dt_beat = now - self._last_beat_time
        dt_snare = now - self._last_snare_time

        is_kick = (
            dt_beat >= cooldown
            and bass_flux > bass_thresh
            and (bass_flux > 1.2 * bass_thresh or bass_flux >= self._prev_bass_flux)
            and bass_norm > 0.25
        )

        # Дополнительный акцент на малый барабан / хлопки (работает слабый мотор)
        is_snare = (
            not is_kick
            and dt_snare >= max(0.14, cooldown * 0.85)
            and dt_beat >= 0.09
            and mid_flux > mid_thresh
            and mid_norm > 0.42
        )

        self._prev_bass_flux = bass_flux

        if is_kick:
            self._last_beat_time = now
            self._update_bpm(now)
            # Сила удара адаптируется относительно локального пика композиции
            punch = min(1.0, max(0.32, (bass_flux / (bass_thresh * 1.85)) * 0.65 + bass_norm * 0.45))
            strong_val = int(punch * 0xFFFF)
            weak_val = int(min(0.65, mid_norm * 0.55) * 0xFFFF)
            duration_ms = int(42 + punch * 48)  # 42..90 мс — упругий и чёткий отклик LRA
            return BeatResult(
                triggered=True,
                strong=strong_val,
                weak=weak_val,
                duration_ms=duration_ms,
                bass_energy=bass_energy,
                mid_energy=mid_energy,
                flux=bass_flux,
                threshold=bass_thresh,
                bpm=self._bpm,
                kind="kick",
            )

        if is_snare:
            self._last_snare_time = now
            snap = min(1.0, max(0.25, mid_norm * 0.85))
            return BeatResult(
                triggered=True,
                strong=int(snap * 0.18 * 0xFFFF),
                weak=int(snap * 0.85 * 0xFFFF),
                duration_ms=34,
                bass_energy=bass_energy,
                mid_energy=mid_energy,
                flux=bass_flux,
                threshold=bass_thresh,
                bpm=self._bpm,
                kind="snare",
            )

        return BeatResult(
            triggered=False,
            strong=0,
            weak=0,
            duration_ms=0,
            bass_energy=bass_energy,
            mid_energy=mid_energy,
            flux=bass_flux,
            threshold=bass_thresh,
            bpm=self._bpm,
            kind="",
        )


def list_audio_sources() -> str:
    if shutil.which("pactl"):
        try:
            out = subprocess.check_output(
                ["pactl", "list", "short", "sources"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return out.strip()
        except (subprocess.SubprocessError, OSError):
            pass
    return "(pactl недоступен)"


def render_bar(ratio: float, width: int = 16) -> str:
    ratio = max(0.0, min(1.0, ratio))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


def print_status_line(res: BeatResult, flash_frames: int) -> None:
    if res.threshold > 0:
        flux_ratio = min(1.0, res.flux / (res.threshold * 2.0))
    else:
        flux_ratio = 0.0
    strong_ratio = res.strong / 0xFFFF
    weak_ratio = res.weak / 0xFFFF

    bpm_str = f"{res.bpm:5.1f}" if res.bpm is not None else "  ---"
    dot = "●" if flash_frames > 0 else "○"
    tag = f"{res.kind.upper():<5}" if flash_frames > 0 else "     "

    line = (
        f"\r{dot} {tag} | BPM:{bpm_str} "
        f"| Бас:{render_bar(flux_ratio, 12)} "
        f"| L:{render_bar(strong_ratio, 8)} R:{render_bar(weak_ratio, 8)} "
    )
    sys.stdout.write(line)
    sys.stdout.flush()


def run_parec_loop(
    source: str,
    detector: BeatDetector,
    rumble: RumbleController,
    quiet: bool,
    stop_event: threading.Event,
) -> None:
    cmd = [
        "parec",
        f"--device={source}",
        "--raw",
        "--format=float32le",
        f"--rate={SAMPLE_RATE}",
        "--channels=1",
        "--latency-msec=15",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    chunk_bytes = HOP_SIZE * BYTES_PER_SAMPLE
    flash_frames = 0
    last_kind = ""
    last_strong = 0
    last_weak = 0
    last_draw = 0.0
    min_rumble_interval = 0.032 if detector.mode == "continuous" else 0.018

    try:
        assert proc.stdout is not None
        while not stop_event.is_set():
            data = proc.stdout.read(chunk_bytes)
            if not data:
                break
            # Выравниваем по границе float32
            usable = len(data) - (len(data) % BYTES_PER_SAMPLE)
            if usable <= 0:
                continue
            chunk = np.frombuffer(data[:usable], dtype=np.float32)
            now = time.monotonic()
            res = detector.process(chunk, now)

            if detector.mode == "continuous":
                if res.strong > 0 or res.weak > 0:
                    rumble.trigger(res.strong, res.weak, res.duration_ms, min_interval=min_rumble_interval)
                else:
                    rumble.stop()
                if res.triggered:
                    flash_frames = 6
                    last_kind = "beat"
                last_strong, last_weak = res.strong, res.weak
            elif res.triggered:
                rumble.trigger(res.strong, res.weak, res.duration_ms, min_interval=min_rumble_interval)
                flash_frames = 7
                last_kind = res.kind
                last_strong, last_weak = res.strong, res.weak

            if not quiet and (now - last_draw) >= 0.033:
                display = BeatResult(
                    triggered=flash_frames > 0,
                    strong=last_strong if (flash_frames > 0 or detector.mode == "continuous") else 0,
                    weak=last_weak if (flash_frames > 0 or detector.mode == "continuous") else 0,
                    duration_ms=res.duration_ms,
                    bass_energy=res.bass_energy,
                    mid_energy=res.mid_energy,
                    flux=res.flux,
                    threshold=res.threshold,
                    bpm=res.bpm,
                    kind=last_kind if flash_frames > 0 else "",
                )
                print_status_line(display, flash_frames)
                if flash_frames > 0:
                    flash_frames -= 1
                last_draw = now
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.returncode not in (0, -signal.SIGTERM, -signal.SIGKILL, None) and not stop_event.is_set():
            err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
            if err:
                print(f"\nОшибка parec: {err}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DeckBeat — вибрация Steam Deck / Linux в такт музыке и звукам."
    )
    p.add_argument("--list", action="store_true", help="Показать контроллеры с вибрацией и аудиоисточники.")
    p.add_argument("--test", action="store_true", help="Проверить вибрацию коротким тестом и выйти.")
    p.add_argument(
        "--mode",
        choices=("beat", "continuous"),
        default="beat",
        help="Режим: beat (удары в такт, по умолчанию) или continuous (плавная волна по басу).",
    )
    p.add_argument(
        "--intensity",
        type=float,
        default=1.0,
        help="Множитель силы вибрации (0.1..2.5, по умолчанию 1.0).",
    )
    p.add_argument(
        "--sensitivity",
        type=float,
        default=1.35,
        help="Порог чувствительности (меньше = чаще срабатывает, больше = только сильные удары; по умолчанию 1.35).",
    )
    p.add_argument("--device", type=str, default=None, help="Путь к устройству ввода (например /dev/input/event7).")
    p.add_argument(
        "--source",
        type=str,
        default=None,
        help="Источник PipeWire/PulseAudio (по умолчанию @DEFAULT_MONITOR@ — системный звук).",
    )
    p.add_argument("--mic", action="store_true", help="Захватывать микрофон (@DEFAULT_SOURCE@) вместо системного звука.")
    p.add_argument("--quiet", action="store_true", help="Не рисовать живую шкалу в терминале.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.list:
        print("=== Устройства с поддержкой вибрации (FF_RUMBLE) ===")
        devs = list_rumble_devices()
        if not devs:
            print("  (не найдено)")
        for d in devs:
            print(f"  {d.path}  —  {d.name} (слотов эффектов: {d.ff_effects_count})")
            d.close()
        print("\n=== Аудиоисточники (PipeWire / PulseAudio) ===")
        print(list_audio_sources())
        return 0

    try:
        device = pick_rumble_device(args.device)
    except PermissionError:
        print(
            "Нет доступа к устройству вибрации. Проверьте права на /dev/input/event* "
            "(на Bazzite/SteamOS обычно работает без sudo из-под обычного пользователя)."
        )
        return 1
    except Exception as exc:
        print(f"Ошибка выбора устройства: {exc}")
        return 1

    rumble = RumbleController(device, intensity=args.intensity)
    stop_event = threading.Event()

    def handle_signal(_sig, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        if args.test:
            rumble.run_self_test()
            return 0

        if not shutil.which("parec"):
            print("Утилита 'parec' не найдена. Установите pulseaudio-utils / pipewire-pulse.")
            return 1

        if os.geteuid() == 0 and not args.source:
            print(
                "Подсказка: вы запускаете скрипт от root — лучше запускать от обычного пользователя "
                "(python3 main.py), чтобы видеть вашу аудиосессию PipeWire (наушники/игры)."
            )

        source = args.source or ("@DEFAULT_SOURCE@" if args.mic else "@DEFAULT_MONITOR@")
        detector = BeatDetector(sensitivity=args.sensitivity, mode=args.mode)

        print(f"Контроллер : {rumble.name}")
        print(f"Звук       : {source}")
        print(f"Режим      : {args.mode} | Сила: {args.intensity:.2f} | Чувствительность: {args.sensitivity:.2f}")
        print("Включите музыку или игру. Ctrl+C — остановка.\n")

        run_parec_loop(source, detector, rumble, args.quiet, stop_event)
        if not args.quiet:
            print()
        print("Остановка.")
        return 0
    finally:
        rumble.close()


if __name__ == "__main__":
    raise SystemExit(main())
