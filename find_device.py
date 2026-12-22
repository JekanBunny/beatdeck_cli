#!/usr/bin/env python3
"""Показывает все устройства ввода с поддержкой вибрации (FF_RUMBLE)."""

import evdev
from evdev import InputDevice, ecodes


def find_rumble_devices():
    found = []
    for path in sorted(evdev.list_devices()):
        try:
            device = InputDevice(path)
            caps = device.capabilities()
            if ecodes.EV_FF in caps and ecodes.FF_RUMBLE in caps.get(ecodes.EV_FF, []):
                print(f"Найден контроллер: {device.path} — {device.name} (слотов FF: {device.ff_effects_count})")
                found.append(device.path)
            device.close()
        except OSError:
            continue
    if not found:
        print("Не найдено устройств с поддержкой FF_RUMBLE.")
    return found


if __name__ == "__main__":
    print("Сканирование устройств ввода...")
    find_rumble_devices()
