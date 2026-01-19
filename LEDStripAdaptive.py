import asyncio
import numpy as np
from bleak import BleakClient
from mss import mss
from PIL import Image

# =========================
# CONFIG (TUNABLE PARAMETERS)
# =========================

DEVICE_ADDRESS = "YOUR_LED_STRIP_BLE_ADDRESS"  # e.g., "12:34:56:78:9A:BC"
CHAR_UUID = "YOUR_LED_STRIP_CHARACTERISTIC_UUID" 

FPS = 60
# Range: 5 – 30
# Higher = faster response, more BLE traffic
# Lower = smoother but more lag

SMOOTHING = 0.25
# Range: 0.0 – 1.0
# 0.0 = no smoothing (very jumpy)
# ~0.3–0.5 = natural ambient effect
# >0.6 = very slow color changes

BRIGHTNESS = 100
# Range: 0 – 100 (device-specific)
# Lower values give better color accuracy on walls
# High brightness washes out colors

SATURATION_BOOST = 1.5
# Range: 1.0 – 2.0
# 1.0 = no boost (raw average)
# ~1.3–1.6 compensates for wall reflection
# >1.8 may cause clipping / unnatural colors

GAMMA = 0.5
# Typical range: 1.8 – 2.4
# Compensates for monitor gamma vs LED linear output
# Lower = brighter midtones
# Higher = deeper colors, less blue dominance

GREEN_SUPPRESSION = 0.5
# Range: 0.5 – 1.0
# Fixes green dominance in warm colors (yellow/orange)
# 1.0 = no suppression
# 0.7-0.8 = corrects typical monitor green bias
# <0.6 = may over-suppress

# =========================
# COMMAND BUILDERS
# =========================

def power(on):
    # on: True = power ON, False = power OFF
    return bytes([
        0x7E, 0x04, 0x04,
        0x01 if on else 0x00,
        0x00,
        0x01 if on else 0x00,
        0xFF, 0x00,
        0xEF
    ])

def set_color(r, g, b):
    # r, g, b range: 0 – 255
    # Values outside range are clamped using & 0xFF
    return bytes([
        0x7E, 0x07, 0x05, 0x03,
        r & 0xFF,
        g & 0xFF,
        b & 0xFF,
        0x01,
        0xEF
    ])

def set_brightness(level):
    # level range: 0 – 100
    level = max(0, min(100, level))
    return bytes([
        0x7E, 0x04, 0x01,
        level,
        0xFF, 0xFF, 0xFF,
        0x00,
        0xEF
    ])

# =========================
# COLOR PROCESSING PIPELINE
# =========================

def compute_color(arr, prev):
    # Flatten full frame
    pixels = arr.reshape(-1, 3).astype(float)

    # Brightness (simple luminance proxy)
    brightness = pixels.sum(axis=1)

    # ---- FILTER 1: ignore near-black pixels ----
    dark_mask = brightness > 60   # tweak 40–80 if needed

    pixels = pixels[dark_mask]
    brightness = brightness[dark_mask]

    if len(pixels) == 0:
        return prev

    # ---- FILTER 2: ignore near-white / grey pixels ----
    # White/grey has low channel variance
    channel_var = np.std(pixels, axis=1)

    # High brightness + low variance = white / grey
    white_mask = ~((brightness > 600) & (channel_var < 10))

    pixels = pixels[white_mask]

    if len(pixels) == 0:
        return prev

    # ---- QUANTIZE COLORS (group similar shades) ----
    Q = 16  # 16 → stable, perceptually clean
    quantized = (pixels // Q) * Q

    # ---- MAJORITY COLOR ----
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    dominant = colors[np.argmax(counts)].astype(float)

    # ---- GAMMA CORRECTION (optional but good) ----
    dominant = (dominant / 255.0) ** (1 / GAMMA) * 255

    # ---- TEMPORAL SMOOTHING ----
    dominant = prev * (1 - SMOOTHING) + dominant * SMOOTHING

    return np.clip(dominant, 0, 255)


# =========================
# MAIN LOOP
# =========================

async def screen_sync():
    sct = mss()
    prev_color = np.array([0, 0, 0], dtype=float)

    async with BleakClient(DEVICE_ADDRESS) as client:
        print("Connected")

        await client.write_gatt_char(CHAR_UUID, power(True), response=False)
        await asyncio.sleep(0.2)

        await client.write_gatt_char(
            CHAR_UUID, set_brightness(BRIGHTNESS), response=False
        )
        await asyncio.sleep(0.2)

        while True:
            monitor = sct.monitors[1]
            shot = sct.grab(monitor)

            # Downscale for performance
            img = Image.frombytes("RGB", shot.size, shot.rgb)
            img = img.resize((64, 36))
            arr = np.array(img)

            color = compute_color(arr, prev_color)
            prev_color = color

            r, g, b = color.astype(int)

            await client.write_gatt_char(
                CHAR_UUID, set_color(r, g, b), response=False
            )

            await asyncio.sleep(1 / FPS)

# =========================
# ENTRY POINT
# =========================

try:
    asyncio.run(screen_sync())
except KeyboardInterrupt:
    print("Stopped by user")
