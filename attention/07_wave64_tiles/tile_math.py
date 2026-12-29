"""tile_math.py
Companion example for: topnotchnote.com/attention/wave64_tiles.html

What a tile costs one lane, at 32 and at 64 lanes per wave. No GPU needed.

Run:  python tile_math.py [--tile 64] [--k 32] [--threads 256]
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--tile", type=int, default=64, help="wave tile is tile x tile outputs")
ap.add_argument("--k", type=int, default=32, help="depth of one K slice")
ap.add_argument("--threads", type=int, default=256, help="threads per workgroup")
a = ap.parse_args()

# name, lanes per wave, vector register bytes per CU/SM, on-chip scratch bytes
CHIPS = [("H100 SM", 32, 256 * 1024, 256 * 1024),
         ("MI300X CU", 64, 512 * 1024, 64 * 1024),
         ("MI355X CU", 64, 512 * 1024, 160 * 1024)]

print("one matrix instruction, 16x16 output")
print(f"{'lanes':>6}{'FP32 accumulators per lane':>29}{'FP16 A values per lane (16 deep)':>35}")
for lanes in (32, 64):
    print(f"{lanes:>6}{16 * 16 // lanes:>29}{16 * 16 // lanes:>35}")

t = a.tile
print(f"\nwave tile {t}x{t}, FP32 accumulators")
print(f"{'chip':<11}{'lanes':>6}{'regs/lane':>11}{'per wave':>10}{'waves that fit':>16}{'threads':>9}")
for name, lanes, vgpr, _ in CHIPS:
    regs = t * t // lanes
    per_wave = regs * 4 * lanes
    print(f"{name:<11}{lanes:>6}{regs:>11}{per_wave // 1024:>7} KB{vgpr // per_wave:>16}{vgpr // per_wave * lanes:>9}")

print(f"\nworkgroup of {a.threads} threads, one {t}x{t} tile per wave, FP16 inputs, K slice {a.k}")
print(f"{'chip':<11}{'waves':>6}{'block tile':>12}{'slices of A and B':>19}{'double-buffered':>17}{'share of scratch':>18}")
for name, lanes, _, lds in CHIPS:
    waves = a.threads // lanes
    r = 1
    while r * r < waves:
        r *= 2
    rows, cols = r * t, waves // r * t
    b = (rows + cols) * a.k * 2
    print(f"{name:<11}{waves:>6}{f'{rows}x{cols}':>12}{b // 1024:>16} KB{2 * b // 1024:>14} KB{100 * 2 * b / lds:>17.0f}%")

print("\none load instruction, one element per lane")
for lanes in (32, 64):
    print(f"  {lanes} lanes: FP32 {lanes * 4} bytes, FP16 {lanes * 2} bytes")

print("\nblock size -> lanes used")
for b in (16, 32, 48, 64, 96, 100, 128, 256):
    f = lambda w: 100 * b / (-(-b // w) * w)
    print(f"  {b:>4}: wave32 {f(32):4.0f}%   wave64 {f(64):4.0f}%")
