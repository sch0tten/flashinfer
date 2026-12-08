"""energy.py <gpu.csv>...: energy under load per engine start, from the nvidia-smi samples written by ab3.sh.
Each line: UTC time (HH:MM:SS), power.draw (W), temperature.gpu (C), clocks.sm (MHz), fan.speed.
A sample counts as load when power.draw > 150 W (idle on this card is about 80 to 100 W). Each load sample is
weighted by the time to the next sample (rectangle rule, about 2 s), so energy = sum(W * dt) over the load samples."""
import sys
for path in sys.argv[1:]:
    rows = []
    for line in open(path):
        p = line.strip().split(",")
        try:
            h, m, s = map(int, p[0].split(":")); rows.append([h * 3600 + m * 60 + s, float(p[1]), float(p[3])])
        except (ValueError, IndexError):
            continue
    for i in range(1, len(rows)):
        if rows[i][0] < rows[i - 1][0]:
            rows[i][0] += 86400
    e = t = 0.0
    for a, b in zip(rows, rows[1:]):
        if a[1] > 150:
            e += a[1] * (b[0] - a[0]); t += b[0] - a[0]
    load = [r for r in rows if r[1] > 150]
    print(f"{path.split('/')[-1]}: {len(load)} load samples, {t:.0f} s, mean {sum(r[1] for r in load) / len(load):.1f} W, "
          f"mean SM clock {sum(r[2] for r in load) / len(load):.0f} MHz, energy {e / 1000:.2f} kJ")
