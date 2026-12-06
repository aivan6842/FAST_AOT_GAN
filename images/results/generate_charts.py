"""Redraw README charts from quantization paper Tables 1–2, using only stdlib.

Source: https://github.com/user-attachments/files/26766458/
Towards_Open_Source_Image_Inpainting_On_Compute_and_Memory_Constrained_Devices.pdf
Run from any directory; SVG files are written beside this script.
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
NAMES = ['AOT-GAN', 'MD-AOT-GAN', 'DPTQ', 'QAT', 'Fused QAT']
COLORS = ['#475569', '#2563eb', '#d97706', '#059669', '#9333ea']
LATENCY = [11.476, 6.980, 7.053, 7.029, 6.075]
MEMORY = [3.10, 1.75, 1.96, 1.96, 1.39]
MASKS = ['1–10%', '10–20%', '20–30%', '30–40%', '40–50%', '50–60%']
PSNR = [
    [36.211332, 31.129557, 27.832970, 25.579880, 23.751975, 21.227852],
    [36.130792, 30.427705, 27.245136, 25.102445, 23.355696, 20.901144],
    [28.242424, 21.072206, 16.764923, 13.799232, 11.767162, 9.446267],
    [35.240196, 29.807637, 26.759587, 24.679288, 23.016783, 20.656019],
    [32.108188, 27.053372, 24.217106, 22.253024, 20.620698, 17.748019],
]
FID = [
    [1.093682, 2.370827, 4.410055, 6.561237, 9.545824, 18.082920],
    [0.873941, 2.511701, 4.947342, 7.708756, 11.814978, 21.847746],
    [8.977902, 33.184050, 73.167218, 116.300124, 153.003357, 171.612880],
    [1.089486, 2.901337, 5.639329, 9.238885, 13.918055, 26.898484],
    [3.120678, 8.399249, 18.017574, 33.862072, 53.357316, 99.990086],
]


def text(x, y, value, size=14, anchor='start', color='#334155', weight='normal'):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')


def line(x1, y1, x2, y2, color='#e2e8f0'):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}"/>'


def save(name, title, content):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 420" '
           f'role="img" aria-labelledby="title"><title id="title">{escape(title)}</title>'
           '<rect width="1100" height="420" fill="white"/>'
           '<g font-family="Arial, Helvetica, sans-serif">' + ''.join(content)
           + '</g></svg>\n')
    (OUT / name).write_text(svg, encoding='utf-8')


def efficiency():
    items = []
    for panel, (heading, values, maximum, unit, ticks) in enumerate([
        ('CPU inference latency ↓', LATENCY, 12, 's', [0, 3, 6, 9, 12]),
        ('Total CPU memory ↓', MEMORY, 3.5, 'GB', [0, 1, 2, 3]),
    ]):
        offset = panel * 550
        left, width = offset + 140, 340
        items.append(text(offset + 24, 35, heading, 21, weight='bold'))
        for tick in ticks:
            x = left + width * tick / maximum
            items.extend([line(x, 65, x, 330), text(x, 354, tick, 12, 'middle')])
        for i, (name, value, color) in enumerate(zip(NAMES, values, COLORS)):
            y = 77 + i * 50
            length = width * value / maximum
            items.append(text(left - 12, y + 21, name, 14, 'end'))
            items.append(f'<rect x="{left}" y="{y}" width="{length:.2f}" height="30" rx="3" fill="{color}"/>')
            label = f'{value:.3f}' if unit == 's' else f'{value:.2f}'
            items.append(text(left + length + 7, y + 21, label, 13))
        items.append(text(left + width / 2, 381, unit, 13, 'middle'))
    items.append(text(24, 410, 'Source: quantization paper, Table 2 · Single core, AMD EPYC 7453 · Lower is better', 12))
    save('efficiency.svg', 'CPU latency and memory by model', items)


def quality():
    items = []
    for panel, (heading, rows, low, high, ticks) in enumerate([
        ('PSNR (dB) ↑', PSNR, 0, 40, [0, 10, 20, 30, 40]),
        ('FID ↓', FID, 0, 180, [0, 30, 60, 90, 120, 150, 180]),
    ]):
        offset = panel * 550
        left, top, width, height = offset + 65, 65, 445, 245
        items.append(text(offset + 24, 35, heading, 21, weight='bold'))
        for tick in ticks:
            y = top + height * (high - tick) / (high - low)
            items.extend([line(left, y, left + width, y), text(left - 10, y + 4, tick, 12, 'end')])
        for i, mask in enumerate(MASKS):
            x = left + i * width / 5
            items.append(text(x, 332, mask, 12, 'middle'))
        items.append(text(left + width / 2, 355, 'Masked image area', 13, 'middle'))
        for row, color in zip(rows, COLORS):
            points = [(left + i * width / 5, top + height * (high - value) / (high - low)) for i, value in enumerate(row)]
            coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
            items.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for x, y in points:
                items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}"/>')
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        x = 105 + 190 * i
        items.append(f'<rect x="{x}" y="377" width="18" height="5" fill="{color}"/>')
        items.append(text(x + 25, 384, name, 14))
    items.append(text(24, 410, 'Source: quantization paper, Table 1 · Places2 natural scenes, 512 × 512 · All six mask ranges', 12))
    save('quality.svg', 'PSNR and FID across masked image areas', items)


if __name__ == '__main__':
    efficiency()
    quality()
