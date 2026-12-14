"""生成 README 使用的横幅与基准图（纯标准库，无第三方依赖）。

用法：
    python tools/render_readme_assets.py

输出到 docs/assets/：
  banner.svg
  benchmark-conversion.svg
  benchmark-operators.svg

数据来源：benchmark/results/conversion.json 与 microbench.json 中记录的实测值。
"""

from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
FONT = "'Segoe UI', 'Microsoft YaHei', 'PingFang SC', Arial, sans-serif"


def save(name: str, body: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(body, encoding="utf-8")


def banner() -> str:
    stats = [
        ("1.65×", "vs tuned CPU"),
        ("3.38×", "vs bf16 auto"),
        ("211.56 s", "2-page end-to-end"),
        ("19", "tests passing"),
    ]
    cards = []
    for i, (value, label) in enumerate(stats):
        x = 840 + (i % 2) * 200
        y = 70 + (i // 2) * 96
        cards.append(
            f'<rect x="{x}" y="{y}" width="184" height="78" rx="14" fill="#13273e" '
            f'stroke="#24425e"/>'
            f'<text x="{x + 16}" y="{y + 34}" font-size="25" font-weight="700" '
            f'fill="#f8fafc">{escape(value)}</text>'
            f'<text x="{x + 16}" y="{y + 57}" font-size="12.5" '
            f'fill="#93a9be">{escape(label)}</text>'
        )
    body = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="280" viewBox="0 0 1280 280" role="img" aria-label="MinerU GPU GUI">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#0c1828"/>
      <stop offset="0.6" stop-color="#11253a"/>
      <stop offset="1" stop-color="#0d2235"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.8" cy="0.1" r="0.7">
      <stop offset="0" stop-color="#1d5b78" stop-opacity="0.55"/>
      <stop offset="1" stop-color="#1d5b78" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="1280" height="280" rx="26" fill="url(#bg)"/>
  <rect width="1280" height="280" rx="26" fill="url(#glow)"/>
  <circle cx="1160" cy="238" r="155" fill="none" stroke="#2e708b" stroke-opacity="0.22" stroke-width="1.5"/>
  <circle cx="1160" cy="238" r="105" fill="none" stroke="#2e708b" stroke-opacity="0.18" stroke-width="1.5"/>
  <g font-family="{FONT}">
    <text x="62" y="66" font-size="13" letter-spacing="2.4" fill="#7dd3fc" font-weight="600">OPEN SOURCE · WINDOWS · MINERU 3.4.0</text>
    <text x="60" y="139" font-size="62" font-weight="750" fill="#f8fafc">MinerU GPU GUI</text>
    <text x="62" y="180" font-size="22" fill="#cbd5e1">让 Pascal / 老 NVIDIA 显卡重新跑起 MinerU</text>
    <text x="62" y="217" font-size="15.5" fill="#8fa8bf">CUDA 12.6 · sm_61 · VLM dtype 优化 · 完整实测复盘</text>
    <text x="62" y="252" font-size="12.5" fill="#607d96">Tkinter launcher · Windows onefile EXE · MIT (original code)</text>
    {"".join(cards)}
  </g>
</svg>'''
    return body


def conversion_chart() -> str:
    data = [
        ("CPU", "float32 · baseline", 349.57, "#8b9eb3"),
        ("GPU", "bf16 · default auto", 714.41, "#dda47a"),
        ("GPU", "float16 · final policy", 211.56, "#24876d"),
    ]
    x0, max_w, scale_max = 430, 660, 760.0
    grid = []
    for tick in (0, 200, 400, 600):
        x = x0 + tick * max_w / scale_max
        grid.append(
            f'<line x1="{x:.1f}" y1="118" x2="{x:.1f}" y2="362" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3 5"/>'
            f'<text x="{x:.1f}" y="386" text-anchor="middle" font-size="12" '
            f'fill="#8795a6">{tick} s</text>'
        )
    rows = []
    for i, (name, detail, seconds, color) in enumerate(data):
        y = 136 + i * 78
        width = seconds * max_w / scale_max
        rows.append(
            f'<text x="42" y="{y + 25}" font-size="18" font-weight="650" fill="#182334">{name}</text>'
            f'<text x="94" y="{y + 25}" font-size="13.5" fill="#617185">{escape(detail)}</text>'
            f'<rect x="{x0}" y="{y}" width="{width:.1f}" height="34" rx="8" fill="{color}"/>'
            f'<text x="{x0 + width + 12:.1f}" y="{y + 24}" font-size="16.5" '
            f'font-weight="650" fill="#243246">{seconds:.2f} s</text>'
        )
    final_badge = (
        '<rect x="43" y="340" width="62" height="24" rx="12" fill="#e7f6f1"/>'
        '<text x="74" y="356.5" text-anchor="middle" font-size="11.5" font-weight="700" '
        'fill="#14745e">FINAL</text>'
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="430" viewBox="0 0 1200 430" role="img" aria-label="End-to-end conversion time benchmark">
  <rect x="1" y="1" width="1198" height="428" rx="18" fill="#ffffff" stroke="#e3e8ee"/>
  <g font-family="{FONT}">
    <text x="42" y="54" font-size="24" font-weight="700" fill="#172437">End-to-end conversion time</text>
    <text x="42" y="82" font-size="14.5" fill="#6a7a8d">2-page PDF · MinerU 3.4.0 hybrid-engine · single run · lower is better</text>
    {"".join(grid)}
    {"".join(rows)}
    {final_badge}
    <text x="42" y="407" font-size="12.5" fill="#8090a2">NVIDIA MX150 4 GB · driver 582.78 · PyTorch 2.11.0+cu126 · Intel Core i7-8565U</text>
    <text x="1158" y="407" text-anchor="end" font-size="12.5" fill="#8090a2">source: benchmark/results/conversion.json</text>
  </g>
</svg>'''


def operator_chart() -> str:
    # speedup vs the CPU baseline in the same torch environment
    rows = [
        ("CUDA · MX150", "torch 2.11.0+cu126", 4.29, 4.00, "#f0f4f8"),
        ("DirectML · MX150", "torch 2.4.1+cpu", 2.94, 0.75, "#ffffff"),
        ("DirectML · UHD 620", "iGPU · torch 2.4.1+cpu", 0.58, 0.20, "#ffffff"),
    ]
    x0, px_per_x = 366, 145.0
    baseline_x = x0 + px_per_x
    grid = []
    for tick in (0, 1, 2, 3, 4):
        x = x0 + tick * px_per_x
        grid.append(
            f'<line x1="{x:.1f}" y1="124" x2="{x:.1f}" y2="396" stroke="#e3e9f0" stroke-width="1"/>'
            f'<text x="{x:.1f}" y="417" text-anchor="middle" font-size="12" '
            f'fill="#8795a6">{tick}×</text>'
        )
    bars = []
    for i, (name, detail, matmul, conv, stripe) in enumerate(rows):
        top = 138 + i * 90
        bars.append(
            f'<rect x="34" y="{top - 4}" width="310" height="66" rx="8" fill="{stripe}"/>'
            f'<text x="46" y="{top + 16}" font-size="16" font-weight="650" fill="#1d2b3d">{escape(name)}</text>'
            f'<text x="46" y="{top + 37}" font-size="12" fill="#718195">{escape(detail)}</text>'
        )
        for j, (value, color) in enumerate(((matmul, "#2e6db4"), (conv, "#148c84"))):
            y = top - 6 + j * 29
            width = value * px_per_x
            bars.append(
                f'<rect x="{x0}" y="{y}" width="{width:.1f}" height="21" rx="5" fill="{color}" opacity="0.92"/>'
                f'<text x="{x0 + width + 9:.1f}" y="{y + 15}" font-size="13" '
                f'font-weight="650" fill="#243246">{value:.2f}×</text>'
            )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="460" viewBox="0 0 1200 460" role="img" aria-label="Operator speed versus CPU">
  <rect x="1" y="1" width="1198" height="458" rx="18" fill="#ffffff" stroke="#e3e8ee"/>
  <g font-family="{FONT}">
    <text x="42" y="54" font-size="24" font-weight="700" fill="#172437">Operator speed vs CPU</text>
    <text x="42" y="82" font-size="14.5" fill="#6a7a8d">float32 matmul 2048² and conv2d 1×3×640×640 → 64ch, k3; above 1× is faster than CPU</text>
    <rect x="776" y="35" width="14" height="14" rx="3" fill="#2e6db4"/>
    <text x="797" y="47" font-size="13" fill="#526275">matmul</text>
    <rect x="860" y="35" width="14" height="14" rx="3" fill="#148c84"/>
    <text x="881" y="47" font-size="13" fill="#526275">conv2d</text>
    {"".join(grid)}
    {"".join(bars)}
    <line x1="{baseline_x:.1f}" y1="112" x2="{baseline_x:.1f}" y2="398" stroke="#5b6b7d" stroke-width="1.5" stroke-dasharray="5 4"/>
    <text x="{baseline_x + 8:.1f}" y="122" font-size="12" font-weight="650" fill="#5b6b7d">CPU = 1.0×</text>
    <text x="42" y="444" font-size="12.5" fill="#8090a2">CUDA / DirectML-MX150 compared with torch 2.11 CPU; DirectML-UHD 620 compared with torch 2.4.1 CPU in the same env.</text>
    <text x="1158" y="444" text-anchor="end" font-size="12.5" fill="#8090a2">source: benchmark/results/microbench.json</text>
  </g>
</svg>'''


def main() -> int:
    save("banner.svg", banner())
    save("benchmark-conversion.svg", conversion_chart())
    save("benchmark-operators.svg", operator_chart())
    print(f"wrote assets to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
