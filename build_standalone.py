"""Build a fully self-contained HTML file with embedded images and offline fonts."""
import base64, re, os

SRC = "pyromet.html"
DST = "pyromet_standalone.html"

# Read the original HTML
with open(SRC, "r", encoding="utf-8") as f:
    html = f.read()

# 1) Embed all PNG images as base64 data URIs
images = [
    "eda_distributions.png",
    "eda_correlation.png",
    "shap_beeswarm.png",
    "shap_bar.png",
    "residuals.png",
    "thermodynamic_validation.png",
    "ann_training_curve.png",
    "shap_dependence_basicity.png",
]

for img in images:
    if os.path.exists(img):
        with open(img, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"
        html = html.replace(f'src="{img}"', f'src="{data_uri}"')
        print(f"  [OK] Embedded {img} ({len(b64)//1024} KB)")
    else:
        print(f"  [SKIP] Not found: {img}")

# 2) Replace Google Fonts link with system-font fallbacks
font_link = '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">'
font_fallback = """<!-- Offline font fallbacks (no network required) -->
    <style>
        @font-face { font-family: 'Inter'; font-style: normal; font-weight: 300 900;
            src: local('Inter'), local('Segoe UI'), local('Helvetica Neue'), local('Arial'); }
        @font-face { font-family: 'JetBrains Mono'; font-style: normal; font-weight: 400 600;
            src: local('JetBrains Mono'), local('Cascadia Code'), local('Consolas'), local('Courier New'); }
    </style>"""
html = html.replace(font_link, font_fallback)
print("  [OK] Replaced Google Fonts with system fallbacks")

# 3) Write output
with open(DST, "w", encoding="utf-8") as f:
    f.write(html)

size_kb = os.path.getsize(DST) / 1024
print(f"\n[DONE] Created {DST} ({size_kb:.0f} KB)")
print("   Just double-click it to open in your browser!")
