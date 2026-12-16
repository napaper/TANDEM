# images/src

Generators of the SVG graphics in `images/`. Run from the repository root:

```bash
python images/src/make_card3d.py     # images/tandem-card.svg, repo tile in 3D style, transparent background
python images/src/make_card.py       # images/tandem-logo.svg (small flat logo)
python images/src/make_logo.py       # only provides mark() for the banner
python images/src/make_banner.py     # images/tandem-banner.svg (illustrative, no model data)
python images/src/make_diagrams.py   # images/tandem-workflow.svg and images/tandem-architecture.svg
```

Colors follow the figure style of the paper (`analysis/figure_style.py`).

The tile `images/tandem-card.png` (2400 x 1440) is rendered from the SVG with headless Chrome:

```bash
chrome --headless=new --hide-scrollbars --default-background-color=00000000 --force-device-scale-factor=2 --window-size=1200,720 \n  --screenshot=images/tandem-card.png file:///<repo>/images/tandem-card.svg
```
