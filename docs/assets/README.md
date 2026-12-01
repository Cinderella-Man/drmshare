# Pictures

The pictures the pages show, each with the file that makes it. Change the source, then render it again.

- [`which-setup/`](which-setup): which setup for your cards, for inference and for training (the README's picture).
  `gen.py` writes `which-setup.html` (layout in `style.css`); `node render.mjs` renders it to PNG.
- Infographics: V100 + RTX 3090, and five generations on driver 580 (`make_infographic.py`).
- Every llama.cpp route on the V100 + RTX 3090 (`llama-routes-v100-3090.html`, the table in
  [results](../results/README.md)), and in both slot layouts (`llama-routes-v100-3090-swapped.html`, rendered to PNG with Firefox like the infographics).
