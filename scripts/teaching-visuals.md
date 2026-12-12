# Maintaining the teaching visuals

The figures in `images/teaching/` are small mathematical examples, separate from
the recorded reproduction experiments. Their definitions and exact numbers are
explained next to each figure in the chapter source.

Rebuild the fourteen committed SVGs with Python 3, NumPy, and Matplotlib:

```bash
python3 scripts/teaching_figures.py
```

For visual inspection, add `--preview-dir /tmp/tda-figures` to also write PNGs.
The generator uses fixed data, retains SVG text, includes titles and descriptions,
and omits timestamps. Quarto uses the committed SVGs, so a normal book render
does not need these Python dependencies.

The controls live in `assets/teaching-widgets.js`, with accessible HTML in
`_includes/` and layout rules in `style.css`. They use browser SVG and native
form controls, run locally, and make no network requests. The square explorer
enumerates edges and faces and computes the first two Betti numbers over F₂.
The Mapper explorer computes pullbacks, local connected components, and shared
memberships. It does not call the Julia package: its expansion parameter is
explicitly in data units. Keep that convention visible in the prose and UI.

After changes, render the book and check these mathematical cases in a browser:

| Control | Expected result |
|---|---|
| Square ε = 0 or 0.99 | 4 components, 0 loop classes, no edges |
| Square ε = 1 or 1.41 | 1 component, 1 loop class, 4 edges |
| Square ε = 1.42 or 2 | 1 component, 0 loop classes, 6 edges, 4 faces, 1 solid tetrahedron |
| Mapper δ = 0.5, radius 1.1 | memberships ab / bc / cd; 3 nodes, 2 edges, 1 component |
| Mapper δ = 0.95, radius 1.1 | same memberships and graph despite changed interval endpoints |
| Mapper δ = 1, radius 1.1 | memberships abc / abcd / bcd; 3 nodes, 3 edges; full nerve has a filled face |
| Mapper δ = 0.5, radius 0.9 | 6 singleton nodes, 2 shared-membership edges, 4 components |
| Mapper δ = 1, radius 0.9 | 10 singleton nodes, 8 edges, 4 components; graph cycles arise from repeated singleton memberships |

Check slider arrow keys, preset buttons, the radius selector, spoken value and
status updates, 390-pixel layout, and print media. With JavaScript disabled, the
controls should disappear while the static diagrams and explanatory text remain.
Inspect all fourteen diagrams at reading size and confirm that their captions and
cross-references render. The SVG minimum width on small screens is deliberate;
only the figure scrolls, not the whole page. Print removes that minimum width.
