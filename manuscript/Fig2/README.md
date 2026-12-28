# Fig. 2 – Design of the self-stabilizing sail

One figure, single column (88 mm), for the sail built from independent thrusters.

| Panel | Content |
|---|---|
| a | Top view of the circular sail in the beam footprint; every thruster axis leans toward the sail center; inset: the tilt θ and the lattice constant d |
| b | A row of thrusters through the center of a centered, level sail: the force on every thruster and the net force (along the beam) |
| c | The same row with the sail tilted by β: the torque opposes the tilt |
| d | The same row with the sail displaced by δ: the net force leans back toward the beam axis |

The figure is a schematic, but every arrow is computed. The force on each thruster is that of
an isolated thruster with the polarizabilities of Table 1 of the manuscript (electric and
magnetic dipoles along and across its axis), averaged over the two polarizations of the
unpolarized beam and multiplied by the local intensity of a Gaussian beam. The parameters of
the drawing are exaggerated for legibility and are not those of the simulated sails of
Figs. 3 and 4: thruster tilt θ = 45°, sail tilt β = 20°, displacement δ = 0.8 d, a beam of
1/e² radius 4 d; the lateral force components are drawn three times their size (five times
for the net force of panel d). The signs of all forces and torques are those computed.

## Files

```
plot_fig2.py              draws the figure (entry point)
Results/
    fig2.pdf              the figure as used in the manuscript
    fig2.png              400 dpi preview
    fig2.tex              the TikZ source written by plot_fig2.py
    fig2_numbers.txt      the computed force on every drawn thruster, the net force and the
                          torque of panels b, c and d
```

There is no `Data/` folder: the figure reads no data files. It uses

* `../Fig1/thruster_scheme.py` for the force on one thruster (and through it the thruster of
  `simulation/configs/optimized_disk_config.py`),
* `../Fig1/thruster_scheme.tex` for the drawing style of the thruster (colors, macros).

## Drawing the figure

```
python manuscript/Fig2/plot_fig2.py
```

About 3 s on a laptop (10 s on a first run). It writes the four files of `Results/` (replacing the files there).

## The numbers

`Results/fig2_numbers.txt` lists, in units of the single-thruster force scale I/c × µm²
(positions in lattice constants):

| Case | Net force (x, z) | Torque about y | Reading |
|---|---|---|---|
| centered, level | (0.000, +2.031) | 0.000 | thrust only |
| tilted by β = +20° | (0.000, +2.137) | −0.310 | the torque opposes the tilt |
| displaced by δ = +0.8 d | (−0.093, +2.006) | +1.340 | the lateral force opposes the displacement; the displacement also tips the sail |

## Requirements

Python 3.11 or later (run with 3.13) with numpy; `pdflatex` with the packages standalone, TikZ,
amsmath, bm and newtxtext/newtxmath; `pdftoppm` (Poppler) for the PNG preview.
