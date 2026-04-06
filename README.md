# Amorphous

Structural & Dynamical Analysis Suite for Soft Matter and Amorphous Systems

**Copyright (C) 2025 Harish Charan**
**Initial development: At home in Jodhpur, Rajasthan, India**
**First public release: June 2025**

Licensed under the GNU General Public License v3.0 — see LICENSE.

## Run

    python amorphous.py
    python amorphous.py trajectory.xyz

## Features

- Multi-frame XYZ / LAMMPS / DAT trajectory support
- Radial Distribution Function g(r) with partials (1-1, 1-2, 2-2)
- Mean-Squared Displacement MSD(τ) — sliding window ensemble
- Diffusion coefficient D and local exponent α(τ)
- 2D / 3D auto-detecting viewport
- OVITO-style trajectory scrubber with play/pause
- Live g(r) update while scrubbing
- Export PNG, SVG, CSV
- Dark precision-instrument theme

## Requirements

    pip install PyQt6 numpy matplotlib

## Author

Harish Charan
Jodhpur, Rajasthan, India

