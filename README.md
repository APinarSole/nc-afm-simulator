# NC-AFM Simulator

A Python-based simulator for high-resolution non-contact atomic force microscopy (NC-AFM) with a CO-functionalized tip.

![Simulated NC-AFM image of hexabenzocoronene](example simulation.png)

## Overview

This project implements a classical flexible probe particle model for simulating constant-height frequency-shift images of molecules adsorbed on metallic surfaces.

The objective is to provide a transparent and accessible implementation of the physical mechanisms responsible for intramolecular AFM contrast, without requiring density functional theory (DFT) calculations or specialized simulation software.

The simulator is intended for researchers and students interested in scanning probe microscopy, molecular imaging, numerical modelling and computational physics.

## Physical model

![Flexible probe particle model](model%20tip%20afm.png)

The simulator incorporates:

- Pairwise Lennard-Jones interactions between the probe particle and sample atoms.
- Three-dimensional relaxation of the functionalized tip.
- Independent radial and lateral spring constants.
- Explicit atomic FCC(111) substrate with ABC stacking.
- Long-range metallic tip attraction using a sphere-plane approximation.
- Finite-amplitude frequency-shift integration.
- Mechanical stability checks during probe relaxation.
- FIRE numerical energy minimization.
- Parallel CPU computation using Numba.

All calculations are performed using physical units. No artificial frequency offsets or image-smoothing filters are applied.

## Example: Hexabenzocoronene on Cu(111)

The default simulation uses an idealized hexabenzocoronene molecule (C42H18) adsorbed on a Cu(111) surface.

The oscillation amplitude and nominal tip-sample distance are based on experimental conditions reported by Gross et al., Science 337, 1326–1329 (2012), Figure 3B.

The example is intended as a qualitative and semi-quantitative comparison with experimental NC-AFM images, rather than an exact reproduction of the experimental force field.

## Installation

The simulator requires Python 3 and the following packages:

- NumPy
- Matplotlib
- Numba

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the simulator:

```bash
python afm_simulator.py
```

Alternatively, copy the complete script into a Jupyter Notebook cell and execute it directly.

The program displays:

- Molecular geometry.
- Calculated constant-height NC-AFM image.
- Frequency-shift color scale in Hz.
- Minimum and maximum calculated frequency shifts.
- Number of unconverged pixels, if any.

The first execution may take longer because Numba compiles the numerical functions.

## Simulation parameters

All adjustable parameters are grouped at the end of the Python script.

| Parameter | Description | Unit |
|---|---|---|
| F0 | Sensor resonance frequency | Hz |
| K0 | Sensor spring constant | N/m |
| AMPLITUDE_PM | Zero-to-peak oscillation amplitude | pm |
| HEIGHT | Nominal mean probe height | Å |
| KXY | Lateral probe stiffness | N/m |
| KR | Radial probe stiffness | N/m |
| R_CO | Effective pivot-to-probe distance | Å |
| ADSORPTION | Highest molecular atom to substrate separation | Å |
| SUBSTRATE_LAYERS | Number of atomic substrate layers | — |
| SUBSTRATE_CUTOFF | Lateral substrate interaction cutoff | Å |
| TIP_RADIUS_NM | Effective metallic tip radius | nm |
| HAMAKER | Effective Hamaker constant | J |
| LJ_SCALE | Molecular interaction energy scaling factor | — |
| SCAN_X, SCAN_Y | Scan dimensions | Å |
| NX, NY | Image resolution | pixels |
| N_QUAD | Oscillation integration points | — |
| COLOR_RANGE | Frequency-shift display limits | Hz |
| SAVE_IMAGE | Optional output image filename | — |

Additional substrate and Lennard-Jones parameters are documented directly in the source code.

## Simulating a different molecule

1. Replace the XYZ block at the end of the script with the desired molecular geometry in standard XYZ format.
2. Provide all coordinates in angstroms.
3. Ensure that the Lennard-Jones dictionary contains parameters for every chemical element present in the system.
4. Adjust the scan dimensions, adsorption height and probe height as required.

The program automatically centers the molecule in the lateral plane and places its highest atom at z = 0.

## Suggested numerical experiments

- Decrease the probe height to explore the transition from attractive to repulsive contrast.
- Modify the lateral spring constant to investigate the influence of probe flexibility on apparent bond sharpening.
- Increase the image resolution after identifying suitable physical parameters.
- Use a fixed frequency-shift color range when comparing images at different heights.
- Investigate the influence of substrate and long-range metallic tip interactions.

## Repository structure

```text
nc-afm-simulator/
├── afm_simulator.py
├── requirements.txt
├── example.png
├── model tip afm.png
├── README.md
├── LICENSE
└── .gitignore
```

## Limitations

This is a simplified classical model. It does not explicitly calculate electronic density, orbital structure, electrostatic interactions or chemical bonding.

Molecular and substrate atoms remain fixed during the scan. Only the probe particle is relaxed.

The Lennard-Jones parameters, adsorption geometry and effective metallic tip parameters are approximate and may require independent calibration for different physical systems.

The simulator assumes quasi-static relaxation and does not explicitly model hysteresis or energy dissipation during the full oscillation cycle.

Sharp features in simulated AFM images should not automatically be interpreted as direct measurements of chemical bonds or bond order.

This project is an educational and exploratory implementation of the probe particle approach, not a quantitatively validated replacement for established AFM simulation packages.

## References

1. L. Gross et al. *The Chemical Structure of a Molecule Resolved by Atomic Force Microscopy*. Science 325, 1110–1114 (2009). [DOI](https://doi.org/10.1126/science.1176210)

2. L. Gross et al. *Bond-Order Discrimination by Atomic Force Microscopy*. Science 337, 1326–1329 (2012). [DOI](https://doi.org/10.1126/science.1225621)

3. P. Hapala et al. *Mechanism of High-Resolution STM/AFM Imaging with Functionalized Tips*. Physical Review B 90, 085421 (2014). [DOI](https://doi.org/10.1103/PhysRevB.90.085421)

4. P. Jelínek. *High Resolution SPM Imaging of Organic Molecules with Functionalized Tips*. Journal of Physics: Condensed Matter 29, 343002 (2017). [DOI](https://doi.org/10.1088/1361-648X/aa76c7)

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

## Author

Andrés Pinar Solé, PhD

Experimental physicist working on scanning probe microscopy, atomic-scale physics and computational modelling.

[GitHub profile](https://github.com/APinarSole) | [Personal website](https://andrespinarsole.wordpress.com/)
