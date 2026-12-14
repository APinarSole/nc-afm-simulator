"""
NC-AFM Simulator
Flexible Probe Particle Model

A classical simulation of constant-height non-contact atomic
force microscopy with a CO-functionalized tip.

Physical model:
    1. Atom-atom Lennard-Jones interactions.
    2. Three-dimensional probe particle relaxation.
    3. Radial and lateral tip stiffness.
    4. Explicit atomic substrate.
    5. Long-range metallic tip attraction.
    6. Finite-amplitude frequency shift calculation.

Example:
    Hexabenzocoronene (HBC) on Cu(111).

Internal units:
    Distance: Å
    Energy: eV
    Force: eV/Å

References:
    Gross et al., Science 325, 1110 (2009).
    Gross et al., Science 337, 1326 (2012).
    Hapala et al., Phys. Rev. B 90, 085421 (2014).
    Jelinek, J. Phys.: Condens. Matter 29, 343002 (2017).
"""

import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange


# =============================================================
# 1. PHYSICAL CONSTANTS
# =============================================================

# Convert force from eV/Å to newtons.
EV_A_TO_N = 1.602176634e-9

# Convert stiffness from eV/Å² to N/m.
EV_A2_TO_N_M = 16.02176634


# =============================================================
# 2. FORCE ACTING ON THE PROBE PARTICLE
# =============================================================

@njit
def calculate_force(q, x, y, z, atoms, c6, c12, kxy, kr, R):

    """
    Calculate the total force acting on the flexible probe.

    q: position of the probe relative to the metallic tip pivot.
    x, y, z: position of the metallic tip pivot.

    Returns:
        Total force on the probe particle.
        Vertical force exerted by the sample.
    """

    # Calculate the absolute position of the probe particle.
    px = x + q[0]
    py = y + q[1]
    pz = z + q[2]

    # Initialize the three Cartesian force components.
    force = np.zeros(3)

    # Calculate the interaction with each sample atom.
    for i in range(len(atoms)):

        # Distance vector between the atom and the probe.
        dx = px - atoms[i, 0]
        dy = py - atoms[i, 1]
        dz = pz - atoms[i, 2]

        # Squared interatomic distance.
        r2 = dx*dx + dy*dy + dz*dz

        # Inverse powers used in the Lennard-Jones force.
        inv_r2 = 1.0 / max(r2, 1e-12)
        inv_r6 = inv_r2**3

        # Derivative of U(r) = C12/r^12 - C6/r^6.
        factor = (
            12*c12[i]*inv_r6 - 6*c6[i]
        ) * inv_r6 * inv_r2

        # Add the contribution of this atom to the total force.
        force[0] += factor*dx
        force[1] += factor*dy
        force[2] += factor*dz

    # Store the vertical sample force before adding tip springs.
    sample_fz = force[2]

    # Calculate the instantaneous pivot-to-probe distance.
    radius = np.sqrt(np.dot(q, q))

    # Radial spring: permits compression and extension.
    force -= kr*(1.0 - R/max(radius, 1e-12))*q

    # Lateral springs: restore the probe toward the tip axis.
    force[0] -= kxy*q[0]
    force[1] -= kxy*q[1]

    return force, sample_fz


# =============================================================
# 3. PROBE PARTICLE RELAXATION
# =============================================================

@njit
def relax_probe(q, x, y, z, atoms, c6, c12, kxy, kr, R):

    """
    Find a mechanically stable probe particle position.

    The FIRE optimization algorithm is used to minimize
    the total potential energy.

    This is a numerical relaxation, not a simulation of
    the real-time dynamics of the CO molecule.
    """

    # Initialize the fictitious optimization velocity.
    velocity = np.zeros(3)

    # Initial numerical time step.
    dt = 0.25

    # FIRE velocity-mixing parameter.
    alpha = 0.10

    # Counter for consecutive successful optimization steps.
    good_steps = 0

    # Maximum number of relaxation iterations.
    for iteration in range(700):

        # Evaluate the force at the current probe position.
        force, fz = calculate_force(
            q, x, y, z, atoms, c6, c12, kxy, kr, R
        )

        # Calculate the magnitude of the residual force.
        force_norm = np.sqrt(np.dot(force, force))

        # Check whether the force is sufficiently small.
        if force_norm < 2e-6:

            # A zero force can correspond to a minimum,
            # maximum or saddle point of the potential.
            # Calculate the Hessian to check stability.
            hessian = np.empty((3, 3))

            # Differentiate the force along each coordinate.
            for j in range(3):

                # Small displacement for finite differences.
                displacement = np.zeros(3)
                displacement[j] = 1e-4

                # Force after positive displacement.
                force_plus, _ = calculate_force(
                    q + displacement, x, y, z,
                    atoms, c6, c12, kxy, kr, R
                )

                # Force after negative displacement.
                force_minus, _ = calculate_force(
                    q - displacement, x, y, z,
                    atoms, c6, c12, kxy, kr, R
                )

                # Hessian = negative derivative of force.
                hessian[:, j] = (
                    -(force_plus-force_minus)/2e-4
                )

            # Remove small numerical asymmetries.
            hessian = (hessian+hessian.T)/2

            # Check whether the Hessian is positive definite.
            stable = (
                hessian[0, 0] > 0
                and (
                    hessian[0, 0]*hessian[1, 1]
                    - hessian[0, 1]**2
                ) > 0
                and np.linalg.det(hessian) > 0
            )

            # Return the relaxed position if it is stable.
            if stable:
                return q, fz, True

            # Otherwise, find the least stable direction.
            _, eigenvectors = np.linalg.eigh(hessian)

            # Move slightly away from the unstable point.
            q = q + 0.03*eigenvectors[:, 0]

            # Restart the optimization parameters.
            velocity[:] = 0
            dt = 0.25
            alpha = 0.10
            good_steps = 0

            continue

        # Update the fictitious velocity.
        velocity += dt*force

        # Check whether the motion follows the force.
        if np.dot(velocity, force) > 0:

            # Count successful optimization steps.
            good_steps += 1

            # Gradually align velocity with the force.
            velocity = (
                (1-alpha)*velocity
                + alpha
                * np.sqrt(np.dot(velocity, velocity))
                * force/force_norm
            )

            # Increase the step size after stable progress.
            if good_steps > 5:
                dt = min(dt*1.1, 1.0)
                alpha *= 0.99

        else:

            # Reset the velocity if the motion is unstable.
            velocity[:] = 0

            # Reduce the numerical time step.
            dt *= 0.5

            # Reset the FIRE mixing parameter.
            alpha = 0.10
            good_steps = 0

        # Calculate the proposed displacement.
        dq = dt*velocity

        # Limit each optimization displacement to 0.08 Å.
        dq_norm = max(np.sqrt(np.dot(dq, dq)), 1e-15)
        dq *= min(1.0, 0.08/dq_norm)

        # Update the probe position.
        q += dq

    # Return failure if no stable solution was found.
    return q, 0.0, False


# =============================================================
# 4. SIMULATE THE AFM SCAN
# =============================================================

@njit(parallel=True)
def calculate_scan(
    xs, ys, height, amplitude, nodes,
    atoms, c6, c12, kxy, kr, R,
    cutoff, n_molecule
):

    """
    Relax the probe at every scan pixel and at multiple
    positions along the cantilever oscillation.

    Numba distributes independent pixels across CPU cores.
    """

    # Initialize the image with NaN for unconverged pixels.
    image = np.full((len(ys), len(xs)), np.nan)

    # Calculate the total number of scan pixels.
    n_pixels = len(xs)*len(ys)

    # Parallel loop over the image pixels.
    for index in prange(n_pixels):

        # Convert the linear index into image coordinates.
        iy = index//len(xs)
        ix = index % len(xs)

        # Position of the tip in the lateral plane.
        x = xs[ix]
        y = ys[iy]

        # Select nearby substrate atoms for efficiency.
        mask = (
            (atoms[:, 0]-x)**2
            + (atoms[:, 1]-y)**2
            < cutoff**2
        )

        # Always include every molecular atom.
        mask[:n_molecule] = True

        # Extract the selected atoms and LJ coefficients.
        local_atoms = atoms[mask]
        local_c6 = c6[mask]
        local_c12 = c12[mask]

        # Start with the probe below the metallic pivot.
        # A small lateral perturbation breaks exact symmetry.
        q = np.array([0.001, 0.0007, -R])

        # Track whether the relaxation succeeds.
        converged = True

        # Approach from a slightly larger tip-sample distance.
        for extra_height in (0.5, 0.25):

            # Calculate the current pivot height.
            z = height + amplitude + R + extra_height

            # Relax the probe before starting the oscillation.
            q, _, converged = relax_probe(
                q, x, y, z,
                local_atoms, local_c6, local_c12,
                kxy, kr, R
            )

            # Stop if the initial relaxation fails.
            if not converged:
                break

        # Skip this pixel if the approach failed.
        if not converged:
            continue

        # Initialize the force integration.
        integral = 0.0

        # Sample the upper-to-lower half oscillation.
        for node in nodes:

            # Instantaneous metallic tip pivot height.
            z = height + amplitude*node + R

            # Relax the CO at this oscillation position.
            q, fz, converged = relax_probe(
                q, x, y, z,
                local_atoms, local_c6, local_c12,
                kxy, kr, R
            )

            # Stop if the relaxation fails.
            if not converged:
                break

            # Accumulate the weighted vertical force.
            integral += fz*node

        # Store the mean weighted force.
        if converged:
            image[iy, ix] = integral/len(nodes)

    return image


# =============================================================
# 5. READ THE MOLECULAR GEOMETRY
# =============================================================

def read_xyz(xyz):

    """
    Read a molecule in standard XYZ format.

    First line: number of atoms.
    Second line: molecular name.
    Remaining lines: element, x, y, z in Å.
    """

    # Split the XYZ text into individual lines.
    lines = xyz.strip().splitlines()

    # Read the molecular name.
    name = lines[1].strip()

    # Read the chemical elements.
    elements = [
        line.split()[0]
        for line in lines[2:]
    ]

    # Read the atomic coordinates.
    atoms = np.array([
        [float(value) for value in line.split()[1:]]
        for line in lines[2:]
    ])

    # Check that the XYZ atom count is correct.
    if len(atoms) != int(lines[0]):
        raise ValueError("Incorrect number of atoms in XYZ.")

    # Check that each atom has three valid coordinates.
    if atoms.shape != (len(elements), 3):
        raise ValueError("Each atom requires x, y and z.")

    # Reject invalid numerical coordinates.
    if not np.all(np.isfinite(atoms)):
        raise ValueError("Invalid atomic coordinates.")

    # Center the molecule in the XY plane.
    atoms[:, :2] -= (
        atoms[:, :2].max(axis=0)
        + atoms[:, :2].min(axis=0)
    )/2

    # Set the highest molecular atom to z = 0.
    atoms[:, 2] -= atoms[:, 2].max()

    return name, elements, atoms


# =============================================================
# 6. GENERATE THE ATOMIC SUBSTRATE
# =============================================================

def create_fcc111(a, spacing, adsorption, layers, extent):

    """
    Generate a rigid FCC(111) atomic substrate.

    The triangular atomic layers follow ABC stacking.
    The molecular center is placed over an assumed hcp site.
    """

    # First primitive vector of the triangular lattice.
    a1 = np.array([a, 0.0])

    # Second primitive vector, rotated by 60 degrees.
    a2 = np.array([a/2, a*np.sqrt(3)/2])

    # Lateral displacement between consecutive layers.
    shift = (a1+a2)/3

    # Choose a sufficiently large number of lattice points.
    n = int(3*max(extent)/a) + 2

    # Generate lattice indices.
    i, j = np.meshgrid(
        np.arange(-n, n+1),
        np.arange(-n, n+1)
    )

    # Generate the triangular lattice coordinates.
    lattice = (
        i.ravel()[:, None]*a1
        + j.ravel()[:, None]*a2
    )

    # Store the individual atomic layers.
    substrate = []

    # Generate each substrate layer.
    for layer in range(layers):

        # Apply the ABC stacking displacement.
        xy = lattice + (1-layer % 3)*shift

        # Retain atoms inside the required substrate area.
        xy = xy[
            np.all(np.abs(xy) <= extent, axis=1)
        ]

        # Calculate the vertical position of the layer.
        z = -adsorption-layer*spacing

        # Combine the XY and Z coordinates.
        layer_atoms = np.c_[
            xy,
            np.full(len(xy), z)
        ]

        # Add the layer to the substrate.
        substrate.append(layer_atoms)

    # Combine all atomic layers into one array.
    if substrate:
        return np.concatenate(substrate)

    # Return an empty array if zero layers were requested.
    return np.empty((0, 3))


# =============================================================
# 7. PREPARE THE LENNARD-JONES PARAMETERS
# =============================================================

def prepare_lj(elements, n_molecule):

    """
    Calculate pairwise Lennard-Jones coefficients.

    U(r) = epsilon * [(R/r)^12 - 2*(R/r)^6]

    Mixing rules:
        R_ij = R_i + R_j
        epsilon_ij = sqrt(epsilon_i * epsilon_j)
    """

    # Check that parameters exist for every chemical element.
    for element in elements:
        if element not in LJ:
            raise ValueError(
                f"Missing Lennard-Jones parameters: {element}"
            )

    # Read the atomic radii and potential well depths.
    radii, epsilon = np.array([
        LJ[element]
        for element in elements
    ]).T

    # Read the parameters of the probe particle.
    probe_radius, probe_epsilon = LJ["O"]

    # Calculate the equilibrium distance for each pair.
    pair_radius = radii + probe_radius

    # Calculate the interaction energy of each pair.
    pair_epsilon = np.sqrt(epsilon*probe_epsilon)

    # Optionally scale only the molecule-probe interaction.
    pair_epsilon[:n_molecule] *= LJ_SCALE

    # Attractive Lennard-Jones coefficient.
    c6 = 2*pair_epsilon*pair_radius**6

    # Repulsive Lennard-Jones coefficient.
    c12 = pair_epsilon*pair_radius**12

    return c6, c12


# =============================================================
# 8. PLOT THE MOLECULE AND AFM IMAGE
# =============================================================

def plot_results(name, elements, molecule, xs, ys, df):

    """
    Display the molecular structure above the simulated
    AFM image, using identical spatial scales.
    """

    # Create the figure.
    fig = plt.figure(figsize=(8, 10))

    # Create two rows and a separate colorbar column.
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1, 0.035],
        hspace=0.32,
        wspace=0.08
    )

    # Upper panel: molecular geometry.
    top = fig.add_subplot(gs[0, 0])

    # Lower panel: simulated frequency shift.
    bottom = fig.add_subplot(
        gs[1, 0], sharex=top, sharey=top
    )

    # Dedicated axis for the frequency colorbar.
    cax = fig.add_subplot(gs[1, 1])

    # Convert element names to a NumPy array.
    elements = np.array(elements)

    # Approximate covalent radii for drawing bonds.
    covalent_radius = {
        "H": 0.31,
        "C": 0.76,
        "N": 0.71,
        "O": 0.66,
        "Cu": 1.32
    }

    # Conventional atom colors used in the structure plot.
    atom_colors = {
        "C": "#333333",
        "H": "#CCCCCC",
        "O": "#CC3333",
        "N": "#3366CC",
        "Cu": "#B87333"
    }

    # Determine which pairs of atoms are bonded.
    for i in range(len(molecule)):

        for j in range(i):

            # Calculate the interatomic distance.
            distance = np.linalg.norm(
                molecule[i]-molecule[j]
            )

            # Estimate a bond-length threshold.
            limit = 1.15*(
                covalent_radius.get(elements[i], 0.8)
                + covalent_radius.get(elements[j], 0.8)
            )

            # Draw the bond if the atoms are sufficiently close.
            if distance < limit:

                top.plot(
                    molecule[[i, j], 0],
                    molecule[[i, j], 1],
                    color="0.40",
                    linewidth=1.8,
                    zorder=1
                )

    # Draw each chemical element.
    for element in np.unique(elements):

        # Select atoms of this element.
        mask = elements == element

        # Use smaller markers for hydrogen.
        size = 24 if element == "H" else 45

        # Draw the atomic positions.
        top.scatter(
            molecule[mask, 0],
            molecule[mask, 1],
            s=size,
            color=atom_colors.get(element, "gray"),
            edgecolors="0.35",
            linewidths=0.5,
            zorder=3
        )

    # Add the molecular name and substrate.
    top.set_title(
        f"{name} / {SUBSTRATE_ELEMENT}(111)"
    )

    # Calculate the spatial size of each image pixel.
    dx = xs[1]-xs[0]
    dy = ys[1]-ys[0]

    # Determine the color scale.
    vmin, vmax = (
        (None, None)
        if COLOR_RANGE is None
        else COLOR_RANGE
    )

    # Display the simulated frequency shift.
    image = bottom.imshow(
        np.ma.masked_invalid(df),
        origin="lower",
        cmap="gray",
        interpolation="none",
        extent=(
            xs[0]-dx/2,
            xs[-1]+dx/2,
            ys[0]-dy/2,
            ys[-1]+dy/2
        ),
        vmin=vmin,
        vmax=vmax
    )

    # Display the absolute frequency shift in Hz.
    fig.colorbar(image, cax=cax, label="Δf (Hz)")

    # Count pixels that did not converge.
    failed = np.count_nonzero(~np.isfinite(df))

    # Display the experimental settings and calculated range.
    title = (
        f"CO-tip NC-AFM | h = {HEIGHT:.2f} Å | "
        f"A = {AMPLITUDE_PM:g} pm\n"
        f"Calculated Δf: {np.nanmin(df):.2f} "
        f"to {np.nanmax(df):.2f} Hz"
    )

    # Report convergence failures only if they occurred.
    if failed:
        title += f" | {failed} failed pixels"

    bottom.set_title(title, fontsize=11)

    # Use the same physical scale in both panels.
    for ax in (top, bottom):

        ax.set_aspect("equal")
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(ys[0], ys[-1])
        ax.set_ylabel("Y (Å)")

    # Position the scale bar in the lower-left corner.
    bar_x = xs[0] + 0.05*SCAN_X
    bar_y = ys[0] + 0.07*SCAN_Y

    # Draw the scale bar.
    bottom.plot(
        [bar_x, bar_x+SCALE_BAR_A],
        [bar_y, bar_y],
        color="white",
        linewidth=3,
        solid_capstyle="butt"
    )

    # Add the scale bar label.
    bottom.text(
        bar_x+SCALE_BAR_A/2,
        bar_y+0.02*SCAN_Y,
        f"{SCALE_BAR_A:g} Å",
        color="white",
        ha="center",
        fontsize=10
    )

    # Hide the upper panel's horizontal tick labels.
    top.tick_params(labelbottom=False)

    # Label the horizontal scan coordinate.
    bottom.set_xlabel("X (Å)")

    # Optionally save the figure before displaying it.
    if SAVE_IMAGE is not None:
        fig.savefig(
            SAVE_IMAGE,
            dpi=300,
            bbox_inches="tight"
        )

    # Display the final result.
    plt.show()

    return fig


# =============================================================
# 9. MAIN SIMULATION
# =============================================================

def simulate():

    """
    Prepare the molecular system, simulate the AFM scan
    and convert the calculated forces into frequency shifts.
    """

    # Check the principal numerical inputs.
    if HEIGHT <= 0 or AMPLITUDE_PM <= 0:
        raise ValueError("Height and amplitude must be positive.")

    if min(KXY, KR, K0, F0, R_CO) <= 0:
        raise ValueError("Invalid mechanical parameters.")

    if NX < 2 or NY < 2 or N_QUAD < 2:
        raise ValueError("Insufficient numerical resolution.")

    # Read the molecular structure.
    name, elements, molecule = read_xyz(XYZ)

    # Generate the horizontal scan coordinates.
    xs = np.linspace(-SCAN_X/2, SCAN_X/2, NX)

    # Generate the vertical scan coordinates.
    ys = np.linspace(-SCAN_Y/2, SCAN_Y/2, NY)

    # Add a margin to avoid substrate-edge artifacts.
    extent = (
        np.array([SCAN_X, SCAN_Y])/2
        + SUBSTRATE_CUTOFF + 2
    )

    # Generate the explicit atomic substrate.
    substrate = create_fcc111(
        SUBSTRATE_A,
        SUBSTRATE_D,
        ADSORPTION,
        SUBSTRATE_LAYERS,
        extent
    )

    # Combine molecular and substrate atoms.
    atoms = np.vstack([molecule, substrate])

    # Generate the corresponding chemical element list.
    all_elements = (
        elements
        + [SUBSTRATE_ELEMENT]*len(substrate)
    )

    # Calculate the Lennard-Jones pair coefficients.
    c6, c12 = prepare_lj(
        all_elements, len(molecule)
    )

    # Convert the amplitude from pm to Å.
    amplitude = AMPLITUDE_PM/100

    # Convert the amplitude from pm to meters.
    amplitude_m = AMPLITUDE_PM*1e-12

    # Generate integration points along the oscillation.
    nodes = np.cos(
        np.pi*(np.arange(N_QUAD)+0.5)/N_QUAD
    )

    # Convert the lateral spring constant to eV/Å².
    kxy = KXY/EV_A2_TO_N_M

    # Convert the radial spring constant to eV/Å².
    kr = KR/EV_A2_TO_N_M

    # Calculate the weighted vertical force at every pixel.
    force_image = calculate_scan(
        xs, ys,
        HEIGHT,
        amplitude,
        nodes,
        atoms,
        c6,
        c12,
        kxy,
        kr,
        R_CO,
        SUBSTRATE_CUTOFF,
        len(molecule)
    )

    # Convert the probe force into frequency shift.
    df = (
        -F0*EV_A_TO_N
        / (K0*amplitude_m)
        * force_image
    )

    # Optionally include long-range metallic tip attraction.
    if INCLUDE_METAL_TIP:

        # Effective sphere-plane separation in meters.
        distance = (
            HEIGHT + R_CO + ADSORPTION
            + amplitude*nodes
        )*1e-10

        # Sphere-plane van der Waals force in newtons.
        metal_force = (
            -HAMAKER*TIP_RADIUS_NM*1e-9
            / (6*distance**2)
        )

        # Integrate the metallic tip force.
        metal_df = (
            -F0/(K0*amplitude_m)
            * np.mean(metal_force*nodes)
        )

        # Add the physically calculated background contribution.
        df += metal_df

    # Stop if the entire image failed to converge.
    if not np.isfinite(df).any():
        raise RuntimeError("No scan pixels converged.")

    # Generate the molecular and AFM plots.
    fig = plot_results(
        name, elements, molecule, xs, ys, df
    )

    # Return the numerical data for further analysis.
    return df, fig


# =============================================================
# =============================================================
#                       USER INPUTS
# =============================================================
# =============================================================

# Change the parameters below to simulate different
# experimental conditions or molecular structures.


# -------------------------------------------------------------
# 1. AFM SENSOR
# -------------------------------------------------------------

# Resonance frequency of the cantilever or qPlus sensor (Hz).
# A higher frequency increases the calculated frequency shift.
F0 = 23165.0

# Spring constant of the macroscopic sensor (N/m).
# This is NOT the lateral stiffness of the CO molecule.
K0 = 1800.0

# Oscillation amplitude in picometers.
# This is the zero-to-peak amplitude, not peak-to-peak.
# The HBC reference experiment used 35 pm.
AMPLITUDE_PM = 35.0


# -------------------------------------------------------------
# 2. PROBE PARTICLE
# -------------------------------------------------------------

# Nominal mean oxygen-to-molecule distance in Å.
# The highest molecular atom defines z = 0.
# Closest nominal approach = HEIGHT - AMPLITUDE_PM/100.
# Decreasing this value generally increases repulsive contrast.
HEIGHT = 3.50

# Lateral stiffness of the functionalized tip (N/m).
# Smaller values permit greater lateral CO relaxation.
# Typical starting range for this model: 0.1 to 0.5 N/m.
# Very small values may cause unstable or multiple solutions.
KXY = 0.24

# Radial stiffness of the effective probe attachment (N/m).
# Controls compression and extension of the probe.
# This is an effective spring, not the isolated C-O bond.
KR = 20.0

# Equilibrium distance between the metallic pivot and probe (Å).
# This effective length is NOT the physical C-O bond length.
R_CO = 4.0


# -------------------------------------------------------------
# 3. SUBSTRATE
# -------------------------------------------------------------

# Chemical element of the FCC(111) substrate.
SUBSTRATE_ELEMENT = "Cu"

# Distance between the highest molecular atom
# and the uppermost substrate plane (Å).
# For a planar molecule, this is its adsorption height.
# This value is an approximation for the HBC example.
ADSORPTION = 2.34

# Nearest-neighbor distance within the substrate plane (Å).
SUBSTRATE_A = 2.556

# Vertical separation between FCC(111) atomic layers (Å).
SUBSTRATE_D = 2.087

# Number of explicit atomic substrate layers.
# Use zero to remove the atomic substrate contribution.
SUBSTRATE_LAYERS = 3

# Lateral substrate cutoff around each scan pixel (Å).
# Larger values include more atoms but increase computation time.
SUBSTRATE_CUTOFF = 12.0


# -------------------------------------------------------------
# 4. LONG-RANGE METALLIC TIP INTERACTION
# -------------------------------------------------------------

# Include a sphere-plane van der Waals approximation.
# This adds an attractive frequency-shift background.
INCLUDE_METAL_TIP = True

# Effective metallic tip radius in nanometers.
# Estimated parameter, not a measured tip geometry.
TIP_RADIUS_NM = 20.0

# Effective Hamaker constant in joules.
# Controls the magnitude of the long-range attraction.
HAMAKER = 1e-19


# -------------------------------------------------------------
# 5. LENNARD-JONES PARAMETERS
# -------------------------------------------------------------

# Global scaling of molecule-probe interaction energies.
# 1.0 = original parameters.
# 0.5 = half the original pair interaction energy.
# The substrate-probe interaction remains unchanged.
LJ_SCALE = 1.0

# Each element is defined by:
#
#     (atomic radius in Å, potential well depth in eV)
#
# The pair equilibrium distance is the sum of the radii.
# The pair well depth is their geometric mean.
#
# These are effective classical force-field parameters,
# not ab initio calculations of Pauli repulsion.
#
# Additional elements can be introduced here if needed.

LJ = {
    "H":  (1.4870, 0.000681),
    "C":  (1.9080, 0.003729),
    "N":  (1.7800, 0.007372),
    "O":  (1.6612, 0.009106),
    "Cu": (2.2300, 0.010000)
}


# -------------------------------------------------------------
# 6. SCAN SETTINGS
# -------------------------------------------------------------

# Horizontal and vertical scan dimensions in Å.
SCAN_X = 20.0
SCAN_Y = 20.0

# Number of pixels along each scan direction.
# Higher values increase spatial sampling and runtime.
# Start with 61 x 61 for quick tests.
NX = 121
NY = 121

# Number of integration points along the oscillation.
# Increasing this value improves the numerical integration.
N_QUAD = 12

# Frequency-shift display range in Hz.
# None automatically uses the calculated minimum and maximum.
# A fixed range is useful when comparing different simulations.
# This setting does not modify the numerical data.
COLOR_RANGE = None

# Length of the scale bar in Å.
SCALE_BAR_A = 5.0

# Set a filename to save the resulting image.
# Example: SAVE_IMAGE = "hbc.png"
# None displays the image without saving a file.
SAVE_IMAGE = None


# -------------------------------------------------------------
# 7. MOLECULAR GEOMETRY
# -------------------------------------------------------------

# Standard XYZ format:
#
#     Number of atoms
#     Molecular name
#     Element X Y Z
#
# All coordinates must be in Å.
#
# Replace this block to simulate another molecule.
# The geometry will automatically be centered in XY,
# with its highest atom positioned at z = 0.
#
# The default example is idealized planar HBC.
# C-C distance: approximately 1.42 Å.
# C-H distance: approximately 1.085 Å.
#
# This is not an experimentally refined adsorption geometry.

XYZ = """60
Hexabenzocoronene C42H18
C -5.680000  0.000000 0.000000
C -4.970000 -1.229756 0.000000
C -4.970000  1.229756 0.000000
C -3.550000 -3.689268 0.000000
C -3.550000 -1.229756 0.000000
C -3.550000  1.229756 0.000000
C -3.550000  3.689268 0.000000
C -2.840000 -4.919024 0.000000
C -2.840000 -2.459512 0.000000
C -2.840000  0.000000 0.000000
C -2.840000  2.459512 0.000000
C -2.840000  4.919024 0.000000
C -1.420000 -4.919024 0.000000
C -1.420000 -2.459512 0.000000
C -1.420000  0.000000 0.000000
C -1.420000  2.459512 0.000000
C -1.420000  4.919024 0.000000
C -0.710000 -3.689268 0.000000
C -0.710000 -1.229756 0.000000
C -0.710000  1.229756 0.000000
C -0.710000  3.689268 0.000000
C  0.710000 -3.689268 0.000000
C  0.710000 -1.229756 0.000000
C  0.710000  1.229756 0.000000
C  0.710000  3.689268 0.000000
C  1.420000 -4.919024 0.000000
C  1.420000 -2.459512 0.000000
C  1.420000  0.000000 0.000000
C  1.420000  2.459512 0.000000
C  1.420000  4.919024 0.000000
C  2.840000 -4.919024 0.000000
C  2.840000 -2.459512 0.000000
C  2.840000  0.000000 0.000000
C  2.840000  2.459512 0.000000
C  2.840000  4.919024 0.000000
C  3.550000 -3.689268 0.000000
C  3.550000 -1.229756 0.000000
C  3.550000  1.229756 0.000000
C  3.550000  3.689268 0.000000
C  4.970000 -1.229756 0.000000
C  4.970000  1.229756 0.000000
C  5.680000  0.000000 0.000000
H -6.765000  0.000000 0.000000
H -5.512500 -2.169394 0.000000
H -5.512500  2.169394 0.000000
H -4.635000 -3.689268 0.000000
H -4.635000  3.689268 0.000000
H -3.382500 -5.858662 0.000000
H -3.382500  5.858662 0.000000
H -0.877500 -5.858662 0.000000
H -0.877500  5.858662 0.000000
H  0.877500 -5.858662 0.000000
H  0.877500  5.858662 0.000000
H  3.382500 -5.858662 0.000000
H  3.382500  5.858662 0.000000
H  4.635000 -3.689268 0.000000
H  4.635000  3.689268 0.000000
H  5.512500 -2.169394 0.000000
H  5.512500  2.169394 0.000000
H  6.765000  0.000000 0.000000"""


# =============================================================
# RUN THE SIMULATION
# =============================================================

# Run when executed as a script or inside a Jupyter cell.
if __name__ == "__main__":
    df, fig = simulate()
