"""
Threshold analysis for the compressed-beam coupled oscillator system.

The equations of motion for the cosine (c) and sine (s) mode amplitudes are:

    I c'' + gamma c' + a_c c + b_c c^3 + delta c s^2 + K_a s = 0
    I s'' + gamma s' + a_s s + b_s s^3 + delta s c^2 - K_a c = 0

where the beam-mechanics coefficients are:

    a_c   = E I pi^4 / (4 L^3)  -  E A pi^2 / (4 L^2) * dL
    a_s   = 4 E I pi^4 / L^3    -  E A pi^2 / L^2     * dL
    b_c   = E A pi^4 / (32 L^3)
    b_s   = E A pi^4 / (2 L^3)
    delta = E A pi^4 / (4 L^3)

This file computes and plots three thresholds in the (K_a, dL) plane:

  1. Pitchfork bifurcation at the origin: K_a = sqrt(-4 a_c a_s)
  2. Damped Hopf bifurcation at the origin (several damping levels)
  3. SNIC (Saddle-Node on Invariant Circle) bifurcation

--- SNIC threshold derivation ---
Fixed points (c*, s*) satisfy the static balance:
    a_c c + b_c c^3 + delta c s^2 + K_a s = 0       ... (1)
    a_s s + b_s s^3 + delta s c^2 - K_a c = 0       ... (2)

Writing c = r cos(phi), s = r sin(phi):

  Radial condition (eq1 * cos(phi) + eq2 * sin(phi)):
      r^2 = -N(phi) / D(phi)
  where
      N(phi) = a_c cos^2(phi) + a_s sin^2(phi)
      D(phi) = b_c cos^4(phi) + 2 delta cos^2(phi) sin^2(phi) + b_s sin^4(phi)

  Real solutions require N(phi) < 0 (D is always positive).

  Angular condition (eq2 * cos(phi) - eq1 * sin(phi), divided by r):
      K_a = (sin(2 phi) / 2) * [ (a_s - a_c) + r^2 * P(phi) ]
  where
      P(phi) = (delta - b_c) cos^2(phi) + (b_s - delta) sin^2(phi)

  Substituting r^2:
      K_a(phi) = (sin(2 phi) / 2) * [ (a_s - a_c) - N(phi) P(phi) / D(phi) ]

The SNIC threshold is the maximum of K_a(phi) over valid phi (where N < 0):
    K_a^SNIC(dL) = max_{phi: N(phi)<0}  K_a(phi; dL)

At K_a = K_a^SNIC the last pair of saddle + stable fixed points merges on an
invariant circle, generating a limit cycle (SNIC bifurcation).
"""

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Geometry (100 x 10 x 3 mm beam)
# --------------------------------------------------
L = 0.100        # m
b_w = 0.010      # m  (width)
h = 0.003        # m  (thickness)
A = b_w * h
I_area = b_w * h**3 / 12

# Material (representative silicone modulus)
E = 2.0e6        # Pa

pi = np.pi

# --------------------------------------------------
# Beam mechanics coefficients
# --------------------------------------------------
def a_c(dL):
    return E * I_area * pi**4 / (4 * L**3) - E * A * pi**2 / (4 * L**2) * dL

def a_s(dL):
    return 4 * E * I_area * pi**4 / L**3 - E * A * pi**2 / L**2 * dL

# Nonlinear coefficients (independent of dL)
b_c   = E * A * pi**4 / (32 * L**3)
b_s   = E * A * pi**4 / (2  * L**3)
delta = E * A * pi**4 / (4  * L**3)

# --------------------------------------------------
# Threshold 1: Pitchfork bifurcation at origin
#   K_a^2 = -4 a_c a_s
# --------------------------------------------------
def Ka_pitchfork(dL):
    ac = a_c(dL)
    aS = a_s(dL)
    val = -4 * ac * aS
    Ka = np.full_like(dL, np.nan, dtype=float)
    mask = val >= 0
    Ka[mask] = np.sqrt(val[mask])
    return Ka, mask

# --------------------------------------------------
# Threshold 2: Hopf bifurcation at origin (with damping)
#   K_a^2 = (a_c - a_s)^2 + r * (a_c + a_s)   where r = gamma^2 / I_dyn
# --------------------------------------------------
def Ka_hopf_damped(dL, r):
    ac = a_c(dL)
    aS = a_s(dL)
    val = (ac - aS)**2 + r * (ac + aS)
    Ka = np.full_like(dL, np.nan, dtype=float)
    mask = (ac + aS) > 0
    mask = mask & (val >= 0)
    Ka[mask] = np.sqrt(val[mask])
    return Ka, mask

# --------------------------------------------------
# Threshold 3: SNIC bifurcation
#
# K_a(phi) = sin(2 phi)/2 * [ (a_s - a_c) - N(phi)*P(phi)/D(phi) ]
#
# where (only valid when N(phi) < 0):
#   N = a_c cos^2 + a_s sin^2
#   D = b_c cos^4 + 2 delta cos^2 sin^2 + b_s sin^4
#   P = (delta - b_c) cos^2 + (b_s - delta) sin^2
#
# K_a^SNIC = max_{phi: N<0} K_a(phi)
# --------------------------------------------------
_PHI_EPSILON = 1e-8   # small offset to avoid sin(2phi)=0 at the boundaries

def Ka_snic(dL_arr, n_phi=100000):
    """
    Compute the SNIC threshold as a function of compression dL.

    Parameters
    ----------
    dL_arr : array_like
        Array of compression values (m).
    n_phi : int
        Angular resolution for the phi sweep (higher = more accurate).

    Returns
    -------
    Ka_snic_vals : ndarray
        SNIC threshold K_a for each dL value (NaN where no SNIC exists).
    """
    dL_arr = np.asarray(dL_arr, dtype=float)
    phi = np.linspace(_PHI_EPSILON, np.pi / 2 - _PHI_EPSILON, n_phi)   # phi in (0, pi/2)

    cos2    = np.cos(phi) ** 2                  # (n_phi,)
    sin2    = np.sin(phi) ** 2
    sin2phi = np.sin(2 * phi)

    # phi-only prefactors
    D = b_c * cos2**2 + 2 * delta * cos2 * sin2 + b_s * sin2**2   # (n_phi,)
    P = (delta - b_c) * cos2 + (b_s - delta) * sin2               # (n_phi,)

    ac = a_c(dL_arr)   # (ndl,)
    aS = a_s(dL_arr)   # (ndl,)

    # N[i, j] = ac[i]*cos2[j] + aS[i]*sin2[j]  shape: (ndl, n_phi)
    N = ac[:, None] * cos2[None, :] + aS[:, None] * sin2[None, :]

    # r^2 = -N/D  (valid only where N < 0)
    r2 = np.where(N < 0, -N / D[None, :], np.nan)

    # K_a(phi) = sin(2phi)/2 * [(a_s - a_c) + r^2 * P]
    Ka_phi = 0.5 * sin2phi[None, :] * ((aS - ac)[:, None] + r2 * P[None, :])

    # Keep only positive Ka values at valid phi
    Ka_phi = np.where(np.isfinite(Ka_phi) & (Ka_phi > 0), Ka_phi, np.nan)

    # SNIC threshold = maximum over phi
    # (suppress expected all-NaN warning for dL values with no valid phi)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        Ka_snic_vals = np.nanmax(Ka_phi, axis=1)

    # Return NaN where no positive solution exists
    Ka_snic_vals = np.where(np.isfinite(Ka_snic_vals), Ka_snic_vals, np.nan)
    return Ka_snic_vals


# --------------------------------------------------
# Main: compute and plot all thresholds
# --------------------------------------------------
if __name__ == "__main__":
    dL = np.linspace(0, 0.6e-3, 2500)

    Ka_pf, _   = Ka_pitchfork(dL)
    Ka_sn      = Ka_snic(dL)

    r_list = [0.0, 10, 200.0]   # gamma^2 / I_dyn — increasing damping

    plt.figure(figsize=(7, 7))

    # Pitchfork
    plt.plot(Ka_pf, dL * 1e3, label=r'Pitchfork: $K_a=\sqrt{-4a_c a_s}$')

    # Hopf curves
    for r in r_list:
        Ka_hd, mask = Ka_hopf_damped(dL, r)
        lbl = fr'Hopf damped: $\gamma^2/I={r:g}$'
        plt.plot(Ka_hd[mask], dL[mask] * 1e3, label=lbl)

    # Hopf existence limit a_c + a_s = 0
    dL_max = (17 / 5) * (I_area / A) * (pi**2 / L)
    plt.axhline(dL_max * 1e3, linestyle='--', label=r'Hopf overdamped')

    # SNIC threshold
    plt.plot(Ka_sn, dL * 1e3, color='black', linewidth=2.5, linestyle='-',
             label=r'SNIC: $K_a^{\rm SNIC}$')

    plt.xlabel(r'$K_a$ (N·m)')
    plt.ylabel(r'$\Delta L$ (mm)')
    plt.title('Pitchfork, Hopf and SNIC thresholds at the origin\n'
              '100×10×3 mm silicone beam (E=2 MPa)')
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.xlim(0, 15)
    plt.savefig('threshold_plot.png', dpi=150)
    plt.show()

    print(f'dL_max (Hopf overdamped) = {dL_max * 1e3:.4f} mm')
