"""Physical and numerical parameters for the feature-fill level-set model (via or trench).

Ported verbatim from research/via_fill_sim/params.py (read-only reference) + `geometry` switch.
Units everywhere: cm, s, mol, A, V, K (concentrations in mol/cm3, lengths in cm unless a name ends in _um).
Defaults are the literature set from R1_params.json (2026-10-26):
  Braun et al. JES 166:D3259 (2019) / JES 167:013510 (2020) Cl-/polyether S-NDR set (high k_plus),
  D_Cu from NIST/Braun, kappa estimated, kinetics referred to 22 C.
Replace any of them by constructing  Params(k_minus=3e5, ...)  or  dataclasses.replace(p, ...).
Every number here is a *placeholder for this bath* (suppressor identity, Ea, kappa are not measured).

Transport switch: `transport="enhanced"` (default) keeps the constant migration enhancement
D_c = E_mig*D_cu and kappa = kappa_22(T), bit-identical to the pre-Task-6 engine.  `transport="tertiary"`
sets D_c = D_cu and adds explicit Cu2+/H+/SO4^2- transport with Scharfetter-Gummel face fluxes and a
locally evaluated kappa = F^2/(RT) sum z_i^2 D_i c_i (feature/engine/fields.py, StepSolver tertiary
path).  See research/tertiary_transport_notes.md."""
from __future__ import annotations
import math
from dataclasses import dataclass, field, asdict
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from ...core.constants import F, M_CU, RHO_CU   # identical values to the research engine

# R_GAS kept at the research-engine value 8.314 (platesim.core.constants has 8.314462618; using it
# would shift Arrhenius i0 by ~0.005 % and break the bit-identical via regression in the tests)
R_GAS = 8.314          # J/(mol K)

# Molar volume of solid Cu [m3/mol], from the same constants the growth velocity uses (M_CU g/mol,
# RHO_CU g/cm3).  Entered into the Gibbs-Thomson shift eta_GT = -gamma * Omega * kappa / (2F) (plan v2 D6).
OMEGA_CU_M3_MOL = (M_CU * 1e-3) / (RHO_CU * 1e3)      # ~7.09e-6 m3/mol


# ---------------------------------------------------------------- transport helpers (copied from
# research/agent_reports_2026-10-17/fill_model_v2.py so this folder is self-contained)
def _eta_water(T):
    """Water viscosity proxy (Vogel form) used for Stokes-Einstein scaling, T in C."""
    return 2.414e-5 * 10 ** (247.8 / (T + 273.15 - 140))


def stokes_einstein_factor(T_C, T_ref_C=25.0):
    """D(T)/D(T_ref) by Stokes-Einstein: (T/Tref) * eta(Tref)/eta(T)."""
    return ((T_C + 273.15) / (T_ref_C + 273.15)) * (_eta_water(T_ref_C) / _eta_water(T_C))


def migration_enhancement(c_cu, others):
    """E = 1 + (2/c0) * int c_Cu dphi (steady 1-D Nernst-Planck, electroneutral, only Cu2+ reacts).
    others: list of (z, c_bulk) for the non-reacting ions (mol/L). Identical to fill_model_v2.enhancement."""
    def ccu(phi):
        return -sum(z * c * np.exp(-z * phi) for z, c in others) / 2.0
    assert abs(ccu(0) - c_cu) < 1e-6 * max(1, c_cu), 'bulk not electroneutral'
    phiL = brentq(ccu, -40, 0)
    integral, _ = quad(ccu, phiL, 0)
    return 1 + 2 * integral / c_cu


def default_enhancement():
    """E for the Nano3D bath: Cu 65 g/L as CuSO4 + H2SO4 8 g/L (fully dissociated). ~1.67."""
    cu = 65 / M_CU
    h2so4 = 8 / 98.079
    return migration_enhancement(cu, [(+1, 2 * h2so4), (-2, cu + h2so4)])


# ---------------------------------------------------------------- the parameter set
@dataclass
class Params:
    # ---- bath / electrolyte
    c_bulk: float = 65 / M_CU * 1e-3          # mol/cm3 Cu2+
    D_cu25: float = 2.65e-6                    # cm2/s at 25 C (NIST / Braun), SE scaling with T
    E_mig: float = field(default_factory=default_enhancement)   # migration enhancement, D_eff = E * D_Cu
    kappa_22: float = 0.065                    # S/cm at 22 C
    kappa_per_K: float = 0.018                 # fractional change per K
    # ---- tertiary transport (explicit Cu2+ / H+ / sulfate, local kappa; Params.transport switch)
    # 'enhanced' (default, legacy): D_c = E_mig*D_cu and kappa = kappa_22(T).  Bit-identical to the
    # pre-Task-6 engine.  'tertiary': D_c = D_cu (migration comes from the explicit potential), the
    # species Cu2+/H+/SO4^2- are transported with Scharfetter-Gummel face fluxes and
    # kappa = F^2/(RT) sum z^2 D c is evaluated locally.  See research/tertiary_transport_notes.md.
    transport: str = "enhanced"                # 'enhanced' | 'tertiary'
    D_H25: float = 9.31e-5                     # cm2/s, H+ at 25 C (limiting conductivity, aqion/CRC)
    D_SO425: float = 1.07e-5                   # cm2/s, SO4^2- at 25 C
    c_h_bulk: float = field(default_factory=lambda: 2 * (8 / 98.079) * 1e-3)            # mol/cm3 H+
    c_so4_bulk: float = field(default_factory=lambda: (65 / M_CU + 8 / 98.079) * 1e-3)   # mol/cm3 SO4
    # Ka2 of HSO4- -> H+ + SO4 (mol/L).  Recorded for the pool re-equilibration; the default bath
    # treatment is fully dissociated (HSO4 = 0), so the tertiary path does not use it unless a caller
    # sets it.  Notes: 1.0e-2 at 25 C, ~1.05e-2 at 22 C.
    Ka2: float | None = 1.05e-2
    tertiary_inner: int = 2                    # inner species -> kappa -> potential passes per sweep
    tertiary_chi_max: float = 30.0             # |chi| cap per face (Bernoulli argument, ~0.77 V)
    # ---- kinetics (22 C reference, Arrhenius on all i0)
    i0_u: float = 2.0e-3                       # A/cm2, unsuppressed, at c_bulk
    alpha_u: float = 0.5
    i0_s: float = 1.3e-5                       # A/cm2, suppressed
    alpha_s: float = 0.5
    i0_a: float = 2.0e-3                       # A/cm2, anodic (reverse) exchange
    alpha_a: float = 1.5
    Ea_i0: float = 35e3                        # J/mol
    T_ref_C: float = 22.0
    # ---- suppressor S-NDR (Wheeler/Moffat/Josell type; Braun high-k set)
    suppressor: bool = True                    # False -> theta = 0 everywhere (no suppressor)
    s_bulk: float = 8e-8                       # mol/cm3 (80 umol/L)
    D_s25: float = 1.0e-6                      # cm2/s at 25 C (SE scaling)
    Gamma: float = 9.2e-12                     # mol/cm2 (saturation coverage)
    k_plus: float = 2.5e9                      # cm3/(mol s)  (k_plus*s_bulk = 200 /s)
    k_minus: float = 1.0e6                     # 1/cm of growth: rate = k_minus * v[cm/s] in 1/s.  TUNED (V5): literature
                                               # value 1e5 (Braun 2020) never breaks down in a 30-100 um via; the
                                               # breakdown threshold lies between 6e5 and 1e6 at 2.5 mA/cm2, 40 C
    theta0: float = 0.0                        # initial coverage
    s_transient: bool = True                   # include dS/dt storage in the suppressor equation
    k_rd: float = 0.0                          # reverse-pulse suppressor desorption (calibration parameter)
    # ---- optional CEAC accelerator coverage (off by default)
    use_accel: bool = False
    c_acc: float = 5e-9                        # mol/cm3
    k_acc: float = 1.76e6                      # cm3/(mol s)
    b_acc: float = 4.5e-3 / 2.6e-5             # i0 multiplier slope: i0 *= (1 + b_acc*theta_a)
    # ---- transported accelerator (3-D additives port phase 2; tile3d/additives3d.py).
    # The 2-D engine never transports the accelerator (it uses the bulk c_acc at the front), so these
    # constants are NEW here and every one of them is a judgement value [J], not a measurement:
    #   D_acc25   SPS/MPS-class molecule in the 64 um Nernst layer; 1e-6 cm2/s is the same order as the
    #             polyether suppressor (Braun D ~ 1e-10 m2/s) and gives a diffusion length sqrt(D dt) ~ 35 um
    #             over a 120 s step, i.e. comparable to delta.  [J]
    #   Gamma_acc monolayer capacity ~ a few percent of the Cu(111) site density (2.4e-9 mol/cm2).  [J]
    #   k_inc_a   burial/incorporation of the adsorbate by the growing front, the 2-D AdditiveSet default.  [J]
    D_acc25: float = 1.0e-6                    # cm2/s at 25 C (Stokes-Einstein scaled)
    Gamma_acc: float = 1.0e-10                 # mol/cm2 accelerator saturation coverage [J]
    k_inc_a: float = 1.0e5                     # 1/cm incorporation by the advancing front [J]
    k_des_a: float = 0.0                       # 1/s thermal desorption (2-D accelerator: none) [J]
    # ---- 3-D CEAC carried accelerator (Phase 3 step 2, tile3d/sim.py + fields.py).  Off by default:
    # both flags only act when additives is 'cl_ndr' or 'acc' and pulse_coverage == 'mean' (derived below).
    # ceac carries theta_a as a real surface state advanced by ceac_carry_step instead of the algebraic
    # quasi-steady coverage; ceac_smooth Gaussian-smooths psi before evaluating its front curvature.
    ceac: bool = False                         # opt-in carried accelerator coverage [J]
    ceac_smooth: bool = False                  # smooth the CEAC curvature source [J]
    # ---- pulse-resolved additive coverages (3-D tile Phase 4 Level A, tile3d/fields.py).
    # All three are uncalibrated [J]: the stripping rates are per unit local anodic current
    # density, the return fraction is the share of stripped accelerator that re-enters the
    # electrolyte instead of being destroyed.
    pulse_coverage: str = "mean"               # 'mean' (cycle-mean quasi-steady) | 'resolved' (Level A) [J]
    k_strip_s: float = 0.0                     # 1/s per A/cm2 of local anodic current (suppressor) [J]
    k_strip_a: float = 0.0                     # 1/s per A/cm2 of local anodic current (accelerator) [J]
    strip_return_a: float = 1.0                # fraction of stripped accelerator returned to solution [J]
    # ---- convection / boundary layer
    delta_um: float = 20.0                     # diffusion boundary layer above the field
    D_t0: float = 1e-3                         # cm2/s eddy diffusivity at the via mouth
    k_mix: float = 1.0                         # well-mixed depth in via diameters (0-1.6)
    # ---- resolved cavity flow (trench_full only; the LBM solve is lazy-imported by sim.py)
    flow_every: int = 10                       # re-solve the cavity flow every N level-set steps
    flow_move_cells: float = 1.0               # ... or when the front has moved this many cells
    flow_shear_s: float | None = None          # wall shear rate 1/s: None -> from delta_um; 0 -> no flow
    # Discretisation of the advective transport of Cu2+ and suppressor by the resolved flow.
    # 'gradient' (default): upwind  sum_faces F_f (c_f - c_P), i.e. u.grad(c).  Every row of the operator
    #   sums to zero, so a uniform concentration is preserved even when the face fluxes of the LBM velocity
    #   field are NOT discretely divergence free (they are not: cell-mean interpolation + the truncation at
    #   the Dirichlet top plane leave the column sums of +div(Hs u c) non-zero, which used to inject a
    #   spurious source/sink -c div(Hs u) into every cell and rippled the trench_full field: 74-111 um
    #   bumps on the shoulders with the divergence form vs a flat 83.0-83.5 um with 'gradient').
    # 'divergence': legacy conservative form +div(Hs u c) (column sums zero).  Kept only for comparison;
    #   it is not discretely stable against the LBM flux imbalance and re-introduces the ripple.
    adv_form: str = "gradient"                 # 'gradient' | 'divergence'
    # ---- solver for the resolved cavity flow (trench_full only; see sim.ViaSim.cavity_flow)
    # 'lbm' (default, bit-identical legacy path): platesim.trenchflow.cavity_lbm, cell-centred velocities
    #   interpolated to the faces by StepGeom.face_fluxes and discretised according to adv_form above.
    # 'stokes': platesim.trenchflow.stokes.solve_stokes, whose MAC face velocities are discretely
    #   divergence free.  The advective operator of every advected species is then ALWAYS the conservative
    #   'divergence' form built directly from those face fluxes (StepGeom.mac_face_fluxes: no
    #   interpolation, no Hs weighting) plus the open-top boundary flux through the Dirichlet plane, so
    #   adv_form is IGNORED for this path (it only selects the LBM discretisation).  With that operator the
    #   Cu2+ balance closes (cu_balance_rel) because the advective net influx through the plane is counted.
    # The flow itself is only used for geometry='trench_full' (periodic x); otherwise both solvers are idle.
    flow_solver: str = "lbm"                   # 'lbm' | 'stokes'
    # Discretisation of the advective face flux of the Cu2+/suppressor equations.  Only used when
    # flow_solver='stokes' (the LBM path keeps adv_form/upwind and is bit-identical for either value).
    # 'upwind' (default): separate diffusive conductance g plus the first-order upwind advective flux F
    #   (i.e. today's Stokes result, bit for bit).  At dx 8 um the cell Peclet number F/g ~ 70, so the
    #   numerical diffusion u dx/2 >> D swamps the physical one and the fill profile is grid dependent.
    # 'sg': exponentially fitted (Scharfetter-Gummel) face flux  N = g [B(-P) c_p - B(P) c_q],
    #   P = F/g, B(x) = x/(exp(x)-1), replacing the separate g + F on every interior stencil face.
    #   P -> 0 recovers pure diffusion, P >> 1 recovers upwind, and it is exact for the steady 1-D
    #   advection-diffusion problem with constant coefficients, so the solution is grid independent in
    #   the boundary-layer sense.  The top Dirichlet plane keeps its diffusive coupling plus the upwind
    #   advective terms (it is a modelling boundary, not a resolved face).  Not available for
    #   transport='tertiary' (derive raises NotImplementedError).
    adv_scheme: str = "upwind"                 # 'upwind' | 'sg' | 'tvd'
    # 'tvd' (plan v2 C1): second-order limited (MUSCL / van Leer) advective face values on the Stokes MAC
    #   fluxes, applied by deferred correction on top of the upwind operator (Stokes path only).
    # ---- plan v2 wave-b switches: all OFF / legacy by default, so every default run is unchanged
    # Solutal buoyancy (plan v2 D4): Boussinesq body force rho0 * beta * (c - c_bulk) * g in the Stokes
    # flow (flow_solver='stokes', geometry='trench_full' only).  Depleted electrolyte is lighter.
    buoyancy: bool = False
    gravity_dir: tuple = (0.0, -1.0)           # unit (g_x, g_z) in the trench cross-section; (0, 0) = gravity
                                               # along the trench (out of plane: no in-plane body force).  A
                                               # vertical coupon has gravity in the wafer plane, i.e. (+-1, 0)
                                               # or (0, 0) depending on the trench orientation on the coupon.
    beta_cu_L_mol: float = 0.15                # solutal expansion coefficient of CuSO4, L/mol [J, not measured]
    g_cm_s2: float = 981.0
    # Bath speciation in the tertiary path (plan v2 D1 / A3): HSO4- <-> H+ + SO4^2- (Ka2 above) and the
    # CuSO4^0 ion pair, re-equilibrated locally (platesim.core.speciation).  transport='tertiary' only.
    speciation: bool = False
    logK_ip: float = 2.3                       # log10 of the CuSO4^0 ion-pair constant [J, not verified]
    activity: str = "davies"                   # 'ideal' | 'davies' | 'bdot' (core.speciation)
    # ---- plan v2 D2: full additive system.  Switch:
    #   'legacy' (default): today's single transported suppressor (Cl factor implicitly 1), non-transported
    #            accelerator behind use_accel, no leveller.  BIT-IDENTICAL to the pre-D2 engine.
    #   'cl_ndr'          : + chloride coverage theta_cl per interface cell, computed from the BULK Cl-
    #            concentration c_cl_bulk (no Cl transport, see the justification below) and the local growth
    #            velocity; the suppressor adsorption rate is gated by theta_cl**n_cl (Braun et al. 2019/2020
    #            Cl-/polyether co-adsorption S-NDR), which feeds the existing theta_be balance in place of
    #            k_plus*s_bulk*s_t and the transported-suppressor sink coefficient.
    #   'full'            : 'cl_ndr' + the CEAC accelerator (area-conserving, curvature term, displacing the
    #            suppressor; p.c_acc/p.k_acc/p.b_acc as in use_accel) + a TRANSPORTED leveller (same machinery
    #            as the suppressor: diffusion + Dirichlet bulk + interface sink) whose coverage blocks i0, and
    #            reverse-pulse coverage desorption (additives.reverse_pulse_desorption, p.k_rd) on a PR recipe.
    # Cl- transport justification: the net irreversible Cl- consumption at the front is only the burial term
    # k_inc_cl * v * Gamma_cl * theta_cl (~1e-12 mol/cm2/s at v ~ 1e-6 cm/s, theta_cl ~ 0.1), i.e. ~1e-7 A/cm2
    # equivalent, because thermal desorption returns Cl- to the boundary layer.  The pure-diffusion supply limit
    # for 1 mM Cl- (D ~ 2e-5 cm2/s) at delta = 64 um is F D c/delta ~ 0.3 mA/cm2, some 3e3 times larger, so Cl-
    # is NOT transport limited at the 5-30 mA/cm2 of these runs and the bulk concentration is used at the front.
    # The assumption degrades below ~1 uM Cl- or with a much larger k_inc_cl [J].
    additives: str = "legacy"                  # 'legacy' | 'cl_ndr' | 'full'
    c_cl_bulk: float = 1.0e-6                  # mol/cm3 bulk Cl- (1 mM, Braun high-k S-NDR set [B19])
    # Cl- adlayer + suppressor constants used by the 3-D tile engine's Phase-1 coverages
    # (tile3d/additives3d.py).  The defaults are exactly the 2-D values (AdditiveSet in
    # feature/engine/additives.py and s_bulk/Gamma/k_plus/k_minus above) so the port introduces no
    # new calibration; the Cl- and k_des marks are [J] there and stay [J] here.
    k_cl: float = 1.0e-3                       # cm/s Cl- adsorption velocity (=> k_ads = 1e6 cm3/mol/s)
    Gamma_cl: float = 1.0e-9                   # mol/cm2 Cl adlayer
    k_des_cl: float = 10.0                     # 1/s thermal Cl desorption [J]
    k_inc_cl: float = 1.0e4                    # 1/cm Cl burial by the advancing front [J]
    n_cl: float = 1.0                          # Cl gate exponent of the suppressor rate [J]
    k_des_s: float = 0.0                       # 1/s suppressor thermal desorption (2-D: 0) [J]
    cov_relax: float = 0.5                     # outer-loop relaxation of the 3-D coverages (0, 1]
    # Leveller (plan v2 D2, 'full' only): transported species, c_lev_bulk = 0 -> no leveller at all (factor 1).
    c_lev_bulk: float = 0.0                    # mol/cm3 (~10 uM bath, [J])
    k_lev: float = 1.0e-3                      # cm/s supply (mass-transfer) velocity [J]
    Gamma_lev: float = 2.0e-10                 # mol/cm2 saturation coverage [J]
    D_lev25: float = 1.0e-6                    # cm2/s at 25 C (PEG-type polymer, same order as D_s25) [J]
    # ---- plan v2 E2: Lagrangian H2 micro-bubbles attached to the front (bubble shading of the electrode).
    # bubbles=False keeps every legacy path (no import of platesim.bubbles, no extra series keys).
    bubbles: bool = False
    bubble_contact_deg: float = 45.0            # [J] gas-side contact angle (Fritz / contact disc radius)
    bubble_supersat_threshold: float = 0.0      # S-1 of the wall H2 layer above which a cell may nucleate
    bubble_seed: int = 0                        # RNG seed of the nucleation draw (same seed -> same sites)
    bubble_init: tuple = ()                     # ((x_um, z_um, R_um), ...) attached bubbles injected at t = 0
    bubble_rate_per_cell: float = 1.0           # nucleation probability 1 - exp(-rate (S-1-threshold))
    bubble_R0_um: float = 1.0                   # [J] mean seeded radius (0.5-1.5 x)
    bubble_max: int = 40                        # cap on the live bubble count (step cost)
    bubble_supersat: float = 0.0                # [J] imposed far-field H2 supersaturation added to the HER estimate
    bubble_pH: float = 1.7                      # [J] bath pH for the HER side-reaction estimate (side_reactions)
    # Pulse-reverse double-layer correction (plan v2 D3): fraction of each reverse pulse's charge that
    # charges the double layer instead of dissolving Cu (platesim.feature.pulse_cycle gives 0.27-0.41
    # for the team waveform).  Scales only mechanisms tied to the FARADAIC anodic current (k_rd term);
    # the net deposit is fixed by the galvanostat and is unaffected.  0 = legacy.
    pr_dl_fraction: float = 0.0
    # 3-D resolved pulses only: areal double-layer capacitance. 0 preserves legacy kinetics.
    C_dl_F_cm2: float = 0.0
    # 3-D only, uncalibrated anodic Tafel coefficient in exp(alpha*F*eta/RT).
    # Literature fitting range 1.0-1.5 for Cu dissolution in acid sulfate (mechanistic references:
    # Mattsson & Bockris, Trans. Faraday Soc. 1959; Bockris & Enyo, Trans. Faraday Soc. 1962).
    # This is an uncalibrated lumped model value, NOT a measured bath coefficient.
    # Keep the older 2-D alpha_a=1.5 untouched.
    pulse_alpha_a: float = 1.5
    # Level-set numerics (plan v2 B4 / C3)
    ls_scheme: str = "godunov1"                # 'godunov1' (legacy first-order) | 'weno5' (WENO5 + TVD-RK3)
    ls_narrow_band: bool = False               # restrict band operations to |psi| < ls_band_cells * dx
    ls_band_cells: float = 8.0
    # Volume-preserving advance (plan v2 C3): after every advection step shift psi inside the narrow band so
    # the level-set solid volume equals solid0 + Faraday volume of the accumulated charge.  Off by default:
    # the correction hides the scheme's own (0.2-0.8 %) volume drift, so it is a reporting/robustness knob,
    # not evidence of scheme accuracy (see tests/test_feature_engine_hooks.py).
    ls_volume_correct: bool = False
    # Bulk (delta) plane rule (plan v2 C5; only the periodic trench_full geometry has a field to average):
    #   'edge'       legacy: average the two field columns at x ~ 0 and x ~ pitch (bit-identical default)
    #   'field_mean' mean psi = 0 crossing over every column on the FIELD (outside the trench opening)
    #   'fixed'      the plane stays at the INITIAL face height + delta for the whole run; the run stops
    #                when the front comes within 3 dx of it (the Dirichlet layer must keep a few cells)
    bulk_plane: str = "edge"
    # Gibbs-Thomson capillarity (plan v2 D6): curvature shift of the local cathodic overpotential,
    # eta_eff = eta + gamma * Omega * kappa / (2F) with Omega = M_CU/rho_CU (params.OMEGA_CU_M3_MOL),
    # kappa = levelset.curvature_div_n (positive on a convex metal protrusion), |kappa| <= 1/(2 dx) clipped.
    gibbs_thomson: bool = False
    gamma_cu_J_m2: float = 1.8                 # [J/m2] solid Cu surface energy (order of magnitude, not measured)
    # ---- growth
    efficiency: float = 1.0                    # current efficiency for growth velocity and Cu2+ sink/source
    # ---- model switches
    ohmic: bool = True                         # False -> phi = 0 (uniform eta)
    # ---- geometry
    geometry: str = "via"                      # 'via' = axisymmetric (r, z); 'trench' = planar 2-D (x, z)
                                               # half-domain x in [0, R], symmetry at x = 0 and x = R, all
                                               # r-weightings (face areas, volumes, galvanostat, set current)
                                               # replaced by weight 1 / per-unit-length quantities;
                                               # 'trench_full' = planar 2-D, FULL pitch x in [0, pitch] with
                                               # pitch = d / f_open, two walls (no mirror), periodic in x,
                                               # dx identical to the 'trench' half-domain
    H_um: float = 300.0                        # via depth / trench depth
    max_overburden_um: float | None = None     # None -> 0.4 H for d >= 500 um else 80 um
    dx_um: float | None = None                 # None -> clamp(a/15, 0.75, 8)
    corner_cells: float = 1.0                  # initial corner rounding radius in cells
    # ---- plan v2 C4: interface representation of the transport geometry (fields.StepGeom)
    #   'diffuse' (default, LEGACY, bit-identical): smoothed-boundary band Hs = 0.5(1+tanh(psi/eps)),
    #       face conductances weighted by Hs, interface weights w_p = V_p |grad Hs|_p.  The band smears
    #       the sink over ~1.2 dx, which biases the flux in narrow gaps and at the floor (first-order
    #       error in the interface position).
    #   'sharp'  : cut-cell / ghost-fluid interface.  Cell electrolyte fractions from
    #       levelset.electrolyte_fraction, face apertures from a linear psi interpolation along each
    #       face, the interface area of a cut cell from the chord of the linear level-set
    #       reconstruction, and the sink placed on the cut cell (merged into the majority neighbour when
    #       the cut cell centre lies in the metal) with its rate corrected to the ghost-fluid distance
    #       |psi| (k_eff = k / (1 + k |psi| / D)).  This makes the 1-D planar steady limiting current
    #       exact for the discrete resistance chain (2nd order in the front position instead of 1st).
    #       See fields.StepGeom for the small-cell rule and the documented approximations.
    interface: str = "diffuse"                 # 'diffuse' | 'sharp'

    # ---- reversible Cu kinetics (OFF by default, bit-identical).  The legacy forward current is the
    # cathodic Tafel branch alone, i = ct ci(eta).  With i0_u = 2 mA/cm2 that fails for additive-free
    # baths at local currents below ~10 i0: the charge-transfer resistance there is RT/(2F i0), not the
    # larger Tafel value RT/(alpha F i), so Tafel walls look too sluggish and a fill looks too conformal.
    #   True : i = ct ci(eta) - i0_mix exp(alpha_a f eta), i0_mix = (1-theta) i0_u + theta i0_s.
    #          alpha_c + alpha_a = 2 makes i = 0 fall exactly on the Nernst shift (RT/2F) ln(ct).
    back_reaction: bool = False
    # ---- numerics
    eps_fac: float = 1.2                       # interface half-width eps = eps_fac * dx
    n_active_eps: float = 3.5                  # solve where psi > -n_active_eps * eps
    cfl: float = 0.5
    dt_max: float = 120.0                      # s
    dt_adapt: bool = False                     # adaptive ceiling: dt_max_eff in [dt_max, dt_max_adapt]
    dt_max_adapt: float = 900.0                # s, absolute ceiling of the adaptive dt_max controller
    dt_tol: float = 2e-3                       # target relative per-step change of the interface speed
    dt_min: float = 1e-3
    reinit_every: int = 4
    fix_tol_bal: float = 2e-3                  # galvanostatic balance tolerance inside the iteration
    fix_tol_c: float = 3e-3
    fix_tol_theta: float = 1e-2
    fix_maxit: int = 16
    aa_depth: int = 5                          # Anderson acceleration depth (0 = plain Gauss-Seidel)
    fill_stop: float = 0.995                   # stop when via is this solid
    verbose: bool = False
    debug_iter: bool = False                   # print the fixed-point history of every step

    def to_dict(self):
        return asdict(self)


@dataclass
class Phys:
    """Temperature-dependent derived quantities (cm, s, mol, A, V)."""
    T_C: float
    T_K: float
    f_RT: float          # F/(R T), 1/V
    D_cu: float          # cm2/s plain Cu2+ diffusivity
    D_c: float           # enhanced: E_mig*D_cu (migration lumped in); tertiary: D_cu (explicit potential)
    D_s: float           # suppressor diffusivity
    D_lev: float         # leveller diffusivity (plan v2 D2 'full' only; 0 when the mode is off)
    kappa: float         # S/cm
    i0_u: float
    i0_s: float
    i0_a: float
    Mfac: float          # growth velocity per unit current density: v[cm/s] = Mfac * i[A/cm2]
    # ---- tertiary transport (populated for both paths; only 'tertiary' uses them)
    transport: str = "enhanced"
    D_H: float = 0.0     # cm2/s H+
    D_so4: float = 0.0   # cm2/s SO4^2-
    c_h_bulk: float = 0.0
    c_so4_bulk: float = 0.0
    z_cu: float = 2.0
    z_h: float = 1.0
    z_so4: float = -2.0
    kappa_ne: float = 0.0   # bulk Nernst-Einstein conductivity F^2/(RT) sum z^2 D c (S/cm)
    D_acc: float = 0.0      # accelerator diffusivity (3-D 'acc' mode only; 0 when the mode is off)


TRANSPORTS = ("enhanced", "tertiary")
ADV_FORMS = ("gradient", "divergence")
FLOW_SOLVERS = ("lbm", "stokes")
ADV_SCHEMES = ("upwind", "sg", "tvd")
LS_SCHEMES = ("godunov1", "weno5")
BULK_PLANES = ("edge", "field_mean", "fixed")
ADDITIVES_MODES = ("legacy", "cl_ndr", "acc", "full")
INTERFACES = ("diffuse", "sharp")


def derive(p: Params, T_C: float) -> Phys:
    T_K = T_C + 273.15
    fD = stokes_einstein_factor(T_C)
    D_cu = p.D_cu25 * fD
    arr = math.exp(-p.Ea_i0 / R_GAS * (1 / T_K - 1 / (p.T_ref_C + 273.15)))
    if p.transport not in TRANSPORTS:
        raise ValueError(f"transport must be one of {TRANSPORTS}, got {p.transport!r}")
    if p.adv_form not in ADV_FORMS:
        raise ValueError(f"adv_form must be one of {ADV_FORMS}, got {p.adv_form!r}")
    if p.flow_solver not in FLOW_SOLVERS:
        raise ValueError(f"flow_solver must be one of {FLOW_SOLVERS}, got {p.flow_solver!r}")
    if p.adv_scheme not in ADV_SCHEMES:
        raise ValueError(f"adv_scheme must be one of {ADV_SCHEMES}, got {p.adv_scheme!r}")
    if p.ls_scheme not in LS_SCHEMES:
        raise ValueError(f"ls_scheme must be one of {LS_SCHEMES}, got {p.ls_scheme!r}")
    if p.bulk_plane not in BULK_PLANES:
        raise ValueError(f"bulk_plane must be one of {BULK_PLANES}, got {p.bulk_plane!r}")
    if p.additives not in ADDITIVES_MODES:
        raise ValueError(f"additives must be one of {ADDITIVES_MODES}, got {p.additives!r}")
    if p.interface not in INTERFACES:
        raise ValueError(f"interface must be one of {INTERFACES}, got {p.interface!r}")
    if p.c_cl_bulk < 0.0:
        raise ValueError(f"c_cl_bulk must be >= 0, got {p.c_cl_bulk!r}")
    if p.c_lev_bulk < 0.0:
        raise ValueError(f"c_lev_bulk must be >= 0, got {p.c_lev_bulk!r}")
    if p.Gamma_cl <= 0.0:
        raise ValueError(f"Gamma_cl must be > 0, got {p.Gamma_cl!r}")
    if not 0.0 < p.cov_relax <= 1.0:
        raise ValueError(f"cov_relax must be in (0, 1], got {p.cov_relax!r}")
    if p.pulse_coverage not in ("mean", "resolved"):
        raise ValueError(f"pulse_coverage must be 'mean' or 'resolved', got {p.pulse_coverage!r}")
    if min(p.k_strip_s, p.k_strip_a) < 0.0:
        raise ValueError("pulse stripping rate constants k_strip_* must be nonnegative")
    if not 0.0 <= p.strip_return_a <= 1.0:
        raise ValueError(f"strip_return_a must be in [0, 1], got {p.strip_return_a!r}")
    if not np.isfinite(p.b_acc) or p.b_acc < -1.0:
        # b_acc < 0 turns the adsorbate into an inhibitor; below -1 the factor 1 + b_acc theta_a goes
        # negative where theta_a -> 1 (negative exchange current, singular potential system).
        raise ValueError(f"b_acc must be finite and >= -1, got {p.b_acc!r}")
    if p.pulse_coverage == "mean" and (p.k_strip_s or p.k_strip_a or p.strip_return_a != 1.0):
        raise ValueError("k_strip_s/k_strip_a/strip_return_a only act with pulse_coverage='resolved' "
                         "(the 'mean' coverages use the cycle-mean current and ignore stripping)")
    if min(p.k_cl, p.k_des_cl, p.k_inc_cl, p.k_des_s) < 0.0:
        raise ValueError("Cl-/suppressor coverage rate constants must be nonnegative")
    if not np.isfinite(p.D_acc25) or p.D_acc25 <= 0.0:
        raise ValueError(f"D_acc25 must be finite and > 0, got {p.D_acc25!r}")
    if not np.isfinite(p.Gamma_acc) or p.Gamma_acc <= 0.0:
        raise ValueError(f"Gamma_acc must be finite and > 0, got {p.Gamma_acc!r}")
    if min(p.k_acc, p.k_inc_a, p.k_des_a, p.c_acc) < 0.0:
        raise ValueError("accelerator rate constants and c_acc must be nonnegative")
    if p.ceac:
        if p.additives not in ("cl_ndr", "acc"):
            raise ValueError("ceac=True requires additives in ('cl_ndr', 'acc') "
                             f"(got {p.additives!r}) and pulse_coverage == 'mean'")
        if p.pulse_coverage != "mean":
            raise ValueError("ceac=True requires additives in ('cl_ndr', 'acc') "
                             "and pulse_coverage == 'mean' "
                             f"(got {p.pulse_coverage!r}); the carried theta_a has no resolved-pulse state")
    if not 0.0 <= p.bubble_contact_deg <= 180.0:
        raise ValueError(f"bubble_contact_deg must be in [0, 180], got {p.bubble_contact_deg!r}")
    if p.bubble_max < 0:
        raise ValueError(f"bubble_max must be >= 0, got {p.bubble_max!r}")
    if p.back_reaction:
        if p.transport == "tertiary" or p.interface == "sharp":
            raise ValueError("back_reaction needs transport='enhanced' and interface='diffuse'")
        if abs(p.alpha_u + p.alpha_a - 2.0) > 1e-9 or abs(p.alpha_s + p.alpha_a - 2.0) > 1e-9:
            raise ValueError("back_reaction needs alpha_u + alpha_a = alpha_s + alpha_a = 2 "
                             "(otherwise i = 0 does not coincide with the Nernst potential)")
    if p.gamma_cu_J_m2 < 0.0:
        raise ValueError(f"gamma_cu_J_m2 must be >= 0, got {p.gamma_cu_J_m2!r}")
    if p.activity not in ("ideal", "davies", "bdot"):
        raise ValueError(f"activity must be 'ideal', 'davies' or 'bdot', got {p.activity!r}")
    if not 0.0 <= p.pr_dl_fraction < 1.0:
        raise ValueError(f"pr_dl_fraction must be in [0, 1), got {p.pr_dl_fraction!r}")
    if p.speciation and p.transport != "tertiary":
        raise ValueError("speciation=True requires transport='tertiary'")
    if len(tuple(p.gravity_dir)) != 2:
        raise ValueError(f"gravity_dir must be a (g_x, g_z) pair, got {p.gravity_dir!r}")
    if p.adv_scheme in ("sg", "tvd") and p.transport == "tertiary":
        raise NotImplementedError(
            "adv_scheme='sg' is not implemented for transport='tertiary': that path already carries the "
            "Scharfetter-Gummel migration flux in StepGeom.sg_operator, and folding the advective Peclet "
            "number into its Bernoulli argument is not wired up.  Use adv_scheme='upwind' (default).")
    tertiary = p.transport == "tertiary"
    D_H = p.D_H25 * fD
    D_so4 = p.D_SO425 * fD
    f_RT = F / (R_GAS * T_K)
    return Phys(
        T_C=T_C, T_K=T_K, f_RT=f_RT,
        D_cu=D_cu, D_c=D_cu if tertiary else p.E_mig * D_cu, D_s=p.D_s25 * fD,
        D_lev=(p.D_lev25 * fD if p.additives == "full" else 0.0),
        D_acc=(p.D_acc25 * fD if p.additives == "acc" else 0.0),
        kappa=p.kappa_22 * (1 + p.kappa_per_K * (T_C - 22.0)),
        i0_u=p.i0_u * arr, i0_s=p.i0_s * arr, i0_a=p.i0_a * arr,
        Mfac=M_CU / (2 * F * RHO_CU) * p.efficiency,
        transport=p.transport, D_H=D_H, D_so4=D_so4,
        c_h_bulk=p.c_h_bulk, c_so4_bulk=p.c_so4_bulk,
        kappa_ne=F * f_RT * (4 * D_cu * p.c_bulk + D_H * p.c_h_bulk + 4 * D_so4 * p.c_so4_bulk),
    )


if __name__ == '__main__':
    p = Params()
    for T in (22, 25, 40):
        print(T, derive(p, T))
    print('E =', p.E_mig, ' c_bulk =', p.c_bulk)
