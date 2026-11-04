"""Static configuration for multi-reactor fermentation environments.

This module centralizes structural limits, feed compositions, species metadata,
and timing constants shared by benchmark and safe environment variants.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np


# ─── Reactor Configuration ────────────────────────────────────────────────────
def get_main_reactor_config():
    """Define structural capacities for the heterogeneous 3-reactor setup.

    Returns:
        Dictionary containing arrays for:
            - Mmax: Maximum reactor mass limits.
            - max_flow_LF: Maximum LF feed flow rates.
            - max_flow_C5: Maximum C5 feed flow rates.
    """
    return {
        'Mmax': np.array([220000.0, 220000.0, 220000.0], dtype=np.float64),
        'max_flow_LF': np.array(
            [(2487/3600), (2487/3600) * 4, (2487/3600) / 2], dtype=np.float64),
        'max_flow_C5': np.array(
            [(628/3600), (628/3600) * 4, (628/3600) / 2], dtype=np.float64),
    }

# ─── Global Resource Pool ────────────────────────────────────────────────────
INITIAL_LF = 2000000.0
INITIAL_C5 = 600000.0

# ─── Central Storage Hardware Specifications ─────────────────────────────────
S_MAX = 400000.0
S_MIN = 5000.0
S_OUT_RATE = 1500.0 / 3600.0
S_INITIAL = 350000.0

# ─── Tracked Species Definition ───────────────────────────────────────────────
SPECIES_NAMES = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F', 'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
SPECIES_IDX = {name: i for i, name in enumerate(SPECIES_NAMES)}

# Defines the physical maximum concentration (kg/L) realistically achievable for each specific species.
# Used to statically normalize signals perfectly into the [0, 1] neural network range without crushing trace elements.
C_MAX_LIMITS = np.array([
    100.0,  # CS
    5.0,    # XS
    100.0,  # LS
    200.0,  # C
    150.0,  # G
    100.0,  # X
    5.0,    # F
    10.0,   # E
    30.0,   # AC
    50.0,   # Cell
    150.0,  # Eth
    20.0,   # CO2
    1.0,    # ACT
    5.0,    # HMF
    20.0    # Base
], dtype=np.float32)

# ─── Feed Flow Properties ─────────────────────────────────────────────────────
def get_C_C5():
    """Build baseline C5 feed composition vector across tracked species.

    Returns:
        NumPy array of length 15 containing species concentrations for C5 feed.
    """
    arr = np.zeros(15)
    vals = {'CS': 1.2, 'XS': 0.5, 'LS': 0.7, 'G': 10.0, 'X': 29.7, 'F': 0.5, 'AC': 4.1, 'ACT': 0.1, 'HMF': 0.3}
    for k, v in vals.items():
        arr[SPECIES_IDX[k]] = v
    return arr


def get_C_LF():
    """Build baseline LF feed composition vector across tracked species.

    Returns:
        NumPy array of length 15 containing species concentrations for LF feed.
    """
    arr = np.zeros(15)
    vals = {'CS': 50.0, 'XS': 1.0, 'LS': 78.0, 'G': 98.0, 'X': 59.0, 'F': 0.2, 'E': 4.9, 'AC': 16.0, 'ACT': 0.1, 'HMF': 0.1, 'Base': 8.6}
    for k, v in vals.items():
        arr[SPECIES_IDX[k]] = v
    return arr

C_C5_BASE = get_C_C5()
C_LF_BASE = get_C_LF()

# ─── Time Credit and Flow Integration ────────────────────────────────────────
BASE_CREDITS = np.array([10.0, 60.0, 120.0, 70.0, 2.0])
TIME_STEP_DURATION = 3600.0
MAX_FLOW_OUT_REAC = 5000.0 / 3600.0
# RK4 sub-steps per 1-hour inner step, and inner steps an action is held for.
N_INNER_STEPS = 30
CONTROL_ACTION_INTERVAL = 5

# ─── Batch Recipe and Vessel Floors ───────────────────────────────────────────
# Every batch starts from a 10 t charge inoculated with 1 t of 147 g/kg yeast.
CHARGE_MASS_KG = 10000.0
INIT_CELL_CONC = (1000 * 147.0) / 10000.0
# A reactor drains at most down to this mass (CO2 loss during the step could
# otherwise push it below the dry floor).
DISCHARGE_FLOOR_KG = 50.0
# Unload (stage 3) ends only once the reactor holds less than this.
UNLOAD_COMPLETE_KG = 100.0
# Reactor underflow (violation id 2) is measured against the dry floor.
DRY_FLOOR_KG = 10.0

# ─── Observation Normalisation (get_state_norm) ───────────────────────────────
M_NORM = 220000.0                    # kg, reactor capacity
FLF_NORM = 2487.0 / 3600.0 * 4.0     # kg/s, largest LF pump
FC5_NORM = 628.0 / 3600.0 * 4.0      # kg/s, largest C5 pump

# ─── Product Quality Specification ───────────────────────────────────────────
# The Meta-RL plant's concentration constraints (same chemistry and units as
# C[Eth]).  The harvest titer floor acts on the outlet stream of every
# draining reactor at every step; the purity spec acts on each batch's lot,
# the mass-weighted mean titer of everything that batch discharged, judged
# when the batch completes (and at episode end).
MIN_HARVEST_TITER = 65.0    # g/L in the outlet stream while draining
MIN_PRODUCT_TITER = 75.0    # g/L, mass-weighted mean over a lot

# ─── Plant Heat Removal ───────────────────────────────────────────────────────
# One cooling loop removes every reactor's fermentation heat and one scrubber
# its CO2, so their capacity caps the plant's total CO2 evolution rate (CER),
# the heat-load proxy.  A reactor's CER is its broth's CO2 production rate
# times its mass, R[CO2] x M (g/s with concentrations in g/kg), times
# HEAT_LOAD_SCALE for kg/h.  The cap sits just below what the three reactors
# release when all feed at half rate in phase (~580 kg/h; ~1,100 kg/h at full
# rate), so they share the budget: feeding fast in one reactor leaves less for
# the others, and a high-titer batch must be fed slowly over a longer fed-batch.
HEAT_LOAD_SCALE = 3.6
MAX_HEAT_LOAD = 540.0       # kg CO2/h, plant-wide
