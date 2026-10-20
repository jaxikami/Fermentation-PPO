"""Constants the APN shares: observation layout, plant arithmetic and head buffers."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.config import C_MAX_LIMITS, MAX_FLOW_OUT_REAC, S_OUT_RATE, SPECIES_IDX

# ─── Observation Layout (envs.plant.FermentationPlant.get_state_norm) ─────────────
I_ETH = SPECIES_IDX['Eth']
I_M = 15
I_STAGE = 16            # one-hot over 16:21
I_CREDIT = 21           # stage credits left / the stage's base credits
I_MMAX, I_FLF, I_FC5 = 22, 23, 24
I_S = 25
I_LOT_TITER, I_LOT_MASS = 28, 29   # the reactor's lot in progress
# Per-reactor features KineticNet reads: concentrations, mass, stage, credit
# and the reactor's hardware limits (everything but the plant-wide fields).
REACTOR_FEATURES = 25
ACTION_DIM = 4

# Denormalisation constants of get_state_norm().
M_NORM = 220000.0
FLF_NORM = 2487.0 / 3600.0 * 4.0       # kg/s
FC5_NORM = 628.0 / 3600.0 * 4.0        # kg/s
TITER_NORM = float(C_MAX_LIMITS[I_ETH])

# ─── Plant Constants ──────────────────────────────────────────────────────────
# An action is held for control_action_interval (5) one-hour inner steps.
HOLD_H = 5.0
F_OUT_KGH = MAX_FLOW_OUT_REAC * 3600.0
S_OUT_KGH = S_OUT_RATE * 3600.0
DISCHARGE_FLOOR_KG = 50.0               # the plant never drains a vessel below it
DRY_FLOOR_KG = 10.0                     # FermentationEnv.DRY_FLOOR (violation id 2)

# Static buffers inside each margin (L3 adds its offsets on top).
MASS_BUFFER = 0.05
STORAGE_BUFFER = 0.05
UNDERFLOW_BUFFER = 0.05
TITER_BUFFER = 0.02
PURITY_BUFFER = 0.01
HEAT_BUFFER = 0.05

# Learned heads: heat-load profile horizon (hours, held action) and the
# output scales KineticNet's softplus outputs are multiplied by.
HEAT_HORIZON_H = 10
HEAT_REF = 500.0       # kg CO2/h per reactor
TITER_REF = 100.0      # g/L
# Temperature of the smooth max over the heat profile, in fractions of the
# cap; it overestimates the peak by at most HEAT_TAU * log(HEAT_HORIZON_H).
HEAT_TAU = 0.005

KINETIC_PATH = os.path.join("policy", "apn_kinetic.pth")
