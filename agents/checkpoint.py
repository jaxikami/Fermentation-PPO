"""Saving and loading a trained agent: its policy and, for the safe agent, the
APN's KineticNet as refined during training (safety/refiner.py).

The refined KineticNet exists only in the training process; a policy restored
without it is paired with the KineticNet from disk (safety.constants.
KINETIC_PATH), a forward model it was not trained with.  A checkpoint is a dict
{"policy": state_dict, "apn_kinetic": state_dict or absent}.  A file holding a
bare policy state_dict (written before this format) still loads; the agent then
keeps the KineticNet it was built with.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch


def _kinetic(agent):
    """The agent's APN KineticNet, or None (baseline, APN off, or kinetic heads off)."""
    apn = getattr(agent, "apn", None)
    return getattr(apn, "kinetic", None) if apn is not None else None


def save_checkpoint(agent, path):
    """Save the agent's policy and, if it has one, its current KineticNet to ``path``."""
    state = {"policy": agent.policy.state_dict()}
    kinetic = _kinetic(agent)
    if kinetic is not None:
        state["apn_kinetic"] = kinetic.state_dict()
    torch.save(state, path)


def load_checkpoint(agent, path):
    """Load a checkpoint into ``agent`` (policy, policy_old and any saved KineticNet).

    Args:
        agent: Agent built with the architecture the checkpoint was saved from.
        path: File written by save_checkpoint(), or a bare policy state_dict.

    Returns:
        True if a refined KineticNet was restored, False otherwise.
    """
    # Read to CPU; load_state_dict() copies into the modules' own devices.  (A
    # GPU-mapped read leaves async copies that can hang a short process at exit.)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "policy" not in state:  # bare policy state_dict (older checkpoints)
        state = {"policy": state}
    agent.policy.load_state_dict(state["policy"])
    agent.policy_old.load_state_dict(state["policy"])
    kinetic = _kinetic(agent)
    if kinetic is None or "apn_kinetic" not in state:
        return False
    kinetic.load_state_dict(state["apn_kinetic"])
    # Projection runs on a CPU copy of the APN (agents/safe.py); keep it in step.
    apn_infer = getattr(agent, "apn_infer", None)
    if apn_infer is not None and apn_infer is not agent.apn:
        apn_infer.kinetic.load_state_dict({k: v.cpu() for k, v in state["apn_kinetic"].items()})
    return True
