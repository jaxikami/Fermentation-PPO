"""The safety layer: the multi-head Action Projection Network and its tooling.

    constants    observation layout, plant constants and head buffers
    kinetic      KineticNet, the learned heads' per-reactor network
    apn          the head registry and MultiHeadAPN (margins, projection, safety loss)
    adaptation   L3: adaptive backoff and the online mass-balance residual
    plant_sim    vectorized single-reactor plant for labelling
    data / train / refiner / validate   the learned heads' data, training,
                 in-training refresh and validation against the real plant
"""
