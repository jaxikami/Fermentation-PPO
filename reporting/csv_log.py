"""Per-reactor CSV training logs."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import csv
import os

def initialize_csv(base_name, n_reactors, species_names):
    """Create one CSV log file per reactor with standard training headers.

    Create one CSV log file per reactor to record detailed episode statistics.

    This function sets up the header structures necessary for downstream 
    analysis. It separates the global episode metrics (Reward, Episode number) 
    from localized physical hardware metrics (Mass, Concentration species) and 
    from partitioned penalty scalars (smoothing, constraints, production).

    Column groups:
        - Episode metrics: Episode, Total_Reward, Avg_Reward
        - Material state: Mass and species concentrations
        - Reward parts: prod, constraint, eff, smoothing, eth_harvested
        - Violation metrics: violation_types, violation_time_hours

    Args:
        base_name: Common suffix for generated log file names.
        n_reactors: Number of separate reactor files to create.
        species_names: Ordered species/channel names for concentration columns.

    Returns:
        List of CSV file paths ready for append logging.
    """
    file_names = [os.path.join(
        "csv", f"reactor_{i+1}_{base_name}") for i in range(n_reactors)]

    os.makedirs("csv", exist_ok=True)

    material_headers = ['Mass'] + list(species_names)
    reward_headers = ['prod', 'constraint', 'eff', 'smoothing',
                      'eth_harvested']
    header = (['Episode', 'Total_Reward', 'Avg_Reward'] +
              material_headers + reward_headers + ['violation_types', 'violation_time_hours'])

    for f_name in file_names:
        with open(f_name, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(header)

    return file_names


def log_to_csv(file_name, data_row):
    """Append one row of episode data to a reactor CSV log.

    Args:
        file_name: Path to the reactor-specific CSV file.
        data_row: Ordered values matching the initialized CSV header schema.

    Returns:
        None.
    """
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data_row)
