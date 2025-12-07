"""
RFID QC cleansing utilities.

The cleaning routine enforces temporal ordering, repairs missing "Good Number"
values, and performs hash map-based deduplication. The groupby/last operation
leverages pandas' hashed group index to collapse O(N) streaming duplicates down
to the most recent state per logical key.
"""

import pandas as pd

GROUP_KEY_COLUMNS = ["BatchMainID", "UserID", "Location", "ProcCode"]


def clean_data(input_file: str, output_file: str) -> pd.DataFrame:
    """
    Clean RFID QC records and compress redundant rows.

    Steps
    -----
    1) Parse timestamps to enforce temporal ordering.
    2) Forward-fill 'Good Number' within each Batch/User/Location/Process group.
    3) Hash map-style deduplication: group by the same keys and keep the latest
       timestamped record to drop intermediate duplicates in O(N) time.
    """
    records = pd.read_csv(input_file)

    required_columns = set(GROUP_KEY_COLUMNS + ["Time", "Good Number"])
    missing_columns = required_columns.difference(records.columns)
    if missing_columns:
        raise KeyError(f"Missing required columns: {sorted(missing_columns)}")

    # Normalize timestamps before any grouping logic.
    records["Time"] = pd.to_datetime(records["Time"])

    # Ensure forward-fill happens in temporal order inside each logical unit.
    records = records.sort_values(by=GROUP_KEY_COLUMNS + ["Time"])
    records["Good Number"] = (
        records.groupby(GROUP_KEY_COLUMNS)["Good Number"]
        .ffill()
        .fillna(0)
    )

    # Hash-based grouping keeps the last timestamp per key, eliminating
    # redundant rows while preserving the latest state for each hash bucket.
    deduped = (
        records.sort_values(by="Time")
        .groupby(GROUP_KEY_COLUMNS, as_index=False)
        .last()
    )
    deduped.to_csv(output_file, index=False)
    return deduped


if __name__ == "__main__":
    clean_data("factory_data_clean.csv", "factory_data_compressed.csv")
