import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


def load_house(path, freq="30min", chunksize=1_000_000):
    """
    Load a UK-DALE mains.dat file in a memory-safe way (chunked).
    File format example (no header):
        1363547563.1 337.88 431.04 240.15
    Meaning:
        timestamp (seconds) + one or more mains channels (Watts)
    Returns:
        pd.Series indexed by UTC datetime, values in kW at resampled frequency.
    """
    parts = []

    reader = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        engine="python",
        chunksize=chunksize,
    )

    for chunk in reader:
        # timestamp column may be float
        ts = pd.to_datetime(chunk.iloc[:, 0].astype(float), unit="s", utc=True)

        # sum all power columns (Watts)
        power_w = chunk.iloc[:, 1:].sum(axis=1)

        s = pd.Series(power_w.values, index=ts)
        s = s / 1000.0  # W -> kW

        parts.append(s)

    series = pd.concat(parts)
    series = series.sort_index()

    # resample to fixed timestep
    series = series.resample(freq).mean()

    return series


def build_community_load(
    houses=(1, 2, 5),
    freq="30min",
    start="2013-01-01",
    end="2013-12-31",
):
    """
    Aggregate multiple UK-DALE houses into a community load profile.
    - Reads data/house_X/mains.dat
    - Resamples to freq
    - Sums across houses
    - Drops Feb 29
    - Filters to [start, end]
    Returns:
        pd.Series named community_load_kw with UTC datetime index.
    """
    loads = []

    for h in houses:
        path = BASE_DIR / "data" / f"house_{h}" / "mains.dat"

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        s = load_house(path, freq=freq)
        loads.append(s)

    df = pd.concat(loads, axis=1)
    community = df.sum(axis=1)

    # remove leap day
    community = community[
        ~((community.index.month == 2) & (community.index.day == 29))
    ]

    # filter to requested window
    community = community.loc[start:end]

    community.name = "community_load_kw"

    return community


def save_community_load(
    out_file=None,
    houses=(1, 2, 5),
    freq="30min",
    start="2013-01-01",
    end="2013-12-31",
):
    """
    Build and save the community load to CSV under data/processed by default.
    """
    community = build_community_load(
        houses=houses,
        freq=freq,
        start=start,
        end=end,
    )

    out_dir = BASE_DIR / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    if out_file is None:
        out_file = out_dir / f"community_load_{freq}.csv"
    else:
        out_file = Path(out_file)

    community.to_csv(out_file, index_label="datetime")

    print("Saved:", out_file)
    print("Start:", community.index.min())
    print("End:", community.index.max())
    print("Samples:", len(community))

    return out_file


if __name__ == "__main__":
    # Paper-default: 2013 full year at 30-minute resolution
    save_community_load(
        houses=(1, 2, 5),
        freq="30min",
        start="2013-01-01",
        end="2013-12-31",
    )