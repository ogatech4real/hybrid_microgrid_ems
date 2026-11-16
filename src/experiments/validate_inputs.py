
from __future__ import annotations

import argparse
from ..utils.config import load_config
from .common import dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = dataset(cfg)
    audit = cfg.get("__data_audit", {})
    print(f"rows={audit.get('rows', len(df))}")
    print(f"coverage_days={audit.get('coverage_days'):.2f}")
    print(f"median_load_kw={audit.get('median_load_kw'):.3f}")
    print(f"pv_mean_kw={df['pv_kw'].mean():.3f}")
    print(f"load_mean_kw={df['load_kw'].mean():.3f}")
    print(f"pv_max_kw={df['pv_kw'].max():.3f}")
    print(f"load_max_kw={df['load_kw'].max():.3f}")


if __name__ == '__main__':
    main()
