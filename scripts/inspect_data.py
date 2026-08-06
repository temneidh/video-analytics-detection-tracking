from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_catalog import catalog_as_dicts, inventory_local_data


def main() -> None:
    print(json.dumps({"catalog": catalog_as_dicts(), "inventory": inventory_local_data()}, indent=2))


if __name__ == "__main__":
    main()

