import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def sales_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "Order ID": [f"O-{i // 2}" for i in range(n)],
        "Order Date": dates,
        "Region": rng.choice(["West", "East", "South"], n),
        "Category": rng.choice(["Tech", "Office"], n),
        "Product Name": rng.choice(["A", "B", "C", "D"], n),
        "Sales": rng.uniform(10, 500, n).round(2),
        "Profit": rng.normal(20, 15, n).round(2),
        "Quantity": rng.integers(1, 6, n),
    })


@pytest.fixture
def sample_path() -> Path:
    return ROOT / "sample_data" / "sample_superstore.csv"
