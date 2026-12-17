"""Generate deterministic synthetic examples; no external dataset downloads."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

root = Path(__file__).resolve().parents[1] / "samples"
root.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
X, y = make_classification(
    n_samples=240,
    n_features=5,
    n_informative=4,
    n_redundant=0,
    weights=[0.6, 0.4],
    random_state=42,
)
churn = pd.DataFrame(
    {
        "tenure_months": np.clip((X[:, 0] + 3) * 12, 1, 84).round(),
        "monthly_spend": ((X[:, 1] + 5) * 18).round(2),
        "support_tickets": np.clip((X[:, 2] + 3) * 2, 0, 15).round(),
        "usage_score": X[:, 3].round(3),
        "plan": np.where(X[:, 4] > 0, "premium", "standard"),
        "churn": np.where(y, "yes", "no"),
    }
)
churn.loc[[3, 9, 21, 58, 95], "monthly_spend"] = np.nan
churn.loc[[12, 34, 70], "plan"] = None
churn.to_csv(root / "customer-churn.csv", index=False)
area = rng.integers(600, 4200, 240)
age = rng.integers(0, 80, 240)
neighborhood = rng.choice(["north", "central", "south"], 240)
beds = np.clip((area / 650).astype(int), 1, 6)
price = (
    area * 175
    - age * 1500
    + np.where(neighborhood == "central", 85000, 0)
    + beds * 11000
    + rng.normal(0, 18000, 240)
)
housing = pd.DataFrame(
    {
        "area_sqft": area,
        "bedrooms": beds,
        "age_years": age,
        "neighborhood": neighborhood,
        "price": price.round(2),
    }
)
housing.loc[[4, 18, 89], "age_years"] = np.nan
housing.to_csv(root / "house-prices.csv", index=False)
X, y = make_classification(
    n_samples=240,
    n_features=5,
    n_classes=3,
    n_clusters_per_class=1,
    n_informative=4,
    n_redundant=0,
    random_state=42,
)
segments = pd.DataFrame(
    X.round(4),
    columns=["engagement", "frequency", "basket_score", "loyalty", "discount_affinity"],
)
segments["segment"] = np.array(["occasional", "regular", "enthusiast"])[y]
segments.to_csv(root / "product-segments.csv", index=False)
print("Created three synthetic 240-row sample datasets.")
