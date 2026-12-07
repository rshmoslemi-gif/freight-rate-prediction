"""Freight rate model.

Trains on Jan-Oct 2025 (outlier rows dropped), predicts validation.csv and the
fixed December lane, then runs score.py.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA = Path("data")
FEATS = ["distance", "log_dist", "hav", "ratio", "w", "equip", "quote_signal", "dow",
         "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (0.5 - np.cos((lat2 - lat1) * p) / 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * (1 - np.cos((lon2 - lon1) * p)) / 2)
    return 7917.6 * np.arcsin(np.sqrt(a))


def prep(df):
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["hav"] = hav(d.pickup_lat, d.pickup_lon, d.delivery_lat, d.delivery_lon)
    d["ratio"] = d.distance / d.hav
    d["log_dist"] = np.log(d.distance)
    d["w"] = d.weight.abs()  # negative weights are sign errors
    d["dow"] = d.date.dt.dayofweek
    d["equip"] = d.equipment.map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
    return d


def main():
    train = prep(pd.read_csv(DATA / "train_test.csv"))
    val = prep(pd.read_csv(DATA / "validation.csv"))

    # target = log rate-per-mile; drop rows whose rpm is far from the typical rpm
    # of the same distance bucket and equipment (about 1.4% of rows, not predictable)
    train["rpm"] = train.posted_rate / train.distance
    train["lrpm"] = np.log(train.rpm)
    bucket = pd.cut(train.distance, [0, 200, 500, 1000, 2000, 4000])
    typical = train.groupby([bucket, train.equip], observed=True).rpm.transform("median")
    fit = train[(train.rpm / typical).between(0.5, 1.5)]
    print(f"training rows: {len(fit)} of {len(train)}")

    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05,
                                          max_iter=400, random_state=0)
    model.fit(fit[FEATS], fit.lrpm)

    # validation predictions
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    pred = pd.DataFrame({
        "load_id": val.load_id,
        "predicted_rate": (np.exp(model.predict(val[FEATS])) * val.distance).round(2),
    })
    sub = template[["load_id"]].merge(pred, on="load_id", how="left")
    assert len(sub) == 12000 and sub.predicted_rate.notna().all()
    sub.to_csv("validation_predictions.csv", index=False)

    # December lane: coordinates from train, quote_signal = daily mean from validation.csv
    cities = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    d = dec.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["pickup_lat"], d["pickup_lon"] = cities.loc["Lexington", ["lat", "lon"]].values
    d["delivery_lat"], d["delivery_lon"] = cities.loc["Fort Wayne", ["lat", "lon"]].values
    d["quote_signal"] = val[val.date.dt.month == 12].quote_signal.mean()
    d = prep(d)
    dec["predicted_rate"] = (np.exp(model.predict(d[FEATS])) * d.distance).round(2)
    dec.to_csv("december_predictions.csv", index=False)

    subprocess.run([sys.executable, "score.py",
                    "--predictions", "validation_predictions.csv",
                    "--december-predictions", "december_predictions.csv"], check=True)


if __name__ == "__main__":
    main()
