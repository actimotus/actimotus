# Quick start

## Installation

```bash
pip install acti-motus
```

## Usage example

This example uses a real recording from one sensor on the thigh. [Download thigh.bin](https://github.com/actimotus/actimotus/raw/main/test_data/thigh.bin) (38 MB) to try it yourself.

### 1. Load the raw data

```python
from actimotus import Sens

raw = Sens().from_bin("thigh.bin")
raw = raw.tz_convert("Europe/Copenhagen")
print(raw.head(3))
```

```text
                                  acc_x     acc_y     acc_z
datetime
2024-09-02 10:08:50.227+02:00  0.218750 -0.171875 -0.773438
2024-09-02 10:08:50.307+02:00  0.257812 -0.203125 -0.937500
2024-09-02 10:08:50.387+02:00  0.242188 -0.226562 -0.953125
```

The device records in UTC. The second line changes the times to the local time of the person, so that each day starts at midnight. For other devices, see [Your own data](your-data.md).

### 2. Detect the activities

```python
from actimotus import Activities, Features

features = Features().compute(raw)
activities, references = Activities(vendor="Sens").compute(features)
print(activities[["activity"]].head(3))
```

```text
                          activity
datetime
2024-09-02 10:08:51+02:00      sit
2024-09-02 10:08:52+02:00      sit
2024-09-02 10:08:53+02:00      sit
```

To learn what happens in this step, see [How it works](how-it-works.md).

### 3. Get the daily totals

```python
from actimotus import Exposures

exposures = Exposures().compute(activities)
print(exposures[["sit", "stand", "run"]])
```

```text
                                      sit           stand             run
datetime
2024-09-02 00:00:00+02:00 0 days 04:13:17 0 days 02:29:53 0 days 00:29:29
2024-09-03 00:00:00+02:00 0 days 07:20:46 0 days 02:18:24 0 days 00:47:19
2024-09-04 00:00:00+02:00 0 days 08:16:17 0 days 02:29:42 0 days 00:00:07
2024-09-05 00:00:00+02:00 0 days 00:44:01 0 days 00:37:55 0 days 00:00:00
```

All columns are explained in [Understanding the results](results.md).

### 4. Draw the plot

```python
plot = Exposures().plot(activities)
plot.save("plot.html")
```

This is the plot from the [front page](../index.md). Use `Exposures(fused=True)` to combine similar activities, for example lying and sitting into sedentary.
