---
hide:
  - navigation
  - toc
---

# ActiMotus

[![PyPI](https://img.shields.io/pypi/v/acti-motus)](https://pypi.org/project/acti-motus/)
[![Python version](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2Factimotus%2Factimotus%2Fmain%2Fpyproject.toml&search=requires-python%20%3D%20%22%3E%3D%28%5B0-9.%5D%2B%29%22&replace=%E2%89%A5%241&label=python&color=blue)](https://pypi.org/project/acti-motus/)
[![Monthly downloads](https://static.pepy.tech/badge/acti-motus/month)](https://pepy.tech/projects/acti-motus)
[![License](https://img.shields.io/github/license/actimotus/actimotus)](https://github.com/actimotus/actimotus/blob/main/LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/actimotus/actimotus/tests.yml?branch=main&label=tests)](https://github.com/actimotus/actimotus/actions/workflows/tests.yml)
[![Paper](https://img.shields.io/badge/paper-10.1123%2Fjmpb.2025--0067-1a4493)](https://doi.org/10.1123/jmpb.2025-0067)

ActiMotus is a free Python package that shows what people do during the day. It reads the raw signal of an accelerometer worn on the thigh and gives one activity for every second.

- **Detects:** lying, sitting, standing, walking, running, stair climbing and bicycling.
- **Needs:** one accelerometer on the thigh, on the front or the side.
- **Works with** raw data from different devices, tested with SENS and Axivity. See [Your own data](learn/your-data.md).
- **Optional:** a sensor on the back improves lying and sitting, and a sensor on the calf adds squatting and kneeling.
- **Validated** against direct observation, the gold standard. See [Validation](learn/validation.md).

ActiMotus is the successor of [Acti4](https://github.com/motus-nfa/Acti4) and a sibling project of [ActiPASS](https://github.com/Ergo-Tools/ActiPASS). Read more about the [history of ActiMotus](learn/history.md).

## Quick start

Install ActiMotus:

```bash
pip install acti-motus
```

Load the data, compute the features, detect the activities and draw the plot. Read more about [how to use ActiMotus](learn/quick-start.md).

```python
from actimotus import Activities, Exposures, Features, Sens

raw = Sens().from_bin("thigh.bin")
features = Features().compute(raw)
activities, references = Activities(vendor="Sens").compute(features)

Exposures().plot(activities)
```

The plot is loading.
{ .plot data-spec="assets/plots/activities.json" role="img" aria-label="Four days of activities, one row for each day and one colour for each activity" }
