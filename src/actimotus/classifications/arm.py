import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sensor import Sensor

logger = logging.getLogger(__name__)


@dataclass
class Arm(Sensor):
    def compute_activities(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        df = df.copy()

        df[['inclination', 'side_tilt', 'direction']] = self.get_angles(df)

        # TODO: Is non-wear detection correct for arm? Produces non-wear times even if the arm is worn most probably.
        df['non-wear'] = self.get_non_wear(df)

        df.loc[df['non-wear'], 'inclination'] = np.nan
        df = df.rename(columns={'inclination': 'arm_inclination'})

        return pd.DataFrame(df['arm_inclination'])

    def rotate_by_reference_angle(self):
        raise NotImplementedError('Calf does not support rotating by reference angle.')

    def calculate_reference_angle(self):
        raise NotImplementedError('Calf does not support calculating reference angles.')
