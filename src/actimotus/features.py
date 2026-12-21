import logging
import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from .cadence import RUN_SEARCH_BAND, RUN_STRIDE_BAND, long_axis_angle, step_rate
from .calibration import AutoCalibrate
from .iterators import DataFrameIterator
from .settings import FEATURES, SENS__FLOAT_FACTOR, SENS__NORMALIZATION_FACTOR

logger = logging.getLogger(__name__)

#: The axes of the features in each value of `Features.axes`.
#: 'basic': the features that the classifications and Sens use (`settings.FEATURES`).
#: 'full': also the sums, cross products, hl_ratio and step rates for all axes. With them, the features of a sensor
#: at any possible mount on the thigh can be turned back to the expected mount by a change of columns and signs.
#: The sensor is flat on the thigh, so z is never the long axis, and there are no step rates of z.
FEATURE_AXES = {
    'basic': {'sum': ('x', 'z'), 'sum_dot': ('xz',), 'hl_ratio': ('z',), 'step_rate': ('x',)},
    'full': {
        'sum': ('x', 'y', 'z'),
        'sum_dot': ('xz', 'xy', 'yz'),
        'hl_ratio': ('z', 'x', 'y'),
        'step_rate': ('x', 'y'),
    },
}


@dataclass
class Features:
    """Processes raw accelerometer data to extract features.

    This class provides a pipeline for transforming raw accelerometer time-series
    data into a set of features. The process includes input validation,
    sampling frequency detection, resampling, optional auto-calibration, and
    the computation of metrics (e.g., High-Low ratio, step-related metrics).

    The class can process data in a single batch or in overlapping chunks to
    mimic Sens's infrastructure.

    Attributes:
        system_frequency: The target frequency (in Hz) to which data is resampled.
            **Warning:** Defaults to 30 Hz. Changing this is not recommended as
            downstream pipelines depend on this frequency.
        validation: If `True`, performs schema and format validation on the input.
        calibrate: If `True`, applies gravitational auto-calibration to the raw data.
        chunking: If `True`, processes the data in overlapping chunks.
        size: The duration of each data chunk. Only used if `chunking` is `True`.
        overlap: The duration of overlap between consecutive chunks. Only used
            if `chunking` is `True`.
        axes: `'basic'` (default) computes the features that the classifications and Sens use. `'full'` also
            computes the sums, cross products, hl_ratio and step rates for all axes: `sum_y`, `sq_sum_y`,
            `sum_dot_xy`, `sum_dot_yz`, `hl_ratio_x`, `hl_ratio_y`, `walk_feature_y` and `run_feature_y`.
            The 90 degree orientation correction of the thigh needs them. They add about 25 to 40 % to the
            time of `compute`, and they do not change its peak memory.

    Examples:
        Basic usage with default settings:

        >>> from datetime import timedelta
        >>> extractor = Features()
        >>> # features = extractor.compute(df)

        Configuration for chunked processing:

        >>> extractor = Features(
        ...     chunking=True,
        ...     size=timedelta(days=1),
        ...     overlap=timedelta(minutes=15)
        ... )
    """

    system_frequency: int = 30
    validation: bool = True
    calibrate: bool = True
    chunking: bool = False
    size: timedelta = timedelta(hours=24)
    overlap: timedelta = timedelta(minutes=15)
    axes: Literal['basic', 'full'] = 'basic'

    def __post_init__(self):
        """Initializes the Features class after its construction."""

        axes = self.axes.lower() if isinstance(self.axes, str) else self.axes
        if axes not in FEATURE_AXES:
            raise ValueError(f"axes must be 'basic' or 'full', not {self.axes!r}.")
        self.axes = axes

        if isinstance(self.size, str):
            self.size = pd.Timedelta(self.size).to_pytimedelta()

        if isinstance(self.overlap, str):
            self.overlap = pd.Timedelta(self.overlap).to_pytimedelta()

    def get_nyquist_freq(self, sampling_frequency: float) -> float:
        """Calculates the Nyquist frequency."""

        return sampling_frequency / 2

    @staticmethod
    def get_sampling_frequency(
        df: pd.DataFrame, *, samples: int | None = 30_000, round_to_nearest: float | None = 0.5
    ) -> float:
        """Calculates the sampling frequency of a time-series DataFrame."""

        time_subset = df.index[:samples] if samples else df.index

        if len(time_subset) < 2:
            raise ValueError('DataFrame must have at least 2 samples to calculate sampling frequency.')

        # Resolution-agnostic: total_seconds() is correct for any datetime64 unit
        # ([ns]/[us]/[ms]). A raw int64 view assumes ns and is wrong by 10^3/10^6
        # under pandas>=2, which preserves non-ns resolutions (e.g. [ms] parquets).
        time_diffs_seconds = pd.Series(time_subset).diff().dt.total_seconds()

        sf = time_diffs_seconds.mode().values[0]

        if sf <= 0:
            raise ValueError('Invalid time intervals detected in data.')

        sf = 1.0 / sf
        if round_to_nearest and round_to_nearest > 0:
            sf = round(sf / round_to_nearest) * round_to_nearest

        logging.info(f'Detected sampling frequency: {sf:.2f} Hz.', extra={'sampling_frequency': sf})

        return sf

    def _resample_fft(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resamples a DataFrame using the FFT method."""

        start = df.index[0]
        end = df.index[-1]

        n_out = np.floor((end - start).total_seconds() * self.system_frequency).astype(int)
        resampled = signal.resample(df, n_out)

        df = pd.DataFrame(
            resampled,
            columns=df.columns,
            index=pd.date_range(start=start, end=end, periods=n_out),
            dtype=np.float32,
        )

        return df

    def resampling(self, df: pd.DataFrame, sampling_frequency: float, tolerance=1) -> pd.DataFrame:
        """Resamples a DataFrame to the system frequency if necessary."""

        if math.isclose(sampling_frequency, self.system_frequency, abs_tol=tolerance):
            logger.info(
                f'Sampling frequency is {self.system_frequency} Hz, no resampling needed.',
                extra={'sampling_frequency': sampling_frequency},
            )
            return df

        df = self._resample_fft(df)

        return df

    def label_by_time(self, rows: pd.DataFrame, timestamps: pd.DatetimeIndex, n_resampled: int) -> pd.DataFrame:
        """Labels feature rows with whole seconds of real time.

        Row k is centered on resampled sample k * system_frequency. The resampling treats the input samples
        as evenly spaced, so if the real rate of the sensor drifts (SENS runs at about 12.38-12.49 Hz, not
        12.5 Hz), that sample is not at start + k s, and rows labelled by counting run late, up to tens of
        seconds over days. This finds the real centre time of each row from the time stamps, and gives each
        whole second the row whose centre is nearest (at most 0.5 s away). The feature values do not change.
        When the rate drifts, a row is now and then used for two seconds, or skipped.

        Args:
            rows: The feature rows of one segment, one row per second of resampled data, in order.
            timestamps: The real time stamps of the segment before the resampling.
            n_resampled: The number of resampled samples in the segment.

        Returns:
            The rows labelled with whole seconds, in the time zone of `timestamps`.
        """
        origin = timestamps[0].floor('s')
        # Times relative to the origin keep float64 exact (absolute times in ns are about 1e18).
        t = (timestamps.as_unit('ns').asi8 - origin.as_unit('ns').value).astype(np.float64)
        n_in, n = len(t), len(rows)

        # Resampled sample k * system_frequency comes from input position k * system_frequency * n_in / n_resampled.
        position = np.arange(n) * self.system_frequency * (n_in / n_resampled)
        centre = np.interp(position, np.arange(n_in), t)

        # Each whole second inside the segment takes the row with the nearest centre.
        seconds = np.arange(np.ceil(centre[0] / 1e9), np.floor(centre[-1] / 1e9) + 1) * 1e9
        pick = np.clip(np.searchsorted(centre, seconds), 1, n - 1)
        pick = np.where(seconds - centre[pick - 1] < centre[pick] - seconds, pick - 1, pick)

        out = rows.iloc[pick].copy()
        out.index = (origin + pd.to_timedelta(seconds.astype(np.int64), unit='ns')).rename('datetime')
        return out

    def get_hl_ratio(self, df: pd.DataFrame, axes: tuple[str, ...] = ('z',)) -> pd.DataFrame:
        """Calculates the High-Low Ratio (HL-Ratio) of each axis in `axes`, in the column `hl_ratio_<axis>`.

        The filters run on all axes in one call. This gives the same values as one call for each axis.
        """

        order = 3
        cut_off = 1
        window = self.system_frequency * 4
        cut_off = cut_off / self.get_nyquist_freq(self.system_frequency)

        data = df[[f'acc_{axis}' for axis in axes]].to_numpy()

        b, a = signal.butter(order, cut_off, 'low')
        low = signal.filtfilt(b, a, data, axis=0)
        low = np.abs(low.astype(np.float32))

        b, a = signal.butter(order, cut_off, 'high')
        high = signal.filtfilt(b, a, data, axis=0)
        high = np.abs(high.astype(np.float32))

        # Window k is centered on second k, like the 2 s rows of `downsampling`, so that all features of a row
        # describe the same time.
        pad_width = (window // 2, window - window // 2 - 1)

        def window_means(values: np.ndarray) -> np.ndarray:
            # One contiguous axis at a time, so that the sums add in the same order as for a single axis.
            values = np.pad(np.ascontiguousarray(values), pad_width, mode='edge')
            windows = sliding_window_view(values, window)[:: self.system_frequency]
            return np.mean(windows, axis=1, dtype=np.float32)

        out = {}
        for i, axis in enumerate(axes):
            mean_high = window_means(high[:, i])
            mean_low = window_means(low[:, i])
            out[f'hl_ratio_{axis}'] = np.divide(
                mean_high, mean_low, out=np.zeros_like(mean_high), where=mean_low != 0
            )  # NOTE: Check what happens if mean_low is zero

        return pd.DataFrame(out)

    def get_steps_features(self, df: pd.DataFrame, axes: tuple[str, ...] = ('x',)) -> pd.DataFrame:
        """Calculates walking and running features from accelerometer data, both in Hz.

        Both are the step rate of the thigh's angle from vertical (see `cadence`), searched in two
        bands: `walk_feature_x` from about 50 to 215 steps a minute, `run_feature_x` from 120 to 264.
        Each axis in `axes` is taken as the long axis in turn, with the columns `walk_feature_<axis>`
        and `run_feature_<axis>`.
        """

        out = {}
        for axis in axes:
            angle = long_axis_angle(df, axis)
            out[f'walk_feature_{axis}'] = step_rate(angle, self.system_frequency)
            out[f'run_feature_{axis}'] = step_rate(
                angle,
                self.system_frequency,
                stride_band=RUN_STRIDE_BAND,
                search_band=RUN_SEARCH_BAND,
            )

        return pd.DataFrame(out)

    def get_tensor(self, arr: np.ndarray) -> np.ndarray:
        """Creates a tensor from an array."""
        pb = np.vstack((arr[: self.system_frequency], arr))
        pa = np.vstack((arr, arr[-self.system_frequency :]))
        n = pb.shape[0] // self.system_frequency
        tensor = np.concatenate(
            [
                pb[: n * self.system_frequency].reshape(self.system_frequency, n, 3, order='F'),
                pa[: n * self.system_frequency].reshape(self.system_frequency, n, 3, order='F'),
            ],
            axis=0,
        )
        return tensor[:, :-1, :]

    def downsampling(
        self,
        df: pd.DataFrame,
        sums: tuple[str, ...] = ('x', 'z'),
        pairs: tuple[str, ...] = ('xz',),
    ) -> pd.DataFrame:
        """Downsamples the input signal data and computes various statistical features.

        The mean and the standard deviation always have all three axes. `sums` names the axes of the sums, with
        the columns `sum_<axis>` and `sq_sum_<axis>`. `pairs` names the cross products, one column
        `sum_dot_<pair>` for each pair of axes. The filter runs one time for all of them.
        """

        axes = df.values

        b, a = signal.butter(4, 5 / self.get_nyquist_freq(self.system_frequency), 'low')
        filtered = signal.lfilter(b, a, axes, axis=0).astype(np.float32)

        tensor = self.get_tensor(filtered)

        mean = np.mean(tensor, axis=0)
        sd = tensor.std(axis=0, ddof=1)

        # The C order keeps the order in which the float32 values add, so a sum does not depend on the other axes.
        summed = np.ascontiguousarray(tensor[:, :, ['xyz'.index(axis) for axis in sums]])
        sum = np.sum(summed, axis=0)
        sq_sum = np.sum(np.square(summed), axis=0)

        df = pd.DataFrame(
            np.concatenate([mean, sd, sum, sq_sum], axis=1),
            columns=[
                'x',
                'y',
                'z',
                'sd_x',
                'sd_y',
                'sd_z',
                *(f'sum_{axis}' for axis in sums),
                *(f'sq_sum_{axis}' for axis in sums),
            ],
        )
        for pair in pairs:
            i, j = ('xyz'.index(axis) for axis in pair)
            df[f'sum_dot_{pair}'] = np.sum((tensor[:, :, i] * tensor[:, :, j]), axis=0)

        return df

    def check_format(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validates and standardizes the input accelerometer DataFrame."""

        if not self.validation:
            return df

        if not isinstance(df, pd.DataFrame):
            raise TypeError('Input must be a pandas DataFrame.')

        if df.empty:
            raise ValueError('DataFrame cannot be empty.')

        if df.shape[1] != 3:
            raise ValueError(
                f'DataFrame must have exactly 3 columns for accelerometer data, but has {df.shape[1]} columns.'
            )

        if not pd.api.types.is_datetime64_any_dtype(df.index):
            raise ValueError(f'DataFrame index must be of datetime type, but got {df.index.dtype}.')

        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise ValueError(f"Column '{col}' must contain numeric data, but got {df[col].dtype}.")

        df = df.iloc[:, :3]
        df.columns = ['acc_x', 'acc_y', 'acc_z']

        return df

    def _compute_chunk(
        self,
        df: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Computes features for a single chunk of data."""

        # Feature rows are labelled on whole seconds, but a chunk starts and ends between samples. Two neighbouring
        # chunks cut at the same whole second, so that each row is kept exactly once: the first sample of the next
        # chunk is the first sample after this chunk's own part (it is in this chunk's overlap).
        inside = np.flatnonzero(~df['overlap'].to_numpy())
        first, last = inside[0], inside[-1]
        start = df.index[first].floor('s')
        if last + 1 < len(df):
            end = df.index[last + 1].floor('s')
        else:
            end = df.index[last].floor('s') + timedelta(seconds=1)

        df = self._compute(
            df.iloc[:, :3],
            **kwargs,
        )
        df = df.loc[(df.index >= start) & (df.index < end)]

        return df

    def _compute_chunks(self, df: pd.DataFrame, sampling_frequency: float) -> pd.DataFrame:
        """Computes features for a DataFrame in chunks."""

        chunks = DataFrameIterator(df, size=self.size, overlap=self.overlap)
        computed = []

        for chunk in chunks:
            computed.append(self._compute_chunk(chunk, sampling_frequency=sampling_frequency))

        computed = pd.concat(computed)
        computed = computed.sort_index()

        return computed

    def segments(self, df: pd.DataFrame, duration: str | timedelta) -> Any:
        """Splits a DataFrame into segments based on time gaps."""
        td = df.index.to_series().diff()
        duration = pd.Timedelta(duration)

        diff = td > duration
        gaps = diff.cumsum()
        gaps.name = 'gaps'

        return df.groupby(gaps)

    def _compute(self, df: pd.DataFrame, sampling_frequency: float) -> pd.DataFrame:
        """Computes features for a DataFrame."""

        dfs = []
        axes = FEATURE_AXES[self.axes]

        for name, segment in self.segments(df, timedelta(seconds=1)):
            if segment.index[-1] - segment.index[0] < timedelta(seconds=5):
                continue

            timestamps = segment.index
            segment = self.resampling(segment, sampling_frequency)
            hl_ratio = self.get_hl_ratio(segment, axes['hl_ratio'])
            steps_features = self.get_steps_features(segment, axes['step_rate'])
            downsampled = self.downsampling(segment, axes['sum'], axes['sum_dot'])

            n = min(len(hl_ratio), len(steps_features), len(downsampled))
            rows = pd.concat([downsampled, hl_ratio, steps_features], axis=1).iloc[:n]
            dfs.append(self.label_by_time(rows, timestamps, len(segment)))

        dfs = pd.concat(dfs)
        dfs['sf'] = sampling_frequency

        logger.info('Features computed.')

        return dfs

    def compute(self, df: pd.DataFrame, sampling_frequency: float | None = None) -> pd.DataFrame:
        """Computes extracted features from raw accelerometer data.

        This method orchestrates the pipeline: it handles format validation,
        frequency inference, resampling, and optional calibration. It then
        dispatches the computation to either a chunked or batch processing
        backend based on the instance configuration.

        Args:
            df: The input DataFrame containing accelerometer data. Must possess
                a `DatetimeIndex` and contain only accelerometer columns (axes X, Y, Z).
            sampling_frequency: The sampling frequency of the data in Hertz.
                If `None`, it is inferred automatically from the index of `df`.

        Returns:
            A DataFrame containing the computed features.

        Examples:
            Basic usage where frequency is inferred:

            >>> extractor = Features()
            >>> features = extractor.compute(df)

            Explicitly providing frequency:

            >>> features = extractor.compute(df, sampling_frequency=12.5)
        """

        df = self.check_format(df)

        sampling_frequency = sampling_frequency or self.get_sampling_frequency(df)

        if self.calibrate:
            df = AutoCalibrate().compute(df)

        if self.chunking:
            return self._compute_chunks(df, sampling_frequency)
        else:
            return self._compute(df, sampling_frequency)

    def to_sens(
        self,
        df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Converts a DataFrame to the SENS format.

        Args:
            df: The input DataFrame.

        Returns:
            A tuple containing timestamps, data, features, and verbose arrays.
        """
        df = df.copy()
        df.index = df.index.as_unit('ms').astype(np.int64)  # Time in ms (resolution-agnostic)

        df.fillna(0, inplace=True)
        df[FEATURES] = (df[FEATURES] * SENS__FLOAT_FACTOR).astype(np.int32)

        df['data'] = 1
        df['data'] = df['data'].astype(np.int16)

        df['verbose'] = 0
        df['verbose'] = df['verbose'].astype(np.int32)

        return (
            df.index.values,
            df['data'].values,
            df[FEATURES].values,
            df['verbose'].values,
        )

    def _raw_from_sens(
        self,
        timestamps: np.ndarray,
        data: np.ndarray,
    ) -> pd.DataFrame:
        """Converts raw SENS data to a DataFrame."""
        df = pd.DataFrame(
            data,
            index=timestamps,
            columns=['acc_x', 'acc_y', 'acc_z'],
        )

        df = df * SENS__NORMALIZATION_FACTOR
        df.index = pd.to_datetime(df.index, unit='ms')
        df.index.name = 'datetime'

        return df

    def _df_to_sens(
        self,
        df: pd.DataFrame,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
    ]:
        """Converts a DataFrame to the SENS format."""

        df = df / SENS__NORMALIZATION_FACTOR
        timestamps = (df.index.as_unit('ms').astype(np.int64)).values  # ms (resolution-agnostic)
        timestamps = np.array([timestamps])

        data = df.values
        data = np.array([data])

        return timestamps, data

    def compute_sens(
        self,
        timestamps: np.ndarray,
        data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Computes features from SENS data.

        Args:
            timestamps: An array of timestamps.
            data: An array of accelerometer data.

        Returns:
            A tuple containing timestamps, data, features, and verbose arrays in the SENS format.
        """
        df = self._raw_from_sens(timestamps[0], data[0])
        features = self.compute(df)

        return self.to_sens(features)
