# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#

from typing import Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from matplotlib.colors import Colormap
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter

INVALID_DIFFERENCES_OUTLIER_PLOT_ERROR_MSG = (
    "slice_difference must be a nonempty 2D array"
)
"""Raised when :func:`nifreeze.viz.motion_viz.plot_slice_outliers` receives an empty or non-2D difference array."""

MISMATCHED_SHAPES_OUTLIER_PLOT_ERROR_MSG = "Both arrays must have the same shape"
"""Raised when :func:`nifreeze.viz.motion_viz.plot_slice_outliers` receives arrays with different shapes."""

INVALID_COLOR_LIMIT_OUTLIER_PLOT_ERROR_MSG = "color_limit must be finite and positive"
"""Raised when :func:`nifreeze.viz.motion_viz.plot_slice_outliers` receives an invalid color limit."""

INVALID_TICK_COUNT_OUTLIER_PLOT_ERROR_MSG = "Tick counts must be at least 2"
"""Raised when :func:`nifreeze.viz.motion_viz.plot_slice_outliers` receives a tick count below two."""

ORIENTATIONS = ["sagittal", "coronal", "axial"]


def _extract_slice(img_data: np.ndarray, orientation: str, slice_idx: int) -> np.ndarray:
    """Extract slice data from the given volume at the given orientation slice index.

    Parameters
    ----------
    img_data : :obj:`~numpy.ndarray`
        Image data to be sliced.
    orientation : :obj:`str`
        Orientation. Can be one of obj:`ORIENTATIONS`.
    slice_idx : :obj:`int`
        Slice index.

    Returns
    -------
    :obj:`~numpy.ndarray`
        Image slice.
    """

    axis = ORIENTATIONS.index(orientation)

    axis_sizw = img_data.shape[axis]

    if not (0 <= slice_idx < axis_sizw):
        raise IndexError(
            f"Slice index {slice_idx} out of bounds for axis {orientation} with size {axis_sizw}"
        )

    slice_obj: list[int | slice] = [slice(None)] * 3
    slice_obj[axis] = slice_idx
    slice_2d = img_data[tuple(slice_obj)]
    return slice_2d if axis == 2 else np.rot90(slice_2d)


def plot_framewise_displacement(
    fd: pd.DataFrame,
    labels: list,
    cmap_name: str = "viridis",
    ax: Union[Axes, None] = None,
) -> Axes:
    """Plot framewise displacement data.

    Plots the framewise displacement data corresponding to different
    realizations.

    Parameters
    ----------
    fd : :obj:`~pandas.DataFrame`
        Framewise displacement values.
    labels : :obj:`list`
        Labels for legend.
    cmap_name : :obj:`str`, optional
        Colormap name.
    ax : :obj:`~matplotlib.axes.Axes`, optional
        Figure axes.

    Returns
    -------
    ax : :obj:`~matplotlib.axes.Axes`
        Figure plot axis.
    """

    n_cols = len(fd.columns)
    n_labels = len(labels)

    if n_cols != n_labels:
        raise ValueError(
            f"The number of realizations and labels does not match: {n_cols}; {n_labels}"
        )

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6), constrained_layout=True)

    # Plot the framewise displacement
    n_frames = fd.index.to_numpy()

    cmap = colormaps[cmap_name].resampled(n_cols)
    colors = [mcolors.to_hex(cmap(i)) for i in range(n_cols)]

    for i, col in enumerate(fd.columns):
        ax.plot(n_frames, fd[col], label=labels[i], color=colors[i])

    ax.set_ylabel("FD (mm)")
    ax.legend(loc="upper right")
    ax.set_xticks([])  # Hide x-ticks to keep x-axis clean

    return ax


def plot_volumewise_motion(
    frames: np.ndarray,
    motion_params: np.ndarray,
    ax: np.ndarray | None = None,
) -> np.ndarray:
    """Plot mean volume-wise motion parameters.

    Plots the mean translation and rotation parameters along the ``x``, ``y``,
    and ``z`` axes.

    Parameters
    ----------
    frames : :obj:`~numpy.ndarray`
        Frame indices.
    motion_params : :obj:`~numpy.ndarray`
        Motion parameters.Motion parameters: translation and rotation. Each row
        represents one frame, and columns represent each coordinate axis ``x``,
        ``y``, and ``z``. Translation parameters are followed by rotation
        parameters column-wise.
    ax : :obj:`~numpy.ndarray`, optional
        Figure axes.

    Returns
    -------
    ax : :obj:`~numpy.ndarray`
        Figure plot axes array.
    """

    if ax is None:
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)

    # Plot translations
    ax[0].plot(frames, motion_params[:, 0], label="x")
    ax[0].plot(frames, motion_params[:, 1], label="y")
    ax[0].plot(frames, motion_params[:, 2], label="z")
    ax[0].set_ylabel("Translation (mm)")
    ax[0].legend(loc="upper right")
    ax[0].set_title("Translation vs frames")

    # Plot rotations
    ax[1].plot(frames, motion_params[:, 3], label="Rx")
    ax[1].plot(frames, motion_params[:, 4], label="Ry")
    ax[1].plot(frames, motion_params[:, 5], label="Rz")
    ax[1].set_ylabel("Rotation (deg)")
    ax[1].set_xlabel("Time (s)")
    ax[1].legend(loc="upper right")
    ax[1].set_title("Rotation vs frames")

    return ax


def plot_motion_overlay(
    rel_diff: np.ndarray,
    img_data: np.ndarray,
    brain_mask: np.ndarray,
    orientation: str,
    slice_idx: int,
    smooth: bool = True,
    ax: Union[Axes, None] = None,
) -> Axes:
    """
    Plot motion relative difference on a given orientation and slice of the imaging data.

    The values of the relative difference can optionally be smoothed using a
    Gaussian filter for a more appealing visual result.

    Parameters
    ----------
    rel_diff : :obj:`~numpy.ndarray`
        Relative motion difference.
    img_data : :obj:`~numpy.ndarray`
        Imaging data.
    brain_mask : :obj:`~numpy.ndarray`
        Brain mask.
    orientation : :obj:`str`
        Orientation. Can be one of obj:`ORIENTATIONS`.
    slice_idx : :obj:`int`
        Slice index to plot.
    smooth : :obj:`bool`, optional
        :obj:`True` to smooth the motion relative difference.
    ax : :obj:`~matplotlib.axes.Axes`, optional
        Figure axis.

    Returns
    -------
    ax : :obj:`~matplotlib.axes.Axes`
        Figure plot axis.
    """

    # Check dimensionality
    if img_data.shape != rel_diff.shape:
        raise IndexError(
            f"Dimension mismatch: imaging data shape {img_data.shape}, "
            f"overlay shape {rel_diff.shape}"
        )

    # Smooth the relative difference
    smoothed_diff = rel_diff
    if smooth:
        smoothed_diff = gaussian_filter(rel_diff, sigma=1)

    # Mask the background
    masked_img_data = np.where(brain_mask, img_data, np.nan)
    masked_smooth_diff = np.where(brain_mask, smoothed_diff, np.nan)

    masked_img_slice = _extract_slice(masked_img_data, orientation, slice_idx)
    diff_img_slice = _extract_slice(masked_smooth_diff, orientation, slice_idx)

    # Show overlay on a slice
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 5), constrained_layout=True)

    ax.imshow(masked_img_slice, cmap="gray")
    im = ax.imshow(diff_img_slice, cmap="bwr", alpha=0.5)
    ax.figure.colorbar(im, ax=ax, label="Relative Difference (%)")
    ax.set_title("Smoothed Relative Difference Overlay")
    ax.axis("off")

    return ax


def plot_slice_outliers(
    slice_difference: ArrayLike,
    outliers: ArrayLike,
    *,
    cmap: str | Colormap = "RdBu_r",
    line_color: str = "#4477bb",
    background_color: str = "#eaeaf2",
    grid_color: str = "white",
    figsize: tuple[float, float] = (9, 7.5),
    color_limit: float = 4,
    max_volume_ticks: int = 11,
    max_slice_ticks: int = 8,
) -> Figure:
    """Plot slice differences and the percentage of outliers per volume.

    The heatmap shows the standardized mean slice difference for each slice and volume.
    Blue and red indicate negative and positive deviations, respectively. The upper
    panel shows the percentage of slices marked as outliers in each volume. The
    visualization follows :footcite:p:`bastiani_automated_2019` (Fig. 5), showing the
    frequency and slice-wise distribution of outliers.

    Parameters
    ----------
    slice_difference : :obj:`~numpy.typing.ArrayLike`
        Standardized slice differences, shaped (slices, volumes).
    outliers : :obj:`~numpy.typing.ArrayLike`
        Outlier map of the same shape; nonzero values indicate outliers.
    cmap : :obj:`str` or :obj:`~matplotlib.colors.Colormap`, optional
        Heatmap colormap.
    line_color : :obj:`str`, optional
        Color of the outlier-percentage line.
    background_color : :obj:`str`, optional
        Background color of the upper plot.
    grid_color : :obj:`str`, optional
        Grid color of the upper plot.
    figsize : :obj:`tuple`, optional
        Figure width and height in inches.
    color_limit : :obj:`float`, optional
        Positive limit for the symmetric heatmap scale.
    max_volume_ticks : :obj:`int`, optional
        Maximum number of volume tick labels.
    max_slice_ticks : :obj:`int`, optional
        Maximum number of slice tick labels.

    Returns
    -------
    :obj:`~matplotlib.figure.Figure
        Matplotlib figure.

    References
    ----------
    .. footbibliography::
    """

    differences = np.asarray(slice_difference, dtype=float)
    outliers = np.asarray(outliers)

    if differences.ndim != 2 or differences.size == 0:
        raise ValueError(INVALID_DIFFERENCES_OUTLIER_PLOT_ERROR_MSG)
    if outliers.shape != differences.shape:
        raise ValueError(MISMATCHED_SHAPES_OUTLIER_PLOT_ERROR_MSG)
    if not np.isfinite(color_limit) or color_limit <= 0:
        raise ValueError(INVALID_COLOR_LIMIT_OUTLIER_PLOT_ERROR_MSG)
    if max_volume_ticks < 2 or max_slice_ticks < 2:
        raise ValueError(INVALID_TICK_COUNT_OUTLIER_PLOT_ERROR_MSG)

    n_slices, n_volumes = differences.shape
    outlier_percent = 100 * np.count_nonzero(outliers, axis=0) / n_slices

    fig = plt.figure(figsize=figsize, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 8], width_ratios=[20, 1], hspace=0.02)
    top = fig.add_subplot(grid[0, 0])
    heat = fig.add_subplot(grid[1, 0], sharex=top)
    color_axis = fig.add_subplot(grid[1, 1])

    # Plot the percentage of outlier slices for each volume
    top.set_facecolor(background_color)
    top.plot(np.arange(n_volumes), outlier_percent, color=line_color)
    top.set_ylabel("% outliers")
    top.set_ylim(0, max(5, outlier_percent.max() * 1.1))
    top.grid(color=grid_color)
    top.tick_params(axis="x", labelbottom=False)

    # Show each slice-volume difference on a symmetric color scale
    image = heat.imshow(
        differences,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        cmap=cmap,
        vmin=-color_limit,
        vmax=color_limit,
    )
    heat.set_xlabel("Volume")
    heat.set_ylabel("Slice")

    # Choose evenly spaced integer ticks, including both endpoints
    heat.set_xticks(np.unique(np.linspace(
        0, n_volumes - 1, min(n_volumes, max_volume_ticks), dtype=int
    )))
    heat.set_yticks(np.unique(np.linspace(
        0, n_slices - 1, min(n_slices, max_slice_ticks), dtype=int
    )))

    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_label("No. std. devs away from mean slice-difference")

    return fig
