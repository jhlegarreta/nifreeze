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


import numpy as np
import pandas as pd
import pytest
from dipy.data import read_stanford_hardi
from dipy.segment.mask import median_otsu
from matplotlib.figure import Figure
from scipy.ndimage import affine_transform, binary_dilation
from skimage.morphology import ball

from nifreeze.analysis.motion import compute_percentage_change
from nifreeze.viz.motion_viz import (
    INVALID_COLOR_LIMIT_OUTLIER_PLOT_ERROR_MSG,
    INVALID_DIFFERENCES_OUTLIER_PLOT_ERROR_MSG,
    INVALID_TICK_COUNT_OUTLIER_PLOT_ERROR_MSG,
    MISMATCHED_SHAPES_OUTLIER_PLOT_ERROR_MSG,
    ORIENTATIONS,
    plot_framewise_displacement,
    plot_motion_overlay,
    plot_slice_outliers,
    plot_volumewise_motion,
)

img, _ = read_stanford_hardi()
img_data = img.get_fdata()


def test_plot_framewise_displacement(request, tmp_path):
    rng = request.node.rng

    n_frames = 100
    low = 0.0
    high = 1.0

    # Simulate framewise_displacement for a given number of frames
    fd1 = rng.uniform(low=low, high=high, size=n_frames)
    fd2 = rng.uniform(low=low, high=high, size=n_frames)

    fd = pd.DataFrame({"fd1": fd1, "fd2": fd2})

    labels = ["AFNI 3dVolreg FD", "nifreeze FD", "foo"]

    # Test appropriate dimensionality of data
    with pytest.raises(ValueError):
        _ = plot_framewise_displacement(fd, labels)

    labels = labels[:-1]
    ax = plot_framewise_displacement(fd, labels)
    assert isinstance(ax.figure, Figure)
    fig = ax.figure
    out_svg = tmp_path / "framewise_displacement.svg"
    fig.savefig(out_svg, format="svg")


def test_plot_volumewise_motion(request, tmp_path):
    rng = request.node.rng

    # Simulate motion for a given number of frames
    n_frames = 100
    frames = np.arange(n_frames)

    # Simulated translations (in mm)
    translations = rng.standard_normal((n_frames, 3)).cumsum(axis=0) * 0.2

    # Simulated rotations (in degrees)
    rotations = rng.standard_normal((n_frames, 3)).cumsum(axis=0) * 0.1

    # Combine into one motion matrix: shape (n_frames, 6)
    motion_params = np.hstack([translations, rotations])

    ax = plot_volumewise_motion(frames, motion_params)
    assert isinstance(ax[0].figure, Figure)
    fig = ax[0].figure
    out_svg = tmp_path / "volumewise_motion.svg"
    fig.savefig(out_svg, format="svg")


@pytest.mark.parametrize("orientation", ["axial", "coronal", "sagittal"])
def test_plot_motion_overlay(tmp_path, orientation):
    _, brain_mask = median_otsu(img_data, vol_idx=[0])
    brain_mask = binary_dilation(brain_mask, ball(2))

    # Create an affine transformation (rotation + translation)
    theta = np.deg2rad(5)  # 5 degree rotation
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    # Rotate around Z axis and shift by +5 in x and -3 in y
    rotation_matrix = np.array([[cos_t, -sin_t, 0], [sin_t, cos_t, 0], [0, 0, 1]])
    translation = np.array([5, -3, 0])  # in voxel units

    # Transform matrix
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = translation

    # Inverse affine because scipy applies the inverse
    inv_transform = np.linalg.inv(transform)

    dwi_dir_data = img_data[..., 1]

    # Apply the transformation
    shifted = affine_transform(
        dwi_dir_data, inv_transform[:3, :3], offset=inv_transform[:3, 3], order=1
    )

    # Compute relative difference
    rel_diff = compute_percentage_change(dwi_dir_data, shifted, brain_mask)

    # Clip values for visualization purposes
    rel_diff = np.clip(rel_diff, -10, 10)

    smooth = True
    axis = ORIENTATIONS.index(orientation)
    slice_idx = img_data.shape[axis] // 2

    with pytest.raises(IndexError):
        _ = plot_motion_overlay(
            rel_diff[..., np.newaxis],
            dwi_dir_data,
            brain_mask,
            orientation,
            slice_idx,
            smooth=smooth,
        )

    _slice_idx = img_data.shape[axis]
    with pytest.raises(IndexError):
        _ = plot_motion_overlay(
            rel_diff,
            dwi_dir_data,
            brain_mask,
            orientation,
            _slice_idx,
            smooth=smooth,
        )

    ax = plot_motion_overlay(
        rel_diff, dwi_dir_data, brain_mask, orientation, slice_idx, smooth=smooth
    )
    assert isinstance(ax.figure, Figure)
    fig = ax.figure
    out_svg = tmp_path / "motion_overlay.svg"
    fig.savefig(out_svg, format="svg")


@pytest.mark.parametrize(
    ("differences", "outliers", "kwargs", "message"),
    [
        ([], [], {}, INVALID_DIFFERENCES_OUTLIER_PLOT_ERROR_MSG),
        ([1, 2], [0, 0], {}, INVALID_DIFFERENCES_OUTLIER_PLOT_ERROR_MSG),
        (np.zeros((2, 3)), np.zeros((3, 2)), {}, MISMATCHED_SHAPES_OUTLIER_PLOT_ERROR_MSG),
        (np.zeros((2, 3)), np.zeros((2, 3)), {"color_limit": 0}, INVALID_COLOR_LIMIT_OUTLIER_PLOT_ERROR_MSG),
        (np.zeros((2, 3)), np.zeros((2, 3)), {"color_limit": np.nan}, INVALID_COLOR_LIMIT_OUTLIER_PLOT_ERROR_MSG),
        (np.zeros((2, 3)), np.zeros((2, 3)), {"max_volume_ticks": 1}, INVALID_TICK_COUNT_OUTLIER_PLOT_ERROR_MSG),
        (np.zeros((2, 3)), np.zeros((2, 3)), {"max_slice_ticks": 1}, INVALID_TICK_COUNT_OUTLIER_PLOT_ERROR_MSG),
    ],
)
def test_plot_outlier_distribution_errors(differences, outliers, kwargs, message):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        plot_outlier_distribution(differences, outliers, **kwargs)


@pytest.mark.parametrize(
    ("n_slices", "n_volumes"),
    [(72, 111), (60, 90), (84, 125)],
)
def test_plot_outlier_distribution(request, tmp_path, n_slices, n_volumes):
    rng = request.node.rng

    brain_start = n_slices // 8
    brain_stop = n_slices - n_slices // 10

    differences = np.zeros((n_slices, n_volumes))
    differences[brain_start:brain_stop] = rng.normal(
        0, 0.6, (brain_stop - brain_start, n_volumes)
    )
    outliers = np.zeros((n_slices, n_volumes), dtype=bool)

    # Sample random positions in each band and in the brain region
    for start, stop, count in (
        (0, brain_start, 5),
        (brain_start, brain_stop, 30),
        (brain_stop, n_slices, 5),
    ):
        positions = rng.choice((stop - start) * n_volumes, count, replace=False)
        slices = start + positions // n_volumes
        volumes = positions % n_volumes
        outliers[slices, volumes] = True
        differences[slices, volumes] = -4

    fig = plot_slice_outliers(differences, outliers)
    assert isinstance(fig, Figure)

    out_svg = tmp_path / "slice_outliers.svg"
    fig.savefig(out_svg, format="svg")
    plt.close(fig)
