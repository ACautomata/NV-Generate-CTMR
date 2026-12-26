"""Unit tests for the pure helpers of 2.5D FID evaluation."""

from __future__ import annotations

import unittest

import torch

from nvgenerate.evaluation.fid import (
    EmptySliceFilter,
    FeatureMapSpatialAverager,
    MedicalnetIntensityNormaliser,
    RadimagenetIntensityNormaliser,
)


class EmptySliceFilterTest(unittest.TestCase):
    """Keep slices whose maximum intensity reaches the threshold."""

    def test_keeps_slices_at_or_above_the_empty_threshold(self) -> None:
        slices = [
            torch.full((1, 3, 2, 2), -800.0),
            torch.full((1, 3, 2, 2), -700.0),
            torch.full((1, 3, 2, 2), 0.0),
        ]
        self.assertEqual([False, True, True], EmptySliceFilter().drop(slices, -700))

    def test_single_voxel_above_threshold_keeps_the_slice(self) -> None:
        slice_tensor = torch.full((1, 3, 2, 2), -900.0)
        slice_tensor[0, 0, 1, 1] = -100.0
        self.assertEqual([True], EmptySliceFilter().drop([slice_tensor], -700))


class FeatureMapSpatialAveragerTest(unittest.TestCase):
    """Average trailing spatial dimensions according to tensor rank."""

    def setUp(self) -> None:
        self.averager = FeatureMapSpatialAverager()

    def test_4d_feature_map_averages_height_and_width(self) -> None:
        feature_map = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
        averaged = self.averager.average(feature_map, keepdim=False)
        self.assertEqual((2, 3), averaged.shape)
        self.assertTrue(torch.allclose(feature_map.mean(dim=(2, 3)), averaged))
        kept = self.averager.average(feature_map, keepdim=True)
        self.assertEqual((2, 3, 1, 1), kept.shape)

    def test_5d_feature_map_averages_all_three_spatial_dimensions(self) -> None:
        feature_map = torch.randn(2, 3, 4, 5, 6)
        averaged = self.averager.average(feature_map, keepdim=False)
        self.assertEqual((2, 3), averaged.shape)
        self.assertTrue(torch.allclose(feature_map.mean(dim=(2, 3, 4)), averaged))
        self.assertEqual((2, 3, 1, 1, 1), self.averager.average(feature_map, keepdim=True).shape)

    def test_2d_feature_map_is_returned_unchanged(self) -> None:
        feature_map = torch.randn(4, 7)
        returned = self.averager.average(feature_map)
        self.assertIs(feature_map, returned)

    def test_unsupported_rank_is_returned_unchanged(self) -> None:
        feature_map = torch.randn(1, 2, 3, 4, 5, 6)
        self.assertIs(feature_map, self.averager.average(feature_map))


class MedicalnetIntensityNormaliserTest(unittest.TestCase):
    """Normalise volumes to zero mean and unit standard deviation."""

    def setUp(self) -> None:
        self.normaliser = MedicalnetIntensityNormaliser()

    def test_normalises_4d_volumes_per_channel_and_sample(self) -> None:
        volume = torch.randn(2, 3, 4, 5) * 10 + 50
        normalised = self.normaliser.normalise(volume)
        self.assertAlmostEqual(0.0, normalised.mean(dim=(2, 3)).abs().max().item(), places=4)
        self.assertAlmostEqual(1.0, normalised.std(dim=(2, 3)).min().item(), places=3)

    def test_normalises_5d_volumes_over_all_spatial_dimensions(self) -> None:
        volume = torch.randn(1, 2, 3, 4, 5) * 3 + 7
        normalised = self.normaliser.normalise(volume)
        self.assertAlmostEqual(0.0, normalised.mean(dim=(2, 3, 4)).abs().max().item(), places=4)
        self.assertAlmostEqual(1.0, normalised.std(dim=(2, 3, 4)).min().item(), places=3)

    def test_volumes_of_other_ranks_pass_through(self) -> None:
        volume = torch.randn(3, 4, 5)
        self.assertIs(volume, self.normaliser.normalise(volume))


class RadimagenetIntensityNormaliserTest(unittest.TestCase):
    """Min-max scale volumes and subtract the ImageNet channel means."""

    def setUp(self) -> None:
        self.normaliser = RadimagenetIntensityNormaliser()

    def test_4d_normalisation_scales_and_subtracts_imagenet_means(self) -> None:
        volume = torch.tensor(
            [
                [
                    [[0.0, 1.0], [2.0, 3.0]],
                    [[10.0, 20.0], [30.0, 40.0]],
                    [[-1.0, 0.0], [1.0, 2.0]],
                ]
            ]
        )
        original = volume.clone()
        normalised = self.normaliser.normalise(volume)
        expected = (original - (-1.0)) / (40.0 - (-1.0) + 1e-10)
        expected[:, 0, ...] -= 0.406
        expected[:, 1, ...] -= 0.456
        expected[:, 2, ...] -= 0.485
        self.assertTrue(torch.allclose(expected, normalised, atol=1e-5))

    def test_norm2d_normalises_each_batch_slice_independently(self) -> None:
        first = torch.tensor(
            [
                [
                    [[0.0, 1.0], [2.0, 3.0]],
                    [[10.0, 20.0], [30.0, 40.0]],
                    [[5.0, 5.0], [5.0, 6.0]],
                ]
            ]
        )
        second = first * 10.0 + 5.0
        volume = torch.cat([first, second], dim=0)
        normalised = self.normaliser.normalise(volume.clone(), norm2d=True)
        self.assertTrue(torch.allclose(normalised[0], normalised[1], atol=1e-5))
        min2d = first.amin(dim=(2, 3), keepdim=True)
        max2d = first.amax(dim=(2, 3), keepdim=True)
        expected = (first - min2d) / (max2d - min2d + 1e-10)
        expected[:, 0, ...] -= 0.406
        expected[:, 1, ...] -= 0.456
        expected[:, 2, ...] -= 0.485
        self.assertTrue(torch.allclose(expected, normalised[0], atol=1e-5))

    def test_5d_normalisation_scales_over_the_whole_volume(self) -> None:
        volume = torch.randn(1, 3, 2, 2, 2)
        original = volume.clone()
        normalised = self.normaliser.normalise(volume)
        expected = (original - original.min()) / (original.max() - original.min() + 1e-10)
        expected[:, 0, ...] -= 0.406
        expected[:, 1, ...] -= 0.456
        expected[:, 2, ...] -= 0.485
        self.assertTrue(torch.allclose(expected, normalised, atol=1e-5))

    def test_volumes_of_other_ranks_pass_through(self) -> None:
        volume = torch.randn(3, 4, 5)
        self.assertIs(volume, self.normaliser.normalise(volume))


if __name__ == "__main__":
    unittest.main()
