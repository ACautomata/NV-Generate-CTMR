"""Unit tests for pure training helpers: dimension rounding, VAE loss, modality augmentation and transforms."""

from __future__ import annotations

import math
import unittest
import warnings

import torch
from monai.transforms import Compose, ScaleIntensityRanged, ScaleIntensityRangePercentilesd

from nvgenerate.training.loss import VAEKullbackLeiblerLoss
from nvgenerate.training.modality import ModalityLabelAugmenter
from nvgenerate.training.preprocessing import DimensionRounder
from nvgenerate.training.transforms import (
    FixedIntensityTransformFactory,
    RandomIntensityTransformFactory,
    VaeTransformBuilder,
)


class DimensionRounderTest(unittest.TestCase):
    """Round volume dimensions to the nearest multiple of a base."""

    def setUp(self) -> None:
        self.rounder = DimensionRounder()

    def test_rounds_to_nearest_multiple(self) -> None:
        self.assertEqual(256, self.rounder.round_to_multiple(256, 128))
        self.assertEqual(128, self.rounder.round_to_multiple(100, 128))
        self.assertEqual(256, self.rounder.round_to_multiple(200, 128))
        self.assertEqual(64, self.rounder.round_to_multiple(90, 64))
        self.assertEqual(128, self.rounder.round_to_multiple(100, 64))

    def test_uses_bankers_rounding_for_exact_halves(self) -> None:
        self.assertEqual(256, self.rounder.round_to_multiple(192, 128))
        self.assertEqual(256, self.rounder.round_to_multiple(320, 128))

    def test_clamps_small_numbers_to_one_base(self) -> None:
        self.assertEqual(128, self.rounder.round_to_multiple(0, 128))
        self.assertEqual(128, self.rounder.round_to_multiple(1, 128))
        self.assertEqual(64, self.rounder.round_to_multiple(32, 64))


class VAEKullbackLeiblerLossTest(unittest.TestCase):
    """Compute the VAE KL divergence averaged over the batch."""

    def setUp(self) -> None:
        self.loss = VAEKullbackLeiblerLoss()

    def test_zero_for_a_standard_normal_latent(self) -> None:
        z_mu = torch.zeros((2, 3, 4))
        z_sigma = torch.ones((2, 3, 4))
        self.assertAlmostEqual(0.0, self.loss(z_mu, z_sigma).item(), delta=1e-7)

    def test_unit_mu_adds_half_per_latent_element(self) -> None:
        z_mu = torch.ones((2, 2, 2))
        z_sigma = torch.ones((2, 2, 2))
        self.assertAlmostEqual(2.0, self.loss(z_mu, z_sigma).item(), places=5)

    def test_averages_over_batch_and_sums_latent_dimensions(self) -> None:
        z_mu = torch.zeros((2, 2, 2))
        z_mu[1] = 1.0
        z_sigma = torch.ones((2, 2, 2))
        self.assertAlmostEqual(1.0, self.loss(z_mu, z_sigma).item(), places=5)

    def test_sigma_term_matches_closed_form_value(self) -> None:
        z_mu = torch.zeros((1, 1))
        z_sigma = torch.full((1, 1), 2.0)
        expected = 0.5 * (3.0 - math.log(4.0 + 1e-10))
        self.assertAlmostEqual(expected, self.loss(z_mu, z_sigma).item(), places=5)


class ModalityLabelAugmenterTest(unittest.TestCase):
    """Deterministic boundary behaviour of modality label augmentation."""

    def setUp(self) -> None:
        self.augmenter = ModalityLabelAugmenter()

    def test_probability_one_zeroes_every_label(self) -> None:
        labels = torch.tensor([[[0, 1, 2, 8]]], dtype=torch.long)
        output = self.augmenter.augment(labels, prob=1.0)
        self.assertTrue(torch.equal(torch.zeros_like(labels), output))

    def test_probability_zero_preserves_every_label(self) -> None:
        labels = torch.tensor([[[0, 1, 2, 8, 9, 12]]], dtype=torch.long)
        expected = labels.clone()
        output = self.augmenter.augment(labels, prob=0.0)
        self.assertTrue(torch.equal(expected, output))


class IntensityTransformFactoryTest(unittest.TestCase):
    """Fixed and random intensity transform factories select transforms per modality."""

    def setUp(self) -> None:
        self.fixed_factory = FixedIntensityTransformFactory()
        self.random_factory = RandomIntensityTransformFactory()

    def test_fixed_factory_returns_modality_specific_transform(self) -> None:
        ct_transforms = self.fixed_factory.create("ct")
        mri_transforms = self.fixed_factory.create("mri")
        self.assertEqual(1, len(ct_transforms))
        self.assertIsInstance(ct_transforms[0], ScaleIntensityRanged)
        self.assertEqual(1, len(mri_transforms))
        self.assertIsInstance(mri_transforms[0], ScaleIntensityRangePercentilesd)

    def test_random_factory_returns_four_mri_transforms_and_none_for_ct(self) -> None:
        self.assertEqual([], self.random_factory.create("ct"))
        self.assertEqual(4, len(self.random_factory.create("mri")))

    def test_unknown_modality_warns_and_returns_no_transforms(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = self.fixed_factory.create("us")
        self.assertEqual([], result)
        self.assertTrue(any("only support" in str(warning.message) for warning in caught))
        with warnings.catch_warnings(record=True) as caught_random:
            warnings.simplefilter("always")
            random_result = self.random_factory.create("us")
        self.assertEqual([], random_result)
        self.assertTrue(any("only support" in str(warning.message) for warning in caught_random))


class VaeTransformBuilderTest(unittest.TestCase):
    """Build the validation VAE transform pipeline and validate spacing options."""

    def test_validation_pipeline_is_a_compose_pipeline(self) -> None:
        pipeline = VaeTransformBuilder().build(is_train=False, modality="ct", random_aug=False)
        self.assertIsInstance(pipeline, Compose)
        self.assertGreaterEqual(len(pipeline.transforms), 5)

    def test_invalid_spacing_type_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as context:
            VaeTransformBuilder().build(is_train=False, modality="ct", random_aug=False, spacing_type="bogus")
        self.assertIn("spacing_type", str(context.exception))


if __name__ == "__main__":
    unittest.main()
