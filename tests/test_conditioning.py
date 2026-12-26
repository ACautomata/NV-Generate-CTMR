"""Unit tests for conditioning tensor construction and mask conditioning vectors."""

from __future__ import annotations

import unittest

import torch

from nvgenerate.controlnet.conditioning import BinaryLabelEncoder
from nvgenerate.image.conditioning import ConditioningTensorBuilder
from nvgenerate.mask.conditioning import (
    ANATOMY_SIZE_IDX,
    MaskConditioningBuilder,
    TumorConditionTargetResolver,
)


class ConditioningTensorBuilderTest(unittest.TestCase):
    """Build spacing, body-region and modality tensors for diffusion sampling."""

    def test_build_returns_scaled_half_precision_spacing_and_body_regions(self) -> None:
        label_volume = torch.zeros((1, 3, 3, 3))
        label_volume[0, 0, 0, 0] = 22
        label_volume[0, 2, 2, 2] = 1
        builder = ConditioningTensorBuilder()
        spacing, top_index, bottom_index, modality = builder.build(
            label_volume, (0.5, 0.25, 1.0), 3, include_body_region=True, device=torch.device("cpu")
        )
        self.assertEqual(torch.float16, spacing.dtype)
        self.assertEqual([[50.0, 25.0, 100.0]], spacing.tolist())
        self.assertEqual(torch.float16, top_index.dtype)
        self.assertEqual([[100.0, 0.0, 0.0, 0.0]], top_index.tolist())
        self.assertEqual([[0.0, 0.0, 100.0, 0.0]], bottom_index.tolist())
        self.assertEqual(torch.long, modality.dtype)
        self.assertEqual([3], modality.tolist())

    def test_build_skips_body_region_indices_when_disabled(self) -> None:
        label_volume = torch.zeros((1, 3, 3, 3))
        builder = ConditioningTensorBuilder()
        spacing, top_index, bottom_index, modality = builder.build(
            label_volume, (0.5, 0.5, 0.5), 1, include_body_region=False, device=torch.device("cpu")
        )
        self.assertIsNone(top_index)
        self.assertIsNone(bottom_index)
        self.assertEqual([[50.0, 50.0, 50.0]], spacing.tolist())
        self.assertEqual([1], modality.tolist())

    def test_body_regions_come_from_the_first_and_last_present_labels(self) -> None:
        label_volume = torch.zeros((1, 3, 3, 3))
        label_volume[0, 0, 0, 0] = 29
        label_volume[0, 1, 1, 1] = 28
        label_volume[0, 2, 2, 2] = 94
        _, top_index, bottom_index, _ = ConditioningTensorBuilder().build(
            label_volume, (1.0, 1.0, 1.0), 1, include_body_region=True, device=torch.device("cpu")
        )
        self.assertEqual([[0.0, 100.0, 0.0, 0.0]], top_index.tolist())
        self.assertEqual([[0.0, 0.0, 0.0, 100.0]], bottom_index.tolist())


class BinaryLabelEncoderTest(unittest.TestCase):
    """Encode integer label volumes as binary bit planes."""

    def test_encode_returns_little_endian_bit_planes(self) -> None:
        labels = torch.tensor([[[[[0, 5], [7, 8]]]]], dtype=torch.long)
        encoded = BinaryLabelEncoder().encode(labels, bits=4)
        self.assertEqual((1, 4, 1, 2, 2), encoded.shape)
        self.assertEqual(torch.uint8, encoded.dtype)
        self.assertEqual([0, 0, 0, 0], encoded[0, :, 0, 0, 0].tolist())
        self.assertEqual([1, 0, 1, 0], encoded[0, :, 0, 0, 1].tolist())
        self.assertEqual([1, 1, 1, 0], encoded[0, :, 0, 1, 0].tolist())
        self.assertEqual([0, 0, 0, 1], encoded[0, :, 0, 1, 1].tolist())

    def test_encode_defaults_to_eight_bits(self) -> None:
        labels = torch.tensor([[[[[255, 1]]]]], dtype=torch.long)
        encoded = BinaryLabelEncoder().encode(labels)
        self.assertEqual((1, 8, 1, 1, 2), encoded.shape)
        self.assertEqual([1] * 8, encoded[0, :, 0, 0, 0].tolist())
        self.assertEqual([1, 0, 0, 0, 0, 0, 0, 0], encoded[0, :, 0, 0, 1].tolist())

    def test_encode_truncates_to_requested_bit_width(self) -> None:
        labels = torch.tensor([[[[[5]]]]], dtype=torch.long)
        encoded = BinaryLabelEncoder().encode(labels, bits=2)
        self.assertEqual([1, 0], encoded[0, :, 0, 0, 0].tolist())


class MaskConditioningBuilderTest(unittest.TestCase):
    """Build and validate the 19-d mask conditioning vector."""

    def setUp(self) -> None:
        self.builder = MaskConditioningBuilder()

    def test_build_defaults_every_slot_to_minus_one(self) -> None:
        conditioning = self.builder.build([])
        self.assertEqual(19, len(conditioning))
        self.assertEqual([-1.0] * 19, conditioning)

    def test_build_sets_the_requested_anatomy_slot(self) -> None:
        liver = self.builder.build([["liver", 0.5]])
        self.assertEqual(0.5, liver[ANATOMY_SIZE_IDX["liver"]])
        self.assertEqual(-1.0, liver[ANATOMY_SIZE_IDX["spleen"]])
        lesion = self.builder.build([["bone lesion", 1]])
        self.assertEqual(1.0, lesion[ANATOMY_SIZE_IDX["bone lesion"]])

    def test_build_normalises_and_clips_demographics(self) -> None:
        demographics = [["age", 60], ["sex", "M"], ["weight", 250], ["bmi", 37.5], ["height", 150]]
        conditioning = self.builder.build([], demographics)
        self.assertEqual(0.5, conditioning[14])
        self.assertEqual(1.0, conditioning[15])
        self.assertEqual(1.0, conditioning[16])
        self.assertEqual(0.5, conditioning[17])
        self.assertEqual(0.75, conditioning[18])

    def test_build_maps_non_male_sex_to_zero(self) -> None:
        conditioning = self.builder.build([], [["sex", "female"]])
        self.assertEqual(0.0, conditioning[15])

    def test_validate_controllable_anatomy_rejects_unknown_name(self) -> None:
        with self.assertRaises(ValueError) as context:
            self.builder.validate_controllable_anatomy([["fake organ", 1.0]])
        self.assertIn("fake organ", str(context.exception))

    def test_validate_controllable_anatomy_accepts_known_names(self) -> None:
        self.builder.validate_controllable_anatomy([["liver", 0.5], ["lung tumor", 1]])
        self.builder.validate_controllable_anatomy([])

    def test_labels_for_returns_known_requested_or_codes_in_order(self) -> None:
        label_dict = {"liver": 1, "spleen": 2}
        requested = [["spleen", 0.5], ["unknown", 1.0], ["liver", 0.2]]
        self.assertEqual([2, 1], self.builder.labels_for(requested, label_dict))


class TumorConditionTargetResolverTest(unittest.TestCase):
    """Resolve tumor conditioning slots into MAISI target labels."""

    def test_each_tumor_slot_maps_to_its_maisi_label(self) -> None:
        resolver = TumorConditionTargetResolver()
        expected = {9: 23, 10: 24, 11: 26, 12: 27, 13: 128}
        for slot, label in expected.items():
            conditioning = [-1.0] * 19
            conditioning[slot] = 1.0
            self.assertEqual(label, resolver.resolve(conditioning))

    def test_last_specified_tumor_slot_wins(self) -> None:
        conditioning = [-1.0] * 19
        conditioning[9] = 1.0
        conditioning[12] = 1.0
        self.assertEqual(27, TumorConditionTargetResolver().resolve(conditioning))

    def test_returns_none_when_no_tumor_slot_is_specified(self) -> None:
        self.assertIsNone(TumorConditionTargetResolver().resolve([-1.0] * 19))

    def test_accepts_tensor_conditioning(self) -> None:
        conditioning = torch.full((19,), -1.0)
        conditioning[10] = 1.0
        self.assertEqual(24, TumorConditionTargetResolver().resolve(conditioning))


if __name__ == "__main__":
    unittest.main()
