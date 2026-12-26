"""Unit tests for label remapping, organ filtering and label mapping files."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from nvgenerate.mask.labels import LabelMappingFile, LabelRemapper, MapLabelValue, OrganLabelFilterer


class MapLabelValueTest(unittest.TestCase):
    """Validate the underlying MONAI-style label mapper."""

    def test_rejects_mismatched_orig_and_target_lengths(self) -> None:
        with self.assertRaises(ValueError):
            MapLabelValue(orig_labels=[1, 2], target_labels=[3])


class LabelRemapperTest(unittest.TestCase):
    """Remap batched label volumes using (original, target) pairs."""

    def test_replaces_each_source_label_and_keeps_other_values(self) -> None:
        mask = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.long)
        remapped = LabelRemapper([(1, 10), (2, 20)]).remap(mask)
        expected = torch.tensor([[[0, 10], [20, 3]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, remapped))

    def test_matching_uses_original_values_without_cascading(self) -> None:
        mask = torch.tensor([[[1, 2]]], dtype=torch.long)
        remapped = LabelRemapper([(1, 2), (2, 3)]).remap(mask)
        expected = torch.tensor([[[2, 3]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, remapped))

    def test_preserves_batch_channel_shape_and_dtype(self) -> None:
        mask = torch.zeros((1, 1, 2, 2, 2), dtype=torch.long)
        mask[0, 0, 0, 0, 0] = 5
        remapped = LabelRemapper([(5, 7)]).remap(mask)
        self.assertEqual(mask.shape, remapped.shape)
        self.assertEqual(torch.long, remapped.dtype)
        self.assertEqual(7, remapped[0, 0, 0, 0, 0].item())
        self.assertEqual(0, remapped[0, 0, 1, 1, 1].item())

    def test_empty_pairs_returns_an_equivalent_tensor(self) -> None:
        mask = torch.tensor([[[1, 2], [3, 4]]], dtype=torch.long)
        remapped = LabelRemapper([]).remap(mask)
        self.assertTrue(torch.equal(mask, remapped))


class OrganLabelFiltererTest(unittest.TestCase):
    """Keep only requested anatomy labels and fold them into 1..N ids."""

    def test_keeps_requested_labels_folded_into_one_based_ids(self) -> None:
        combine_label = torch.tensor([[[0, 5, 2, 1]]], dtype=torch.long)
        filtered = OrganLabelFilterer().filter(combine_label, [2, 5])
        expected = torch.tensor([[[0, 2, 1, 0]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, filtered))

    def test_assignment_follows_the_anatomy_list_order(self) -> None:
        combine_label = torch.tensor([[[14, 5, 1]]], dtype=torch.long)
        filtered = OrganLabelFilterer().filter(combine_label, [14, 5])
        expected = torch.tensor([[[1, 2, 0]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, filtered))

    def test_empty_anatomy_list_zeroes_every_label(self) -> None:
        combine_label = torch.tensor([[[0, 1, 2, 5]]], dtype=torch.long)
        filtered = OrganLabelFilterer().filter(combine_label, [])
        self.assertTrue(torch.equal(torch.zeros_like(combine_label), filtered))


class LabelMappingFileTest(unittest.TestCase):
    """Read a MAISI label-remap JSON file and build a remapper from it."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "label_mapping.json"
        payload = {"liver tumor": [26, 1], "pancreas tumor": [24.0, 4.0], "lung tumor": [23, 7]}
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_load_pairs_reads_integers_in_file_order(self) -> None:
        self.assertEqual([(26, 1), (24, 4), (23, 7)], LabelMappingFile(self.path).load_pairs())

    def test_build_remapper_applies_the_file_mapping(self) -> None:
        mask = torch.tensor([[[26, 24, 23, 99]]], dtype=torch.long)
        remapped = LabelMappingFile(self.path).build_remapper().remap(mask)
        expected = torch.tensor([[[1, 4, 7, 99]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, remapped))

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            LabelMappingFile(self.path.with_name("does_not_exist.json")).load_pairs()


if __name__ == "__main__":
    unittest.main()
