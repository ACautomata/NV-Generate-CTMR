"""Unit tests for mask morphology, tensor label remapping and tumor removal."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from nvgenerate.mask.augmentation import TensorLabelRemapper, TumorRemover
from nvgenerate.mask.morphology import MaskMorphology


class MaskMorphologyTest(unittest.TestCase):
    """Deterministic CPU behaviour of morphological helpers."""

    def setUp(self) -> None:
        self.morphology = MaskMorphology(device="cpu")

    def noisy_volume(self) -> np.ndarray:
        """Return a 6^3 label volume with an 8-voxel blob and one isolated voxel of label 5."""
        volume = np.zeros((6, 6, 6), dtype=np.int64)
        volume[0:2, 0:2, 0:2] = 5
        volume[5, 5, 5] = 5
        return volume

    def test_index_array_matches_volume_shape_and_coordinate_ranges(self) -> None:
        index_arr = self.morphology.index_array(np.zeros((3, 3, 3), dtype=np.int64))
        self.assertEqual((3, 3, 3, 3), index_arr.shape)
        for axis in range(3):
            self.assertEqual([0, 1, 2], sorted(np.unique(index_arr[..., axis]).tolist()))

    def test_suppress_non_largest_components_removes_smaller_blob(self) -> None:
        volume = self.noisy_volume()
        suppressed, changed = self.morphology.suppress_non_largest_components(volume, [5])
        self.assertEqual(1, changed)
        self.assertEqual(0, suppressed[5, 5, 5])
        self.assertEqual(8, int(np.sum(suppressed == 5)))
        self.assertTrue(np.array_equal(volume[0:2, 0:2, 0:2], suppressed[0:2, 0:2, 0:2]))

    def test_suppress_non_largest_components_keeps_single_component(self) -> None:
        volume = np.zeros((6, 6, 6), dtype=np.int64)
        volume[0:2, 0:2, 0:2] = 5
        suppressed, changed = self.morphology.suppress_non_largest_components(volume, [5])
        self.assertEqual(0, changed)
        self.assertTrue(np.array_equal(volume, suppressed))

    def test_suppress_non_largest_components_uses_default_value(self) -> None:
        volume = self.noisy_volume()
        suppressed, _ = self.morphology.suppress_non_largest_components(volume, [5], default_val=7)
        self.assertEqual(7, suppressed[5, 5, 5])
        self.assertEqual(8, int(np.sum(suppressed == 5)))

    def test_fill_by_closing_fills_an_enclosed_hole(self) -> None:
        volume = np.zeros((7, 7, 7), dtype=np.int64)
        volume[1:6, 1:6, 1:6] = 1
        volume[3, 3, 3] = 0
        filled = self.morphology.fill_by_closing(volume, target_label=1, close_times=1, filter_size=3)
        self.assertEqual(np.bool_, filled.dtype)
        self.assertEqual((7, 7, 7), filled.shape)
        self.assertTrue(bool(filled[3, 3, 3]))
        self.assertEqual(int(np.sum(volume == 1)) + 1, int(np.sum(filled)))

    def test_fill_by_removed_mask_intersects_dilations_with_remove_mask(self) -> None:
        data = np.zeros((5, 5, 5), dtype=np.int64)
        data[2, 2, 2] = 5
        remove_mask = np.zeros((5, 5, 5), dtype=bool)
        remove_mask[0:2, 0:2, 0:2] = True
        result = self.morphology.fill_by_removed_mask(data, target_label=5, remove_mask=remove_mask)
        self.assertEqual(np.bool_, result.dtype)
        self.assertTrue(np.array_equal(remove_mask, result))
        self.assertEqual(8, int(np.sum(result)))

    def test_dilate_grows_single_voxel_and_preserves_shape(self) -> None:
        mask = torch.zeros((5, 5, 5))
        mask[2, 2, 2] = 1
        dilated = self.morphology.dilate(mask, filter_size=3, pad_value=0.0)
        self.assertEqual(mask.shape, dilated.shape)
        self.assertEqual(27.0, float(dilated.sum()))
        self.assertEqual(1.0, float(dilated[2, 1, 1]))

    def test_erode_respects_pad_value_at_the_border(self) -> None:
        mask = torch.ones((5, 5, 5))
        padded = self.morphology.erode(mask, filter_size=3, pad_value=1.0)
        unpadded = self.morphology.erode(mask, filter_size=3, pad_value=0.0)
        self.assertEqual(125.0, float(padded.sum()))
        self.assertEqual(27.0, float(unpadded.sum()))
        self.assertEqual(0.0, float(unpadded[0, 0, 0]))
        self.assertEqual(1.0, float(unpadded[2, 2, 2]))


class TensorLabelRemapperTest(unittest.TestCase):
    """Remap integer labels without mutating the source tensor."""

    def test_remap_returns_a_mapped_copy_and_leaves_input_untouched(self) -> None:
        mask = torch.tensor([[[1, 2], [3, 1]]], dtype=torch.long)
        original = mask.clone()
        remapped = TensorLabelRemapper().remap(mask, {1: 10, 3: 30})
        self.assertTrue(torch.equal(original, mask))
        expected = torch.tensor([[[10, 2], [30, 10]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, remapped))

    def test_remap_selects_voxels_from_the_original_values(self) -> None:
        mask = torch.tensor([[[1, 2]]], dtype=torch.long)
        remapped = TensorLabelRemapper().remap(mask, {1: 2, 2: 3})
        expected = torch.tensor([[[2, 3]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, remapped))


class TumorRemoverTest(unittest.TestCase):
    """Replace tumor labels with organ labels or pseudo labels."""

    def setUp(self) -> None:
        self.remover = TumorRemover(morphology=MaskMorphology(device="cpu"))

    def test_remove_rejects_inputs_that_are_not_volumes(self) -> None:
        with self.assertRaises(ValueError) as context:
            self.remover.remove(torch.zeros((2, 2), dtype=torch.long))
        self.assertIn("input has to be 3D/4D", str(context.exception))

    def test_remove_maps_hollow_organ_tumors_to_their_organs(self) -> None:
        labels = torch.tensor([[[26, 24, 27], [116, 117, 99]]], dtype=torch.long)
        expected = torch.tensor([[[1, 4, 62], [14, 5, 99]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, self.remover.remove(labels)))

    def test_remove_replaces_lesion_labels_with_pseudo_labels(self) -> None:
        labels = torch.tensor([[[23, 1], [128, 0]]], dtype=torch.long)
        pseudo_labels = torch.full((1, 2, 2), 9, dtype=torch.long)
        expected = torch.tensor([[[9, 1], [9, 0]]], dtype=torch.long)
        self.assertTrue(torch.equal(expected, self.remover.remove(labels.clone(), pseudo_labels)))

    def test_majority_vote_fills_tumor_with_dominant_neighbour_organ(self) -> None:
        volume = torch.zeros((1, 5, 5, 5), dtype=torch.long)
        volume[0, 2, 2, 2] = 23
        volume[0, 2, 1, 2] = 30
        volume[0, 2, 3, 2] = 30
        volume[0, 1, 2, 2] = 28
        filled = self.remover.majority_vote(volume == 23, volume, organ_label_lists=(28, 29, 30))
        self.assertEqual(30, filled[0, 2, 2, 2].item())
        self.assertEqual(30, filled[0, 2, 1, 2].item())
        self.assertEqual(28, filled[0, 1, 2, 2].item())

    def test_majority_vote_falls_back_to_volume_mode_when_ring_is_empty(self) -> None:
        volume = torch.zeros((1, 5, 5, 5), dtype=torch.long)
        volume[0, 2, 2, 2] = 23
        volume[0, 0, 0, 0] = 28
        volume[0, 4, 4, 4] = 29
        filled = self.remover.majority_vote(volume == 23, volume, organ_label_lists=(28, 29, 30))
        self.assertEqual(28, filled[0, 2, 2, 2].item())


if __name__ == "__main__":
    unittest.main()
