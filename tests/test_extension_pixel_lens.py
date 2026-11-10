"""Behavioral checks for the documented Pixel Lens shortcut implementation."""

import copy
import json
import unittest

import torch

from roadleak.extensions import PixelLensShortcut


class PixelLensShortcutTest(unittest.TestCase):
    @staticmethod
    def _with_kernel(kernel, position=(10, 10)):
        """Use an explicit kernel to make the expected image values analytic."""
        shortcut = PixelLensShortcut(num_classes=1, positions=[position])
        config = shortcut.to_config()
        config["kernels"] = [kernel.tolist()]
        return PixelLensShortcut.from_config(config)

    @classmethod
    def _identity_filter(cls, position=(10, 10)):
        kernel = torch.zeros(5, 5)
        kernel[2, 2] = 1
        return cls._with_kernel(kernel, position)

    def test_default_recipe_and_protected_kernel_bank(self):
        shortcut = PixelLensShortcut()
        bank = shortcut.kernels
        self.assertEqual(bank.shape, (10, 5, 5))
        for kernel in bank:
            self.assertEqual((kernel == 1).sum().item(), 1)
            other_weights = kernel[kernel != 1]
            self.assertTrue(((other_weights >= 0) & (other_weights <= 0.1)).all().item())
        self.assertFalse(torch.equal(bank[0], bank[1]))
        saved = shortcut.kernel_for(0)
        bank.zero_()
        self.assertTrue(torch.equal(shortcut.kernel_for(0), saved))

    def test_default_positions_are_fixed_and_nonoverlapping(self):
        shortcut = PixelLensShortcut(seed=7)
        same = PixelLensShortcut(seed=7)
        self.assertEqual(shortcut.positions, same.positions)
        self.assertTrue(torch.equal(shortcut.kernels, same.kernels))
        occupied = torch.zeros(32, 32, dtype=torch.bool)
        for label in range(10):
            top, left = shortcut.position_for(label)
            self.assertGreaterEqual(top, 0)
            self.assertGreaterEqual(left, 0)
            self.assertLessEqual(top + 5, 32)
            self.assertLessEqual(left + 5, 32)
            self.assertFalse(occupied[top:top + 5, left:left + 5].any().item())
            occupied[top:top + 5, left:left + 5] = True
        self.assertEqual(occupied.sum().item(), 250)

    def test_constructor_and_calls_leave_global_random_state_unchanged(self):
        image = torch.full((3, 32, 32), 0.4)
        state = torch.random.get_rng_state().clone()
        shortcut = PixelLensShortcut(seed=13)
        first, first_mask = shortcut(image, 3)
        second, second_mask = shortcut(image, 3)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first_mask, second_mask))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_original_dtype_device_and_outside_region_are_preserved(self):
        image = torch.linspace(0, 1, 3 * 32 * 32, dtype=torch.float64).reshape(3, 32, 32)
        original = image.clone()
        shortcut = PixelLensShortcut(num_classes=1, positions=[(4, 9)])
        patched, mask = shortcut(image, 0)
        expected_mask = torch.zeros(32, 32, dtype=torch.bool)
        expected_mask[4:9, 9:14] = True
        self.assertTrue(torch.equal(image, original))
        self.assertNotEqual(image.data_ptr(), patched.data_ptr())
        self.assertTrue(torch.equal(mask, expected_mask))
        self.assertEqual(mask.sum().item(), 25)
        self.assertTrue(torch.equal(patched[:, ~mask], original[:, ~mask]))
        self.assertEqual(patched.dtype, image.dtype)
        self.assertEqual(patched.device, image.device)
        self.assertEqual(mask.device, image.device)
        self.assertTrue(((patched >= 0) & (patched <= 1)).all().item())

    def test_global_rgb_normalization_has_analytic_result(self):
        # With a center impulse, convolution is identity. One global maximum
        # of 0.8 produces RGB (0.25, 0.5, 1.0), rather than channel-wise ones.
        image = torch.tensor([0.2, 0.4, 0.8], dtype=torch.float64).reshape(3, 1, 1).expand(3, 32, 32).clone()
        patched, mask = self._identity_filter()(image, 0)
        expected = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64).reshape(3, 1).expand(3, 25)
        torch.testing.assert_close(patched[:, mask], expected)
        self.assertTrue(torch.equal(patched[:, ~mask], image[:, ~mask]))

    def test_rgb_channels_are_not_mixed(self):
        image = torch.zeros(3, 32, 32)
        image[0] = 0.2
        patched, mask = self._identity_filter()(image, 0)
        self.assertTrue(torch.equal(patched[0, mask], torch.ones(25)))
        self.assertEqual(torch.count_nonzero(patched[1:]).item(), 0)

    def test_filter_reads_real_context_outside_patch(self):
        # PyTorch cross-correlation with this offset samples the pixel one
        # column to the right. It must still read it when it is outside R.
        kernel = torch.zeros(5, 5)
        kernel[2, 3] = 1
        image = torch.zeros(3, 32, 32)
        image[0, 12, 15] = 1  # Right outside the patch occupying cols 10..14.
        patched, mask = self._with_kernel(kernel)(image, 0)
        self.assertTrue(mask[12, 14].item())
        self.assertFalse(mask[12, 15].item())
        self.assertEqual(patched[0, 12, 14].item(), 1)
        self.assertEqual(patched[0, 12, 15].item(), 1)
        self.assertEqual(torch.count_nonzero(patched[:, mask]).item(), 1)

    def test_global_normalizer_can_depend_on_pixels_outside_patch(self):
        image = torch.full((3, 32, 32), 0.2)
        brighter_context = image.clone()
        image[0, 0, 0] = 1
        brighter_context[0, 0, 0] = 0.4
        shortcut = self._identity_filter()
        first, mask = shortcut(image, 0)
        second, _ = shortcut(brighter_context, 0)
        torch.testing.assert_close(first[:, mask], torch.full((3, 25), 0.2))
        torch.testing.assert_close(second[:, mask], torch.full((3, 25), 0.5))
        self.assertTrue(torch.equal(first[:, ~mask], image[:, ~mask]))
        self.assertTrue(torch.equal(second[:, ~mask], brighter_context[:, ~mask]))

    def test_completely_black_image_is_finite(self):
        image = torch.zeros(3, 32, 32)
        patched, mask = PixelLensShortcut()(image, 4)
        self.assertTrue(torch.isfinite(patched).all().item())
        self.assertTrue(torch.equal(patched, image))
        self.assertEqual(mask.sum().item(), 25)

    def test_json_round_trip_restores_exact_bank_and_outputs(self):
        shortcut = PixelLensShortcut(seed=17)
        serialized = json.loads(json.dumps(shortcut.to_config()))
        restored = PixelLensShortcut.from_config(serialized)
        self.assertEqual(restored.positions, shortcut.positions)
        self.assertTrue(torch.equal(restored.kernels, shortcut.kernels))
        image = torch.linspace(0, 1, 3 * 32 * 32).reshape(3, 32, 32)
        for label in (0, 4, 9):
            first, first_mask = shortcut(image, label)
            second, second_mask = restored(image, label)
            self.assertTrue(torch.equal(first, second))
            self.assertTrue(torch.equal(first_mask, second_mask))

    def test_invalid_geometry_and_parameters_are_rejected(self):
        invalid = [
            {"kernel_size": 0}, {"kernel_size": 4}, {"patch_size": 0},
            {"num_classes": 0}, {"blur_parameter": -0.1},
            {"blur_parameter": float("nan")},
            {"num_classes": 1, "positions": [(28, 0)]},
            {"num_classes": 2, "positions": [(0, 0), (2, 2)]},
            {"num_classes": 2, "positions": [(0, 0)]},
            {"num_classes": 10, "image_size": (5, 5)},
        ]
        for config in invalid:
            with self.subTest(config=config), self.assertRaises((TypeError, ValueError)):
                PixelLensShortcut(**config)

    def test_invalid_labels_and_images_are_rejected(self):
        shortcut = PixelLensShortcut()
        image = torch.zeros(3, 32, 32)
        for label in (-1, 10, True, 1.5, "cat"):
            with self.subTest(label=label), self.assertRaises((TypeError, ValueError)):
                shortcut(image, label)
        invalid_images = [
            torch.zeros(32, 32, 3), torch.zeros(3, 31, 32),
            torch.zeros(3, 32, 32, dtype=torch.uint8),
            torch.full((3, 32, 32), float("nan")),
            torch.full((3, 32, 32), float("inf")),
            torch.full((3, 32, 32), -0.1), torch.full((3, 32, 32), 1.1),
        ]
        for bad_image in invalid_images:
            with self.subTest(shape=bad_image.shape), self.assertRaises((TypeError, ValueError)):
                shortcut(bad_image, 0)

    def test_invalid_saved_config_is_rejected(self):
        base = PixelLensShortcut(num_classes=1).to_config()
        corruptions = []
        wrong_schema = copy.deepcopy(base)
        wrong_schema["schema_version"] = 999
        corruptions.append(wrong_schema)
        wrong_shape = copy.deepcopy(base)
        wrong_shape["kernels"] = [[[1.0]]]
        corruptions.append(wrong_shape)
        multiple_units = copy.deepcopy(base)
        multiple_units["kernels"][0][0][0] = 1.0
        multiple_units["kernels"][0][0][1] = 1.0
        corruptions.append(multiple_units)
        for value in (-0.1, float("nan")):
            bad_kernel = copy.deepcopy(base)
            bad_kernel["kernels"][0][0][0] = value
            corruptions.append(bad_kernel)
        for config in corruptions:
            with self.subTest(config=config), self.assertRaises((TypeError, ValueError)):
                PixelLensShortcut.from_config(config)

    def test_shared_position_uses_same_region_for_every_class(self):
        shortcut = PixelLensShortcut(patch_size=8, position=(24, 24), seed=11)
        image = torch.linspace(0, 1, 3 * 32 * 32).reshape(3, 32, 32)
        expected = torch.zeros(32, 32, dtype=torch.bool)
        expected[24:32, 24:32] = True
        for label in (0, 3, 9):
            with self.subTest(label=label):
                patched, mask = shortcut(image, label)
                self.assertEqual(shortcut.position_for(label), (24, 24))
                self.assertTrue(torch.equal(mask, expected))
                self.assertTrue(torch.equal(patched[:, ~mask], image[:, ~mask]))
        self.assertFalse(torch.equal(shortcut.kernel_for(0), shortcut.kernel_for(3)))

    def test_rectangular_named_positions_have_expected_bounds(self):
        positions = {
            "top_left": (0, 0), "top_right": (0, 11),
            "bottom_left": (9, 0), "bottom_right": (9, 11), "center": (4, 5),
        }
        image = torch.zeros(3, 12, 16)
        for name, (top, left) in positions.items():
            with self.subTest(position=name):
                shortcut = PixelLensShortcut(image_size=(12, 16), patch_size=(3, 5), position=name)
                _, mask = shortcut(image, 4)
                expected = torch.zeros(12, 16, dtype=torch.bool)
                expected[top:top + 3, left:left + 5] = True
                self.assertEqual(shortcut.patch_shape, (3, 5))
                self.assertEqual(shortcut.position_for(4), (top, left))
                self.assertTrue(torch.equal(mask, expected))

    def test_geometry_changes_preserve_kernels_and_common_output_values(self):
        # Position and size must change only which pixels are copied. The
        # convolution and its global normalizer stay fixed for the same image.
        first = PixelLensShortcut(patch_size=(8, 8), position=(10, 10), seed=42)
        second = PixelLensShortcut(patch_size=(5, 7), position=(12, 11), seed=42)
        self.assertTrue(torch.equal(first.kernels, second.kernels))
        image = torch.linspace(0, 1, 3 * 32 * 32, dtype=torch.float64).reshape(3, 32, 32)
        first_output, first_mask = first(image, 3)
        second_output, second_mask = second(image, 3)
        overlap = first_mask & second_mask
        self.assertGreater(overlap.sum().item(), 0)
        self.assertTrue(torch.equal(first_output[:, overlap], second_output[:, overlap]))
        self.assertTrue(torch.equal(first_output[:, ~first_mask], image[:, ~first_mask]))
        self.assertTrue(torch.equal(second_output[:, ~second_mask], image[:, ~second_mask]))

    def test_shared_geometry_json_round_trip_restores_exact_output(self):
        shortcut = PixelLensShortcut(patch_size=(8, 6), position="bottom_right", seed=19)
        config = json.loads(json.dumps(shortcut.to_config()))
        self.assertEqual(config["schema_version"], 2)
        self.assertEqual(config["placement_mode"], "shared")
        self.assertEqual(config["position"], "bottom_right")
        restored = PixelLensShortcut.from_config(config)
        self.assertEqual(restored.patch_shape, (8, 6))
        self.assertEqual(restored.positions, ((24, 26),) * 10)
        self.assertTrue(torch.equal(restored.kernels, shortcut.kernels))
        image = torch.linspace(0, 1, 3 * 32 * 32).reshape(3, 32, 32)
        expected, expected_mask = shortcut(image, 8)
        actual, actual_mask = restored(image, 8)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual_mask, expected_mask))

    def test_saved_shared_geometry_rejects_conflicting_positions_or_mode(self):
        base = PixelLensShortcut(patch_size=8, position=(24, 24)).to_config()
        wrong_positions = copy.deepcopy(base)
        wrong_positions["positions"][0] = [0, 0]
        wrong_mode = copy.deepcopy(base)
        wrong_mode["placement_mode"] = "classwise"
        for config in (wrong_positions, wrong_mode):
            with self.subTest(config=config), self.assertRaises(ValueError):
                PixelLensShortcut.from_config(config)

    def test_legacy_schema_one_restores_original_bank_and_positions(self):
        original = PixelLensShortcut(seed=23)
        current = original.to_config()
        legacy = {key: copy.deepcopy(current[key]) for key in (
            "type", "num_classes", "image_size", "patch_size", "kernel_size",
            "blur_parameter", "seed", "positions", "kernels",
        )}
        legacy["schema_version"] = 1
        legacy["implementation_choices"] = {
            "rgb": "same_spatial_kernel_per_channel_no_mixing",
            "convolution": "pytorch_cross_correlation_stride1_zero_padding",
            "bias": "none",
            "normalization": "whole_filtered_image_global_max_across_rgb_and_space",
            "localization": "filter_whole_image_then_copy_only_class_patch",
            "placement": "seeded_nonoverlapping_grid_unless_positions_supplied",
            "storage": "floating_point_no_uint8_quantization",
        }
        # Saved weights and positions take precedence over regeneration from seed.
        legacy["seed"] = 999
        restored = PixelLensShortcut.from_config(json.loads(json.dumps(legacy)))
        self.assertEqual(restored.positions, original.positions)
        self.assertTrue(torch.equal(restored.kernels, original.kernels))
        image = torch.linspace(0, 1, 3 * 32 * 32).reshape(3, 32, 32)
        expected, expected_mask = original(image, 3)
        actual, actual_mask = restored(image, 3)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual_mask, expected_mask))

    def test_ambiguous_or_invalid_shared_geometry_is_rejected(self):
        invalid = [
            {"num_classes": 1, "position": (0, 0), "positions": [(0, 0)]},
            {"patch_size": 8, "position": (25, 24)},
            {"patch_size": (0, 5), "position": "center"},
            {"patch_size": (3, 5), "position": (-1, 0)},
            {"position": (1.5, 0)}, {"position": "unknown"},
        ]
        for config in invalid:
            with self.subTest(config=config), self.assertRaises((TypeError, ValueError)):
                PixelLensShortcut(**config)

    def test_full_image_shared_patch_is_valid_for_all_classes(self):
        # Shared geometry does not need ten disjoint slots to be available.
        shortcut = PixelLensShortcut(patch_size=(32, 32), position="bottom_right")
        image = torch.full((3, 32, 32), 0.5)
        patched, mask = shortcut(image, 9)
        self.assertEqual(shortcut.position_for(9), (0, 0))
        self.assertTrue(mask.all().item())
        self.assertEqual(mask.sum().item(), 1024)
        self.assertTrue(torch.isfinite(patched).all().item())
        self.assertTrue(((patched >= 0) & (patched <= 1)).all().item())

    def test_classwise_rectangles_keep_nonoverlap_requirement(self):
        shortcut = PixelLensShortcut(num_classes=2, patch_size=(3, 7), positions=[(0, 0), (3, 0)])
        image = torch.zeros(3, 32, 32)
        _, first_mask = shortcut(image, 0)
        _, second_mask = shortcut(image, 1)
        self.assertEqual(first_mask.sum().item(), 21)
        self.assertEqual(second_mask.sum().item(), 21)
        self.assertFalse((first_mask & second_mask).any().item())
        with self.assertRaises(ValueError):
            PixelLensShortcut(num_classes=2, patch_size=(3, 7), positions=[(0, 0), (2, 6)])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is optional")
    def test_cuda_device_is_preserved(self):
        image = torch.full((3, 32, 32), 0.5, device="cuda")
        patched, mask = PixelLensShortcut()(image, 2)
        self.assertEqual(patched.device, image.device)
        self.assertEqual(mask.device, image.device)


if __name__ == "__main__":
    unittest.main()
