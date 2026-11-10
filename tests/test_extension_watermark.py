"""Run from the repository root: python -m unittest discover -s tests -v."""

import unittest

import torch

from roadleak.extensions import WatermarkShortcut


class WatermarkShortcutTest(unittest.TestCase):
    def test_default_cifar_region_and_original_preservation(self):
        image = torch.linspace(0, 1, 3 * 32 * 32).reshape(3, 32, 32)
        original = image.clone()
        patched, mask = WatermarkShortcut()(image)
        self.assertTrue(torch.equal(image, original))
        self.assertNotEqual(image.data_ptr(), patched.data_ptr())
        self.assertEqual(mask.shape, (32, 32))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.sum().item(), 64)
        self.assertTrue(mask[24:32, 24:32].all().item())
        self.assertTrue(torch.equal(patched[:, ~mask], image[:, ~mask]))

    def test_rgb_and_partial_blend(self):
        image = torch.full((3, 32, 32), 0.2, dtype=torch.float64)
        patched, mask = WatermarkShortcut(color=(255, 0, 128), alpha=0.25, size=(2, 3), position=(4, 5))(image)
        expected = torch.tensor([0.4, 0.15, 0.15 + 0.25 * 128 / 255], dtype=torch.float64)
        torch.testing.assert_close(patched[:, 4, 5], expected)
        self.assertEqual(mask.sum().item(), 6)
        self.assertTrue(mask[4:6, 5:8].all().item())
        self.assertEqual(patched.dtype, image.dtype)
        self.assertEqual(patched.device, image.device)

    def test_alpha_zero_keeps_image_and_configured_region(self):
        image = torch.rand(3, 32, 32)
        patched, mask = WatermarkShortcut(alpha=0)(image)
        self.assertTrue(torch.equal(patched, image))
        self.assertEqual(mask.sum().item(), 64)

    def test_alpha_one_is_rgb_template(self):
        image = torch.rand(3, 32, 32)
        patched, mask = WatermarkShortcut(color=(0, 255, 0), alpha=1)(image)
        self.assertTrue(torch.equal(patched[0, mask], torch.zeros(64)))
        self.assertTrue(torch.equal(patched[1, mask], torch.ones(64)))
        self.assertTrue(torch.equal(patched[2, mask], torch.zeros(64)))

    def test_named_positions_and_rectangular_images(self):
        image = torch.zeros(3, 12, 16)
        positions = {"top_left": (0, 0), "top_right": (0, 11), "bottom_left": (9, 0), "bottom_right": (9, 11), "center": (4, 5)}
        for position, (top, left) in positions.items():
            with self.subTest(position=position):
                _, mask = WatermarkShortcut(size=(3, 5), position=position)(image)
                expected = torch.zeros(12, 16, dtype=torch.bool)
                expected[top:top + 3, left:left + 5] = True
                self.assertTrue(torch.equal(mask, expected))

    def test_exact_boundary_and_full_image(self):
        image = torch.zeros(3, 32, 32)
        _, mask = WatermarkShortcut(size=8, position=(24, 24))(image)
        self.assertEqual(mask.sum().item(), 64)
        _, mask = WatermarkShortcut(size=32)(image)
        self.assertTrue(mask.all().item())

    def test_determinism_and_no_random_state_consumption(self):
        image = torch.rand(3, 32, 32)
        shortcut = WatermarkShortcut()
        state = torch.random.get_rng_state().clone()
        first, _ = shortcut(image)
        second, _ = shortcut(image)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_gradient_preserved(self):
        image = torch.full((3, 32, 32), 0.5, requires_grad=True)
        patched, mask = WatermarkShortcut(alpha=0.25)(image)
        patched.sum().backward()
        self.assertTrue(torch.equal(image.grad[:, ~mask], torch.ones_like(image.grad[:, ~mask])))
        self.assertTrue(torch.equal(image.grad[:, mask], torch.full_like(image.grad[:, mask], 0.75)))

    def test_invalid_configurations(self):
        invalid = [
            {"color": (256, 0, 0)}, {"color": (-1, 0, 0)}, {"color": (1.5, 0, 0)},
            {"color": (0, 0)}, {"color": (True, 0, 0)},
            {"alpha": -0.1}, {"alpha": 1.1}, {"alpha": float("nan")}, {"alpha": float("inf")},
            {"size": 0}, {"size": (1, 0)}, {"size": 2.5}, {"size": True},
            {"position": (-1, 0)}, {"position": (0.5, 0)}, {"position": "unknown"},
        ]
        for config in invalid:
            with self.subTest(config=config), self.assertRaises(ValueError):
                WatermarkShortcut(**config)

    def test_patch_out_of_bounds_is_rejected_not_clipped(self):
        image = torch.zeros(3, 32, 32)
        for shortcut in (WatermarkShortcut(size=33), WatermarkShortcut(position=(25, 24))):
            with self.subTest(shortcut=shortcut), self.assertRaises(ValueError):
                shortcut(image)

    def test_invalid_images(self):
        invalid = [torch.zeros(32, 32, 3), torch.zeros(1, 32, 32), torch.zeros(3, 0, 32),
                   torch.zeros(2, 3, 32, 32), torch.full((3, 32, 32), -0.01),
                   torch.full((3, 32, 32), 1.01), torch.full((3, 32, 32), float("nan"))]
        for image in invalid:
            with self.subTest(shape=image.shape), self.assertRaises(ValueError):
                WatermarkShortcut()(image)
        with self.assertRaises(TypeError):
            WatermarkShortcut()(torch.zeros(3, 32, 32, dtype=torch.uint8))
        with self.assertRaises(TypeError):
            WatermarkShortcut()([0, 1, 2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is optional")
    def test_cuda_device_preserved(self):
        image = torch.zeros(3, 32, 32, device="cuda")
        patched, mask = WatermarkShortcut()(image)
        self.assertEqual(patched.device, image.device)
        self.assertEqual(mask.device, image.device)


if __name__ == "__main__":
    unittest.main()
