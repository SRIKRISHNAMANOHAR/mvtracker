import unittest

import torch

from demo import _reverse_loaded_sequence


class ReverseLoadedSequenceTests(unittest.TestCase):
    def test_load_order_reverses_frames_and_keeps_associated_data_aligned(self):
        frame_ids = torch.arange(4, dtype=torch.float32)
        rgbs = frame_ids[None, :, None, None, None].expand(1, 4, 3, 2, 2).clone()
        depths = (frame_ids * 10)[None, :, None, None, None].expand(1, 4, 1, 2, 2).clone()
        intrs = torch.eye(3)[None, None].repeat(1, 4, 1, 1)
        intrs[0, :, 0, 0] = frame_ids + 1
        extrs = torch.zeros((1, 4, 3, 4))
        extrs[0, :, :, :3] = torch.eye(3)
        extrs[0, :, 0, 3] = frame_ids + 10
        query_points = torch.tensor([[0.0, 1.0, 2.0, 3.0], [3.0, 4.0, 5.0, 6.0]])

        reversed_data = _reverse_loaded_sequence(rgbs, depths, intrs, extrs, query_points)

        torch.testing.assert_close(reversed_data[0][0, :, 0, 0, 0], torch.tensor([3.0, 2.0, 1.0, 0.0]))
        torch.testing.assert_close(reversed_data[1][0, :, 0, 0, 0], torch.tensor([30.0, 20.0, 10.0, 0.0]))
        torch.testing.assert_close(reversed_data[2][0, :, 0, 0], torch.tensor([4.0, 3.0, 2.0, 1.0]))
        torch.testing.assert_close(reversed_data[3][0, :, 0, 3], torch.tensor([13.0, 12.0, 11.0, 10.0]))
        torch.testing.assert_close(reversed_data[4][:, 0], torch.tensor([3.0, 0.0]))
        torch.testing.assert_close(reversed_data[4][:, 1:], query_points[:, 1:])

    def test_reversing_frame_associations_twice_restores_original_order(self):
        frame_ids = torch.arange(3, dtype=torch.float32)
        rgbs = frame_ids[None, :, None, None, None].expand(1, 3, 3, 1, 1).clone()
        depths = frame_ids[None, :, None, None, None].clone()
        intrs = torch.eye(3)[None, None].repeat(1, 3, 1, 1)
        extrs = torch.zeros((1, 3, 3, 4))
        extrs[0, :, :, :3] = torch.eye(3)
        queries = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

        once = _reverse_loaded_sequence(rgbs, depths, intrs, extrs, queries)
        twice = _reverse_loaded_sequence(*once)

        for original, restored in zip((rgbs, depths, intrs, extrs, queries), twice):
            torch.testing.assert_close(restored, original)

    def test_mismatched_frame_counts_are_rejected(self):
        rgbs = torch.zeros((1, 3, 3, 1, 1))
        depths = torch.zeros((1, 2, 1, 1, 1))
        intrs = torch.zeros((1, 3, 3, 3))
        extrs = torch.zeros((1, 3, 3, 4))
        queries = torch.zeros((1, 4))

        with self.assertRaisesRegex(ValueError, "depths"):
            _reverse_loaded_sequence(rgbs, depths, intrs, extrs, queries)

    def test_non_integer_query_frame_indices_are_rejected(self):
        rgbs = torch.zeros((1, 3, 3, 1, 1))
        depths = torch.zeros((1, 3, 1, 1, 1))
        intrs = torch.eye(3)[None, None].repeat(1, 3, 1, 1)
        extrs = torch.zeros((1, 3, 3, 4))
        extrs[0, :, :, :3] = torch.eye(3)
        queries = torch.tensor([[1.5, 2.0, 3.0, 4.0]])

        with self.assertRaisesRegex(ValueError, "must be integers"):
            _reverse_loaded_sequence(rgbs, depths, intrs, extrs, queries)


if __name__ == "__main__":
    unittest.main()
