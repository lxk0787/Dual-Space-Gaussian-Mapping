"""CPU-only regression tests for the pinned upstream compatibility patch."""
from types import SimpleNamespace
import unittest
import numpy as np
import daaam.pipeline  # Match the official runner's import order.
from daaam.tracking.services import TrackingService
from daaam.assignment.workers.min_frames_max_size import MinFramesMaxSizeAssignmentWorker


class CompatibilityTest(unittest.TestCase):
    def test_no_qualified_tracks_is_a_noop_not_unpack_error(self):
        worker = MinFramesMaxSizeAssignmentWorker.__new__(MinFramesMaxSizeAssignmentWorker)
        worker.worker_logger = SimpleNamespace(debug=lambda *args: None)
        worker.select_prompt_images_greedy = lambda *args: None
        self.assertIsNone(worker.select_prompt_images([], {}, (480, 640), {}, set(), 0))

    def service(self, rows):
        service = TrackingService.__new__(TrackingService)
        service.tracker = SimpleNamespace(update=lambda *args: rows.copy())
        return service

    def test_nonempty_detections_can_produce_no_confirmed_tracks(self):
        service = self.service(np.array([], dtype=np.float32))
        result = service.update(np.ones((1, 6)), np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(result.shape, (0, 8))
        self.assertEqual(result.dtype, np.float32)

    def test_nonempty_output_id_convention_unchanged(self):
        rows = np.array([[1, 2, 3, 4, 7, .8, 0, 0]], np.float32)
        service = self.service(rows)
        expected = rows.copy(); expected[:, 4] += 1
        np.testing.assert_array_equal(service.update(np.ones((1, 6)), None), expected)

    def test_warmup_does_not_freeze_wrong_image_dimensions(self):
        service = self.service(np.empty((0, 8)))
        bot = SimpleNamespace(_first_frame_processed=True, active_tracks=[1], lost_stracks=[2],
                              removed_stracks=[3], frame_count=4)
        service.tracker.tracker = bot
        service.logger = SimpleNamespace(info=lambda *x: None,
                                         warning=lambda *x: self.fail(str(x)))
        service.warmup()
        self.assertFalse(bot._first_frame_processed)
        self.assertEqual(bot.frame_count, 0)
        self.assertEqual(bot.active_tracks, [])


if __name__ == '__main__':
    unittest.main()
