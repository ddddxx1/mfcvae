import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from datasets_enrc import Fast_GTSRB

# ROI 裁剪功能的自动化测试文件，用来确认数据预处理没有裁错、用错缓存或破坏数据划分。不参与模型训练。

class GTSRBROITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for type_id in Fast_GTSRB.TYPE_IDS:
            folder = self.root / 'train' / f'{type_id:05d}'
            folder.mkdir(parents=True)
            for track in range(2):
                pixels = np.zeros((8, 12, 3), dtype=np.uint8)
                pixels[:] = (0, 200, 0)
                pixels[2:6, 3:9] = (250, 20, 30)
                stem = f'{track:05d}_00000'
                Image.fromarray(pixels).save(folder / f'{stem}.png')
                # CSVs name PPMs, but PNGs must remain the preferred source.
                Image.new('RGB', (12, 8), 'blue').save(folder / f'{stem}.ppm')
            self.write_csv(type_id)

    def write_csv(self, type_id, box=(5, 10, 14, 29), tracks=range(2)):
        path = self.root / 'train' / f'{type_id:05d}' / f'GT-{type_id:05d}.csv'
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream, delimiter=';')
            writer.writerow(('Filename', 'Width', 'Height', 'Roi.X1', 'Roi.Y1',
                             'Roi.X2', 'Roi.Y2', 'ClassId'))
            for track in tracks:
                writer.writerow((f'{track:05d}_00000.ppm', 20, 40, *box, type_id))

    def dataset(self, **kwargs):
        return Fast_GTSRB(root=self.root, train_frac=0.5, seed=7, **kwargs)

    def test_scaled_crop_pixels_cache_and_track_split(self):
        full = self.dataset()
        cropped = self.dataset(ROI=True)
        cropped_test = self.dataset(ROI=True, train=False)
        expected = torch.tensor([250, 20, 30], dtype=torch.float32) / 255
        self.assertEqual(cropped.data.shape, (4, 3, 32, 32))
        torch.testing.assert_close(cropped.data, expected[None, :, None, None].expand_as(cropped.data))
        self.assertFalse(torch.equal(full.data, cropped.data))
        torch.testing.assert_close(full.labels, cropped.labels)
        self.assertEqual(full.groups, cropped.groups)
        self.assertFalse(set(cropped.groups) & set(cropped_test.groups))
        self.assertEqual(len(set(cropped.groups + cropped_test.groups)), 8)
        self.assertTrue((self.root / 'gtsrb_cache_rgb32_v1.pt').exists())
        self.assertEqual(len(list(self.root.glob('*roi_v1_*.pt'))), 1)
        torch.testing.assert_close(cropped.data, self.dataset(ROI=True).data)

    def test_roi_cache_changes_when_annotations_change(self):
        cropped = self.dataset(ROI=True)
        self.write_csv(4, box=(0, 0, 19, 39))
        updated = self.dataset(ROI=True)
        self.assertFalse(torch.equal(cropped.data, updated.data))
        self.assertEqual(len(list(self.root.glob('*roi_v1_*.pt'))), 2)

    def test_false_needs_no_annotations_and_does_not_use_roi_cache(self):
        self.dataset(ROI=True)
        for path in self.root.rglob('*.csv'):
            path.unlink()
        uncropped = self.dataset(ROI=False)
        self.assertEqual(len(uncropped), 4)
        with self.assertRaisesRegex(FileNotFoundError, 'ROI=True requires'):
            self.dataset(ROI=True)

    def test_missing_image_annotation_is_an_error(self):
        self.write_csv(4, tracks=(0,))
        with self.assertRaisesRegex(ValueError, 'Missing ROI annotation for image'):
            self.dataset(ROI=True)

    def test_invalid_coordinates_are_an_error(self):
        self.write_csv(4, box=(5, 10, 20, 29))
        with self.assertRaisesRegex(ValueError, 'Out-of-bounds ROI'):
            self.dataset(ROI=True)

    def test_rounding_is_outward_and_full_image_box_is_preserved(self):
        self.assertEqual(Fast_GTSRB._scaled_roi_box((20, 40, 5, 10, 14, 29), (12, 8)),
                         (3, 2, 9, 6))
        self.assertEqual(Fast_GTSRB._scaled_roi_box((39, 40, 5, 6, 34, 35), (32, 32)),
                         (4, 4, 29, 29))
        self.assertEqual(Fast_GTSRB._scaled_roi_box((20, 40, 0, 0, 19, 39), (12, 8)),
                         (0, 0, 12, 8))


if __name__ == '__main__':
    unittest.main()
