from types import SimpleNamespace
import unittest
from History.import_legacy_control import FIELDS, scalar_rows


class LegacyEvidence(unittest.TestCase):
    def events(self):
        return {tag: [SimpleNamespace(step=s, value=.012345678, wall_time=100+s)
                      for s in [8001, 8002]] for tag in FIELDS.values()}

    def test_original_precision_and_step_mapping(self):
        rows = scalar_rows(self.events().__getitem__, 8001, 8002)
        self.assertEqual(rows[8002]['loss'], .012345678)
        self.assertEqual(rows[8001]['source_wall_time'], 8101)

    def test_missing_or_duplicate_steps_cannot_fill_health_windows(self):
        for kind in ['missing', 'duplicate', 'nonfinite']:
            with self.subTest(kind=kind):
                events = self.events()
                if kind == 'missing': events['training/loss'].pop()
                if kind == 'duplicate': events['training/loss'].append(events['training/loss'][0])
                if kind == 'nonfinite': events['training/loss'][0].value = float('nan')
                with self.assertRaises(ValueError): scalar_rows(events.__getitem__, 8001, 8002)


if __name__ == '__main__': unittest.main()
