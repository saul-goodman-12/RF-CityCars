"""Keep generated local pages offline and avoid inline script termination."""
import unittest

from .dashboard import safe_json


class DashboardTest(unittest.TestCase):
    """Escape potentially special script data."""

    def test_escaping(self) -> None:
        raw=safe_json({"key":"</script><b>"})
        self.assertNotIn("<",raw)
        import json
        self.assertEqual(json.loads(raw)["key"],"</script><b>")

