import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


class GraphContractTests(unittest.TestCase):
    def test_recommendation_schema_rejects_unknown_algorithm_and_bad_limit(self):
        from app.graph.schemas import RecommendRequest

        with self.assertRaises(ValueError):
            RecommendRequest(user_id=1, algorithm="unknown")
        with self.assertRaises(ValueError):
            RecommendRequest(user_id=1, limit=0)


if __name__ == "__main__":
    unittest.main()
