"""The new 140-question run uses a pinned source-row manifest."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from select_mapverse_new_rankings import select


class SelectMapVerseNewRankingsTest(unittest.TestCase):
    def test_selects_only_manifest_ranking_ids(self):
        rows = [
            {"source_row": index,
             "answer_type": "Ranking" if index < 12 else "Single Entity"}
            for index in range(1860)
        ] + [
            {"source_row": index, "answer_type": "Ranking"}
            for index in range(2000, 2140)
        ]
        with patch.object(Path, "read_text", side_effect=(
            json.dumps(rows), json.dumps(list(range(2000, 2140)))
        )):
            selected = select(Path("new_gold.json"), Path("new140_source_rows.json"))
        self.assertEqual([row["source_row"] for row in selected], list(range(2000, 2140)))


if __name__ == "__main__":
    unittest.main()
