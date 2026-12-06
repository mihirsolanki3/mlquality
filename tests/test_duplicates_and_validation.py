"""Tests for duplicate detection and data type/consistency validation."""

from __future__ import annotations

import unittest

import pandas as pd

from mlquality.data.duplicates import DuplicateDetector, detect_duplicates
from mlquality.data.validation import DataTypeValidator, validate_data_types
from mlquality.utils.exceptions import ConfigurationError


class TestDuplicatesAndValidation(unittest.TestCase):
    def test_duplicate_detection_full_and_subset(self) -> None:
        df = pd.DataFrame(
            {
                "id": [1, 2, 2, 3, 4],
                "name": ["a", "b", "b", "c", "c"],
            }
        )
        full_res = detect_duplicates(df)
        self.assertEqual(full_res.duplicate_count, 1)
        self.assertEqual(full_res.unique_row_count, 4)
        self.assertEqual(full_res.exact_duplicate_groups, 1)

        sub_res = DuplicateDetector(subset=["name"]).detect(df)
        self.assertEqual(sub_res.duplicate_count, 2)

        with self.assertRaises(ConfigurationError):
            DuplicateDetector(keep="invalid")  # type: ignore[arg-type]

    def test_type_and_consistency_validation(self) -> None:
        df = pd.DataFrame(
            {
                "price_str": ["10", "20", "30", "40", "50"],
                "gender": ["Male", "male ", "Female", "female", "Male"],
                "date_str": [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-04",
                    "2025-01-05",
                ],
                "constant_col": [1, 1, 1, 1, 1],
                "mixed": pd.Series([1, "two", 3, "four", 5], dtype=object),
            }
        )
        res = validate_data_types(df)
        issue_types = {issue.issue_type for issue in res.issues}
        self.assertIn("numeric_as_string", issue_types)
        self.assertIn("inconsistent_categories", issue_types)
        self.assertIn("datetime_as_string", issue_types)
        self.assertIn("constant_column", issue_types)
        self.assertIn("mixed_types", issue_types)
        self.assertGreaterEqual(res.columns_requiring_attention, 4)

    def test_expected_schema_validation(self) -> None:
        df = pd.DataFrame({"age": ["25", "30"], "score": [0.9, 0.8]})
        validator = DataTypeValidator(
            expected_schema={"age": "int", "score": "float", "missing_col": "str"}
        )
        res = validator.validate(df)
        self.assertFalse(res.is_valid)
        issue_types = {issue.issue_type for issue in res.issues}
        self.assertIn("schema_dtype_mismatch", issue_types)
        self.assertIn("missing_expected_column", issue_types)


if __name__ == "__main__":
    unittest.main()
