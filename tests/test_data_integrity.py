import json
import pandas as pd


def test_employee_intelligence_preserves_row_count_and_has_no_fabricated_engagement():
    employees = pd.read_csv("data/processed/employees.csv")
    intelligence = pd.read_csv("data/processed/employee_intelligence.csv")

    assert len(employees) == 1470
    assert len(intelligence) == len(employees)
    assert set(intelligence["employee_id"]) == set(employees["EmployeeNumber"])

    for col in (
        "avg_engagement_score",
        "avg_satisfaction_score",
        "avg_work_life_balance_score",
    ):
        assert col in intelligence.columns
        assert intelligence[col].isna().all(), f"Column {col} must remain null (unlinked dataset)"


def test_notebook_15_does_not_merge_unrelated_engagement_data():
    with open("notebooks/15_employee_intelligence.ipynb", "r", encoding="utf-8") as handle:
        nb = json.load(handle)

    code_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in nb.get("cells", [])
        if cell.get("cell_type") == "code"
    )
    assert "engagement_data.csv" not in code_source
    assert "left_on=\"employee_id\", right_on=\"Employee ID\"" not in code_source
