import os
from typing import Optional
import pandas as pd
import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Department, Employee, EmployeeAttritionScore
from app.ml.model_loader import load_metadata
from app.ml.predictor import predict_attrition_probability, get_risk_bucket
from app.repositories import audit_repo, employee_repo
from app.repositories._common import employee_scope_clause
from app.security.auth import Principal
from app.security.rbac import Permission, require_employee_access, require_permission
from app.utils.prediction_logger import log_prediction

INTELLIGENCE_PATH = os.path.join("data", "processed", "employee_intelligence.csv")


def predict_single_employee_db(
    db: Session,
    principal: Principal,
    employee_data: dict,
) -> dict:
    """Predict attrition and log audit record via audit_repo (no CSV fallback)."""
    require_permission(principal, Permission.ATTRITION_PREDICT)
    prob = predict_attrition_probability(employee_data)
    risk = get_risk_bucket(prob)
    metadata = load_metadata() or {}
    model_version = str(metadata.get("version", "unknown"))
    raw_emp_id = employee_data.get("EmployeeNumber", employee_data.get("employee_id"))
    emp_id: Optional[int] = int(raw_emp_id) if raw_emp_id is not None else None
    if emp_id is not None:
        # Only link FK if employee exists in DB; otherwise store null FK without fabricating records
        exists = db.scalars(select(Employee.employee_id).where(Employee.employee_id == emp_id)).first()
        if exists is None:
            emp_id = None
    audit_repo.record_prediction(
        db=db,
        principal=principal,
        model_version=model_version,
        probability=prob,
        risk_level=risk,
        employee_id=emp_id,
    )
    db.commit()
    return {
        "attrition_probability": prob,
        "risk_bucket": risk,
    }


def get_overall_attrition_summary_db(db: Session, principal: Principal) -> dict:
    """Return overall attrition summary from employee_repo (hr_admin only)."""
    return employee_repo.get_attrition_summary(db, principal)


def get_attrition_by_department_db(db: Session, principal: Principal) -> list:
    """Return department-level attrition statistics (hr_admin only, no CSV fallback)."""
    require_permission(principal, Permission.ATTRITION_PREDICT)
    rows = db.execute(
        select(
            Department.name,
            EmployeeAttritionScore.risk_bucket,
            EmployeeAttritionScore.attrition_probability,
        )
        .join(Employee, Employee.department_id == Department.id)
        .join(EmployeeAttritionScore, EmployeeAttritionScore.employee_id == Employee.employee_id)
    ).all()

    by_dept: dict = {}
    for dept_name, risk_bucket, prob in rows:
        entry = by_dept.setdefault(
            dept_name,
            {"department": dept_name, "probs": [], "risk_distribution": {}},
        )
        entry["probs"].append(float(prob))
        entry["risk_distribution"][risk_bucket] = entry["risk_distribution"].get(risk_bucket, 0) + 1

    result = []
    for dept_name in sorted(by_dept.keys()):
        entry = by_dept[dept_name]
        probs = entry["probs"]
        result.append(
            {
                "department": dept_name,
                "average_probability": sum(probs) / len(probs) if probs else 0.0,
                "total_employees": len(probs),
                "risk_distribution": entry["risk_distribution"],
            }
        )
    return result


def get_employee_intelligence_db(
    db: Session,
    employee_id: int,
    principal: Principal,
) -> Optional[dict]:
    """Return RBAC-scoped employee profile from repositories (no engagement fabrication)."""
    require_permission(principal, Permission.EMPLOYEE_READ)
    require_employee_access(principal, employee_id)

    emp = employee_repo.get_employee_by_id(db, employee_id, principal)
    if emp is None:
        return None

    from app.repositories import course_repo, skill_repo

    attr_score = None
    if principal.role == "hr_admin":
        score_obj = employee_repo.get_employee_attrition_score(db, employee_id, principal)
        attr_score = score_obj

    gaps = skill_repo.get_employee_skill_gaps(db, employee_id, principal)
    recs = course_repo.get_employee_recommendations(db, employee_id, principal)

    return {
        "employee_id": emp.employee_id,
        "JobRole": emp.job_role,
        "Department": emp.department.name if emp.department else None,
        "attrition_probability": float(attr_score.attrition_probability) if attr_score else None,
        "risk_bucket": attr_score.risk_bucket if attr_score else None,
        "avg_engagement_score": None,
        "avg_satisfaction_score": None,
        "avg_work_life_balance_score": None,
        "total_skill_gap_count": len(gaps),
        "skill_gap_list": ", ".join(g.skill.name for g in gaps),
        "top_course_recommendation": recs[0].course.course_title if recs and recs[0].course else None,
    }

def predict_single_employee(employee_data: dict) -> dict:
    """
    Computes attrition prediction and risk level for a single employee record.
    """
    prob = predict_attrition_probability(employee_data)
    risk = get_risk_bucket(prob)
    metadata = load_metadata() or {}
    model_version = str(metadata.get("version", "unknown"))
    employee_id = employee_data.get("EmployeeNumber", employee_data.get("employee_id"))
    log_prediction(
        employee_id=employee_id,
        model_version=model_version,
        probability=prob,
        risk_level=risk,
    )
    return {
        "attrition_probability": prob,
        "risk_bucket": risk
    }

def get_overall_attrition_summary() -> dict:
    """
    Returns overall statistics on attrition risk across the workforce.
    """
    if not os.path.exists(INTELLIGENCE_PATH):
        return {"average_probability": 0.0, "risk_counts": {}}
    
    df = pd.read_csv(INTELLIGENCE_PATH)
    avg_prob = float(df["attrition_probability"].mean())
    risk_counts = df["risk_bucket"].value_counts().to_dict()
    
    return {
        "average_probability": avg_prob,
        "risk_counts": risk_counts,
        "total_employees": int(df.shape[0])
    }

def get_attrition_by_department() -> list:
    """
    Returns attrition statistics aggregated by department.
    """
    if not os.path.exists(INTELLIGENCE_PATH):
        return []
    
    df = pd.read_csv(INTELLIGENCE_PATH)
    
    dept_stats = df.groupby("Department").agg(
        avg_probability=("attrition_probability", "mean"),
        total_employees=("employee_id", "count")
    ).reset_index()
    
    result = []
    for idx, row in dept_stats.iterrows():
        dept_name = row["Department"]
        df_dept = df[df["Department"] == dept_name]
        risk_dist = df_dept["risk_bucket"].value_counts().to_dict()
        
        result.append({
            "department": dept_name,
            "average_probability": float(row["avg_probability"]),
            "total_employees": int(row["total_employees"]),
            "risk_distribution": risk_dist
        })
        
    return result

def get_employee_intelligence(employee_id: int) -> dict:
    """
    Retrieves the master analytical record for a single employee.
    """
    if not os.path.exists(INTELLIGENCE_PATH):
        return None
        
    df = pd.read_csv(INTELLIGENCE_PATH)
    df_emp = df[df["employee_id"] == employee_id]
    
    if df_emp.empty:
        return None
        
    # Return as dict, converting NaN to None for JSON serializability
    record = df_emp.iloc[0].to_dict()
    for k, v in record.items():
        if pd.isna(v):
            record[k] = None
        elif isinstance(v, (np.integer, np.floating)):
            record[k] = v.item()
            
    return record
