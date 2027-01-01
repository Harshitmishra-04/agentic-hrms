"""SQLAlchemy 2.x ORM models for Agentic HRMS (13 tables).

PostgreSQL and SQLite compatible. Critically:
  - `employees` contains NO engagement columns and NO FK to survey tables.
  - `survey_engagement_records` and `survey_performance_records` represent an
    independent cohort (2,843 rows) with zero relationship to `employees`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Department(Base):
    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    employees: Mapped[List["Employee"]] = relationship(back_populates="department")


class Role(Base):
    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    role_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    onet_soc_code: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    role_title: Mapped[str] = mapped_column(String(255), nullable=False)
    role_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    employees: Mapped[List["Employee"]] = relationship(back_populates="role_ref")
    role_skills: Mapped[List["RoleSkill"]] = relationship(
        back_populates="role", cascade="all, delete-orphan"
    )


class Skill(Base):
    __tablename__ = "skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    onet_family: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    role_skills: Mapped[List["RoleSkill"]] = relationship(back_populates="skill")
    employee_skills: Mapped[List["EmployeeSkill"]] = relationship(back_populates="skill")
    employee_skill_gaps: Mapped[List["EmployeeSkillGap"]] = relationship(back_populates="skill")


class Employee(Base):
    __tablename__ = "employees"

    # Preserves original EmployeeNumber identifier
    employee_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    department_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("departments.id", ondelete="RESTRICT"), index=True, nullable=False
    )
    job_role: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    onet_soc_code: Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("roles.onet_soc_code", ondelete="SET NULL"), index=True, nullable=True
    )

    age: Mapped[int] = mapped_column(Integer, nullable=False)
    attrition: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    business_travel: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    daily_rate: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    distance_from_home: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    education: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    education_field: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    environment_satisfaction: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    gender: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    hourly_rate: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    job_involvement: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    job_level: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    job_satisfaction: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    marital_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    monthly_income: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    monthly_rate: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    num_companies_worked: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    over_time: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    percent_salary_hike: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    performance_rating: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    relationship_satisfaction: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    stock_option_level: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_working_years: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    training_times_last_year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    work_life_balance: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    years_at_company: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    years_in_current_role: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    years_since_last_promotion: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    years_with_curr_manager: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    __table_args__ = (
        CheckConstraint("age >= 18 AND age <= 100", name="age_range"),
    )

    department: Mapped["Department"] = relationship(back_populates="employees")
    role_ref: Mapped[Optional["Role"]] = relationship(back_populates="employees")
    attrition_score: Mapped[Optional["EmployeeAttritionScore"]] = relationship(
        back_populates="employee", uselist=False, cascade="all, delete-orphan"
    )
    skills: Mapped[List["EmployeeSkill"]] = relationship(
        back_populates="employee", cascade="all, delete-orphan"
    )
    skill_gaps: Mapped[List["EmployeeSkillGap"]] = relationship(
        back_populates="employee", cascade="all, delete-orphan"
    )
    recommendations: Mapped[List["CourseRecommendation"]] = relationship(
        back_populates="employee", cascade="all, delete-orphan"
    )
    prediction_logs: Mapped[List["PredictionLog"]] = relationship(back_populates="employee")


class EmployeeAttritionScore(Base):
    __tablename__ = "employee_attrition_scores"

    employee_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("employees.employee_id", ondelete="CASCADE"), primary_key=True
    )
    attrition_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_bucket: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        CheckConstraint(
            "attrition_probability >= 0.0 AND attrition_probability <= 1.0",
            name="probability_range",
        ),
        CheckConstraint(
            "risk_bucket IN ('Low', 'Medium', 'High')",
            name="valid_risk_bucket",
        ),
    )

    employee: Mapped["Employee"] = relationship(back_populates="attrition_score")


class RoleSkill(Base):
    __tablename__ = "role_skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    onet_soc_code: Mapped[str] = mapped_column(
        String(32), ForeignKey("roles.onet_soc_code", ondelete="CASCADE"), index=True, nullable=False
    )
    skill_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("skills.id", ondelete="CASCADE"), index=True, nullable=False
    )
    relevance_score: Mapped[float] = mapped_column(Float, nullable=False)
    skill_type: Mapped[str] = mapped_column(String(64), nullable=False)

    __table_args__ = (
        UniqueConstraint("onet_soc_code", "skill_id", name="uq_role_skills_role_skill"),
        CheckConstraint("relevance_score >= 0.0", name="non_negative_relevance"),
    )

    role: Mapped["Role"] = relationship(back_populates="role_skills")
    skill: Mapped["Skill"] = relationship(back_populates="role_skills")


class EmployeeSkill(Base):
    __tablename__ = "employee_skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("employees.employee_id", ondelete="CASCADE"), index=True, nullable=False
    )
    skill_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("skills.id", ondelete="CASCADE"), index=True, nullable=False
    )
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("employee_id", "skill_id", name="uq_employee_skills_emp_skill"),
    )

    employee: Mapped["Employee"] = relationship(back_populates="skills")
    skill: Mapped["Skill"] = relationship(back_populates="employee_skills")


class EmployeeSkillGap(Base):
    __tablename__ = "employee_skill_gaps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("employees.employee_id", ondelete="CASCADE"), index=True, nullable=False
    )
    skill_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("skills.id", ondelete="CASCADE"), index=True, nullable=False
    )
    onet_soc_code: Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("roles.onet_soc_code", ondelete="SET NULL"), index=True, nullable=True
    )
    importance_score: Mapped[float] = mapped_column(Float, nullable=False)

    __table_args__ = (
        UniqueConstraint("employee_id", "skill_id", name="uq_employee_skill_gaps_emp_skill"),
        CheckConstraint("importance_score >= 0.0", name="non_negative_importance"),
    )

    employee: Mapped["Employee"] = relationship(back_populates="skill_gaps")
    skill: Mapped["Skill"] = relationship(back_populates="employee_skill_gaps")


class Course(Base):
    __tablename__ = "courses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_title: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    target_skill: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    difficulty: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_days: Mapped[int] = mapped_column(Integer, nullable=False)

    __table_args__ = (
        CheckConstraint("duration_days > 0", name="positive_duration"),
    )

    recommendations: Mapped[List["CourseRecommendation"]] = relationship(back_populates="course")


class CourseRecommendation(Base):
    __tablename__ = "course_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("employees.employee_id", ondelete="CASCADE"), index=True, nullable=False
    )
    course_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("courses.id", ondelete="CASCADE"), index=True, nullable=False
    )
    target_skill: Mapped[str] = mapped_column(String(255), nullable=False)
    cosine_score: Mapped[float] = mapped_column(Float, nullable=False)
    importance_score: Mapped[float] = mapped_column(Float, nullable=False)
    weighted_score: Mapped[float] = mapped_column(Float, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    engine_version: Mapped[str] = mapped_column(String(32), nullable=False)

    __table_args__ = (
        UniqueConstraint("employee_id", "rank", name="uq_course_recs_emp_rank"),
        CheckConstraint("rank >= 1", name="positive_rank"),
        CheckConstraint("cosine_score >= -1.0 AND cosine_score <= 1.0", name="cosine_range"),
    )

    employee: Mapped["Employee"] = relationship(back_populates="recommendations")
    course: Mapped["Course"] = relationship(back_populates="recommendations")


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True, nullable=False
    )
    employee_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("employees.employee_id", ondelete="SET NULL"), index=True, nullable=True
    )
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False)
    requested_by_user: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    __table_args__ = (
        CheckConstraint("probability >= 0.0 AND probability <= 1.0", name="probability_range"),
        CheckConstraint("risk_level IN ('Low', 'Medium', 'High')", name="valid_risk_level"),
    )

    employee: Mapped[Optional["Employee"]] = relationship(back_populates="prediction_logs")


class SurveyEngagementRecord(Base):
    """Independent survey cohort (NO foreign key to `employees`)."""

    __tablename__ = "survey_engagement_records"

    survey_employee_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    survey_date: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    engagement_score: Mapped[float] = mapped_column(Float, nullable=False)
    satisfaction_score: Mapped[float] = mapped_column(Float, nullable=False)
    work_life_balance_score: Mapped[float] = mapped_column(Float, nullable=False)

    performance_record: Mapped[Optional["SurveyPerformanceRecord"]] = relationship(
        back_populates="engagement_record", uselist=False, cascade="all, delete-orphan"
    )


class SurveyPerformanceRecord(Base):
    """Independent survey cohort performance/training record (NO FK to `employees`)."""

    __tablename__ = "survey_performance_records"

    survey_employee_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("survey_engagement_records.survey_employee_id", ondelete="CASCADE"),
        primary_key=True,
    )
    performance_score: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    current_employee_rating: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    training_date: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    training_program_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    training_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    training_outcome: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    training_duration_days: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    training_cost: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    engagement_record: Mapped["SurveyEngagementRecord"] = relationship(
        back_populates="performance_record"
    )


class User(Base):
    """Database-backed HRMS user identity (Phase 4A schema only)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(255), unique=True, index=True, nullable=True)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    role: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    employee_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("employees.employee_id", ondelete="SET NULL"),
        unique=True,
        index=True,
        nullable=True,
    )
    department: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=false(), nullable=False
    )
    must_change_password: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=false(), nullable=False
    )
    token_version: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint(
            "role IN ('hr_admin', 'manager', 'employee')",
            name="valid_user_role",
        ),
        CheckConstraint(
            "token_version >= 0",
            name="non_negative_token_version",
        ),
    )

    manager_assignments: Mapped[List["ManagerEmployeeAssignment"]] = relationship(
        back_populates="manager_user", cascade="all, delete-orphan"
    )
    account_tokens: Mapped[List["AccountToken"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class ManagerEmployeeAssignment(Base):
    """Explicit manager-to-employee visibility scope assignments."""

    __tablename__ = "manager_employee_assignments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    manager_user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    employee_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("employees.employee_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "manager_user_id",
            "employee_id",
            name="uq_manager_emp_assignment_pair",
        ),
    )

    manager_user: Mapped["User"] = relationship(back_populates="manager_assignments")


class AccountToken(Base):
    """Hashed single-use invite and password-reset tokens (never store raw tokens)."""

    __tablename__ = "account_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    purpose: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "purpose IN ('invite', 'reset')",
            name="valid_token_purpose",
        ),
    )

    user: Mapped["User"] = relationship(back_populates="account_tokens")
