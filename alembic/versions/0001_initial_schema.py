"""Initial relational schema for Agentic HRMS (13 tables).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2027-01-01
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "departments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_departments")),
    )
    op.create_index(op.f("ix_departments_name"), "departments", ["name"], unique=True)

    op.create_table(
        "roles",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("role_id", sa.String(length=32), nullable=False),
        sa.Column("onet_soc_code", sa.String(length=32), nullable=False),
        sa.Column("role_title", sa.String(length=255), nullable=False),
        sa.Column("role_description", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_roles")),
        sa.UniqueConstraint("role_id", name=op.f("uq_roles_role_id")),
    )
    op.create_index(op.f("ix_roles_onet_soc_code"), "roles", ["onet_soc_code"], unique=True)

    op.create_table(
        "skills",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("onet_family", sa.String(length=32), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_skills")),
    )
    op.create_index(op.f("ix_skills_name"), "skills", ["name"], unique=True)

    op.create_table(
        "courses",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("course_title", sa.String(length=255), nullable=False),
        sa.Column("target_skill", sa.String(length=255), nullable=False),
        sa.Column("difficulty", sa.String(length=64), nullable=False),
        sa.Column("duration_days", sa.Integer(), nullable=False),
        sa.CheckConstraint("duration_days > 0", name=op.f("ck_courses_positive_duration")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_courses")),
    )
    op.create_index(op.f("ix_courses_course_title"), "courses", ["course_title"], unique=True)
    op.create_index(op.f("ix_courses_target_skill"), "courses", ["target_skill"], unique=False)

    op.create_table(
        "survey_engagement_records",
        sa.Column("survey_employee_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("survey_date", sa.String(length=32), nullable=True),
        sa.Column("engagement_score", sa.Float(), nullable=False),
        sa.Column("satisfaction_score", sa.Float(), nullable=False),
        sa.Column("work_life_balance_score", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("survey_employee_id", name=op.f("pk_survey_engagement_records")),
    )

    op.create_table(
        "employees",
        sa.Column("employee_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("department_id", sa.Integer(), nullable=False),
        sa.Column("job_role", sa.String(length=128), nullable=False),
        sa.Column("onet_soc_code", sa.String(length=32), nullable=True),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("attrition", sa.String(length=8), nullable=True),
        sa.Column("business_travel", sa.String(length=64), nullable=True),
        sa.Column("daily_rate", sa.Integer(), nullable=True),
        sa.Column("distance_from_home", sa.Integer(), nullable=True),
        sa.Column("education", sa.Integer(), nullable=True),
        sa.Column("education_field", sa.String(length=64), nullable=True),
        sa.Column("environment_satisfaction", sa.Integer(), nullable=True),
        sa.Column("gender", sa.String(length=32), nullable=True),
        sa.Column("hourly_rate", sa.Integer(), nullable=True),
        sa.Column("job_involvement", sa.Integer(), nullable=True),
        sa.Column("job_level", sa.Integer(), nullable=True),
        sa.Column("job_satisfaction", sa.Integer(), nullable=True),
        sa.Column("marital_status", sa.String(length=32), nullable=True),
        sa.Column("monthly_income", sa.Integer(), nullable=True),
        sa.Column("monthly_rate", sa.Integer(), nullable=True),
        sa.Column("num_companies_worked", sa.Integer(), nullable=True),
        sa.Column("over_time", sa.String(length=8), nullable=True),
        sa.Column("percent_salary_hike", sa.Integer(), nullable=True),
        sa.Column("performance_rating", sa.Integer(), nullable=True),
        sa.Column("relationship_satisfaction", sa.Integer(), nullable=True),
        sa.Column("stock_option_level", sa.Integer(), nullable=True),
        sa.Column("total_working_years", sa.Integer(), nullable=True),
        sa.Column("training_times_last_year", sa.Integer(), nullable=True),
        sa.Column("work_life_balance", sa.Integer(), nullable=True),
        sa.Column("years_at_company", sa.Integer(), nullable=True),
        sa.Column("years_in_current_role", sa.Integer(), nullable=True),
        sa.Column("years_since_last_promotion", sa.Integer(), nullable=True),
        sa.Column("years_with_curr_manager", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("age >= 18 AND age <= 100", name=op.f("ck_employees_age_range")),
        sa.ForeignKeyConstraint(
            ["department_id"],
            ["departments.id"],
            name=op.f("fk_employees_department_id_departments"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["onet_soc_code"],
            ["roles.onet_soc_code"],
            name=op.f("fk_employees_onet_soc_code_roles"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("employee_id", name=op.f("pk_employees")),
    )
    op.create_index(op.f("ix_employees_department_id"), "employees", ["department_id"], unique=False)
    op.create_index(op.f("ix_employees_job_role"), "employees", ["job_role"], unique=False)
    op.create_index(op.f("ix_employees_onet_soc_code"), "employees", ["onet_soc_code"], unique=False)

    op.create_table(
        "role_skills",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("onet_soc_code", sa.String(length=32), nullable=False),
        sa.Column("skill_id", sa.Integer(), nullable=False),
        sa.Column("relevance_score", sa.Float(), nullable=False),
        sa.Column("skill_type", sa.String(length=64), nullable=False),
        sa.CheckConstraint("relevance_score >= 0.0", name=op.f("ck_role_skills_non_negative_relevance")),
        sa.ForeignKeyConstraint(
            ["onet_soc_code"],
            ["roles.onet_soc_code"],
            name=op.f("fk_role_skills_onet_soc_code_roles"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["skill_id"],
            ["skills.id"],
            name=op.f("fk_role_skills_skill_id_skills"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_role_skills")),
        sa.UniqueConstraint("onet_soc_code", "skill_id", name="uq_role_skills_role_skill"),
    )
    op.create_index(op.f("ix_role_skills_onet_soc_code"), "role_skills", ["onet_soc_code"], unique=False)
    op.create_index(op.f("ix_role_skills_skill_id"), "role_skills", ["skill_id"], unique=False)

    op.create_table(
        "employee_attrition_scores",
        sa.Column("employee_id", sa.Integer(), nullable=False),
        sa.Column("attrition_probability", sa.Float(), nullable=False),
        sa.Column("risk_bucket", sa.String(length=16), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column("scored_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "attrition_probability >= 0.0 AND attrition_probability <= 1.0",
            name=op.f("ck_employee_attrition_scores_probability_range"),
        ),
        sa.CheckConstraint(
            "risk_bucket IN ('Low', 'Medium', 'High')",
            name=op.f("ck_employee_attrition_scores_valid_risk_bucket"),
        ),
        sa.ForeignKeyConstraint(
            ["employee_id"],
            ["employees.employee_id"],
            name=op.f("fk_employee_attrition_scores_employee_id_employees"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("employee_id", name=op.f("pk_employee_attrition_scores")),
    )
    op.create_index(
        op.f("ix_employee_attrition_scores_risk_bucket"),
        "employee_attrition_scores",
        ["risk_bucket"],
        unique=False,
    )

    op.create_table(
        "employee_skills",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("employee_id", sa.Integer(), nullable=False),
        sa.Column("skill_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["employee_id"],
            ["employees.employee_id"],
            name=op.f("fk_employee_skills_employee_id_employees"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["skill_id"],
            ["skills.id"],
            name=op.f("fk_employee_skills_skill_id_skills"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_employee_skills")),
        sa.UniqueConstraint("employee_id", "skill_id", name="uq_employee_skills_emp_skill"),
    )
    op.create_index(op.f("ix_employee_skills_employee_id"), "employee_skills", ["employee_id"], unique=False)
    op.create_index(op.f("ix_employee_skills_skill_id"), "employee_skills", ["skill_id"], unique=False)

    op.create_table(
        "employee_skill_gaps",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("employee_id", sa.Integer(), nullable=False),
        sa.Column("skill_id", sa.Integer(), nullable=False),
        sa.Column("onet_soc_code", sa.String(length=32), nullable=True),
        sa.Column("importance_score", sa.Float(), nullable=False),
        sa.CheckConstraint(
            "importance_score >= 0.0",
            name=op.f("ck_employee_skill_gaps_non_negative_importance"),
        ),
        sa.ForeignKeyConstraint(
            ["employee_id"],
            ["employees.employee_id"],
            name=op.f("fk_employee_skill_gaps_employee_id_employees"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["onet_soc_code"],
            ["roles.onet_soc_code"],
            name=op.f("fk_employee_skill_gaps_onet_soc_code_roles"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["skill_id"],
            ["skills.id"],
            name=op.f("fk_employee_skill_gaps_skill_id_skills"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_employee_skill_gaps")),
        sa.UniqueConstraint("employee_id", "skill_id", name="uq_employee_skill_gaps_emp_skill"),
    )
    op.create_index(op.f("ix_employee_skill_gaps_employee_id"), "employee_skill_gaps", ["employee_id"], unique=False)
    op.create_index(op.f("ix_employee_skill_gaps_onet_soc_code"), "employee_skill_gaps", ["onet_soc_code"], unique=False)
    op.create_index(op.f("ix_employee_skill_gaps_skill_id"), "employee_skill_gaps", ["skill_id"], unique=False)

    op.create_table(
        "course_recommendations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("employee_id", sa.Integer(), nullable=False),
        sa.Column("course_id", sa.Integer(), nullable=False),
        sa.Column("target_skill", sa.String(length=255), nullable=False),
        sa.Column("cosine_score", sa.Float(), nullable=False),
        sa.Column("importance_score", sa.Float(), nullable=False),
        sa.Column("weighted_score", sa.Float(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("engine_version", sa.String(length=32), nullable=False),
        sa.CheckConstraint("rank >= 1", name=op.f("ck_course_recommendations_positive_rank")),
        sa.CheckConstraint(
            "cosine_score >= -1.0 AND cosine_score <= 1.0",
            name=op.f("ck_course_recommendations_cosine_range"),
        ),
        sa.ForeignKeyConstraint(
            ["course_id"],
            ["courses.id"],
            name=op.f("fk_course_recommendations_course_id_courses"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["employee_id"],
            ["employees.employee_id"],
            name=op.f("fk_course_recommendations_employee_id_employees"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_course_recommendations")),
        sa.UniqueConstraint("employee_id", "rank", name="uq_course_recs_emp_rank"),
    )
    op.create_index(
        op.f("ix_course_recommendations_course_id"), "course_recommendations", ["course_id"], unique=False
    )
    op.create_index(
        op.f("ix_course_recommendations_employee_id"), "course_recommendations", ["employee_id"], unique=False
    )

    op.create_table(
        "prediction_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("employee_id", sa.Integer(), nullable=True),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column("probability", sa.Float(), nullable=False),
        sa.Column("risk_level", sa.String(length=16), nullable=False),
        sa.Column("requested_by_user", sa.String(length=128), nullable=True),
        sa.CheckConstraint(
            "probability >= 0.0 AND probability <= 1.0",
            name=op.f("ck_prediction_logs_probability_range"),
        ),
        sa.CheckConstraint(
            "risk_level IN ('Low', 'Medium', 'High')",
            name=op.f("ck_prediction_logs_valid_risk_level"),
        ),
        sa.ForeignKeyConstraint(
            ["employee_id"],
            ["employees.employee_id"],
            name=op.f("fk_prediction_logs_employee_id_employees"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_prediction_logs")),
    )
    op.create_index(op.f("ix_prediction_logs_employee_id"), "prediction_logs", ["employee_id"], unique=False)
    op.create_index(op.f("ix_prediction_logs_timestamp"), "prediction_logs", ["timestamp"], unique=False)

    op.create_table(
        "survey_performance_records",
        sa.Column("survey_employee_id", sa.Integer(), nullable=False),
        sa.Column("performance_score", sa.String(length=64), nullable=True),
        sa.Column("current_employee_rating", sa.Float(), nullable=True),
        sa.Column("training_date", sa.String(length=32), nullable=True),
        sa.Column("training_program_name", sa.String(length=255), nullable=True),
        sa.Column("training_type", sa.String(length=64), nullable=True),
        sa.Column("training_outcome", sa.String(length=64), nullable=True),
        sa.Column("training_duration_days", sa.Integer(), nullable=True),
        sa.Column("training_cost", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(
            ["survey_employee_id"],
            ["survey_engagement_records.survey_employee_id"],
            name=op.f("fk_survey_performance_records_survey_employee_id_survey_engagement_records"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("survey_employee_id", name=op.f("pk_survey_performance_records")),
    )


def downgrade() -> None:
    op.drop_table("survey_performance_records")
    op.drop_table("prediction_logs")
    op.drop_table("course_recommendations")
    op.drop_table("employee_skill_gaps")
    op.drop_table("employee_skills")
    op.drop_table("employee_attrition_scores")
    op.drop_table("role_skills")
    op.drop_table("employees")
    op.drop_table("survey_engagement_records")
    op.drop_table("courses")
    op.drop_table("skills")
    op.drop_table("roles")
    op.drop_table("departments")
