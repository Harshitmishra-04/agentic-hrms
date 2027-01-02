import os
import sys
import importlib.util

import pandas as pd
import streamlit as st
import plotly.express as px

# Add project root to path for direct imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Put this checkout first so a similarly named installed package cannot win.
sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.curdir) != project_root]
sys.path.insert(0, project_root)

# Direct imports instead of HTTP calls
from app.db.config import DatabaseConfigError
from app.db.session import DATABASE_ERRORS, db_session
from app.ml.predictor import get_risk_thresholds
from app.security.auth import (
    AuthConfigError,
    AuthenticationError,
    AuthorizationError,
    Principal,
)
from app.security.rbac import (
    Permission,
    has_permission,
    require_employee_access,
    require_permission,
)
from app.security.session import (
    get_authenticated_principal,
    login_session,
    logout_session,
)
from app.services import (
    agentic_service,
    attrition_service,
    dashboard_service,
    engagement_service,
    rag_service,
    recommendation_service,
    skill_gap_service,
)
from app.utils.logging_config import get_logger
from frontend import account_ui


def _load_local_service(module_name: str):
    """Load a service from this repository, bypassing any cached package module."""
    path = os.path.join(project_root, "app", "services", f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(f"enterprise_hr_{module_name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load local service: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recommendation_service = _load_local_service("recommendation_service")

# Load the agent module by absolute path to avoid a stale/colliding `app` package.
agentic_service = _load_local_service("agentic_service")

# No backend startup needed - everything runs in the same process now
DEFAULT_API_URL = "direct"  # Flag to indicate direct function calls
APP_RUNTIME_REVISION = "service-fix-2026-09-02"


def fetch_json(base_url: str, path: str, principal: Principal):
    """Database-backed service calls with server-side RBAC enforcement."""
    require_permission(principal, Permission.DASHBOARD_READ)
    with db_session() as db:
        if path == "/dashboard/summary":
            try:
                attr_summary = attrition_service.get_overall_attrition_summary_db(db, principal)
            except AuthorizationError:
                attr_summary = {}
            try:
                eng_summary = engagement_service.get_overall_engagement_summary_db(db, principal)
            except AuthorizationError:
                eng_summary = {}
            skills_summary = skill_gap_service.get_org_skill_gaps_summary_db(db, principal)
            avg_skill_gap_count = skill_gap_service.get_org_avg_skill_gap_count_db(db, principal)
            recs_summary = recommendation_service.get_recommendations_summary_db(db, principal)
            return {
                "attrition": attr_summary,
                "engagement": eng_summary,
                "skills": {**skills_summary, "avg_skill_gap_count": avg_skill_gap_count},
                "avg_skill_gap_count": avg_skill_gap_count,
                "recommendations": recs_summary,
            }
        elif path.startswith("/dashboard/attrition-by-department"):
            try:
                return attrition_service.get_attrition_by_department_db(db, principal)
            except AuthorizationError:
                return []
        elif path.startswith("/dashboard/skill-gaps"):
            limit = int(path.split("=")[1]) if "=" in path else 100
            return skill_gap_service.get_top_missing_skills_db(db, principal, limit=limit)
        elif path.startswith("/dashboard/recommendations"):
            return recommendation_service.get_recommendations_summary_db(db, principal)
    return {}


def fetch_employee(base_url: str, employee_id: int, principal: Principal):
    """Database-backed employee lookup with server-side permission and scope checks."""
    require_permission(principal, Permission.EMPLOYEE_READ)
    require_employee_access(principal, int(employee_id))
    with db_session() as db:
        return attrition_service.get_employee_intelligence_db(db, int(employee_id), principal)


def post_json(base_url: str, path: str, payload: dict, principal: Principal):
    """Database-backed / RAG service calls with server-side RBAC enforcement."""
    if path == "/rag/ask":
        require_permission(principal, Permission.RAG_ASK)
        ask = getattr(rag_service, "ask_question", None)
        if ask is None:
            ask = rag_service.get_rag_service().ask
        return ask(payload.get("query"), top_k=payload.get("top_k", 3))
    elif path == "/agent/workforce-check":
        require_permission(principal, Permission.AGENT_WORKFORCE_CHECK)
        emp_id = int(payload.get("employee_id"))
        require_employee_access(principal, emp_id)
        with db_session() as db:
            return agentic_service.run_workforce_check_db(emp_id, principal=principal, db=db)
    return {}

def onet_basic_skill_names() -> set[str]:
    """O*NET Basic Skills are Element ID 2.A.* in essential_skills.csv.

    Element Name is the skill title (e.g. Critical Thinking), not a category.
    The category lives in Element ID: every row in essential_skills.csv is 2.A
    (Basic Skills). Software / specialized tools are not in that file.
    """
    path = os.path.join("data", "raw", "essential_skills.csv")
    if not os.path.exists(path):
        return set()
    ess = pd.read_csv(path, usecols=["Element ID", "Element Name"])
    basic = ess.loc[
        ess["Element ID"].astype(str).str.startswith("2.A"),
        "Element Name",
    ]
    return set(basic.dropna().unique())


def split_gaps_by_onet_family(gaps: list[dict], basic_names: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    gaps_df = pd.DataFrame(gaps)
    if gaps_df.empty:
        empty = pd.DataFrame(columns=["skill", "missing_count", "avg_importance_score", "severity"])
        return empty, empty
    is_basic = gaps_df["skill"].isin(basic_names)
    return gaps_df.loc[is_basic].copy(), gaps_df.loc[~is_basic].copy()


def build_org_gap_analytics(principal: Principal) -> pd.DataFrame:
    """Return org-wide skill demand vs availability by skill from the database.

    Requires DASHBOARD_READ permission so unauthorized roles cannot read
    organization-wide skill gap analytics through this helper.
    """
    require_permission(principal, Permission.DASHBOARD_READ)
    with db_session() as db:
        rows = dashboard_service.build_org_gap_analytics_db(db, principal)
    if not rows:
        return pd.DataFrame(columns=["skill", "Required", "Available", "Gap", "Reskill (60%)", "Hire externally (40%)"])
    return pd.DataFrame(rows)


def get_employee_current_role(employee_id: int, principal: Principal) -> tuple[str | None, str | None, str | None]:
    with db_session() as db:
        current_role, onet_soc_code = dashboard_service.get_employee_current_role_db(
            db, int(employee_id), principal
        )
    return current_role, onet_soc_code, str(onet_soc_code) if onet_soc_code else None


def compute_target_role_readiness(employee_id: int, target_onet: str, principal: Principal) -> dict:
    require_permission(principal, Permission.CAREER_SIMULATE)
    require_employee_access(principal, int(employee_id))
    with db_session() as db:
        return dashboard_service.compute_target_role_readiness_db(
            db, int(employee_id), str(target_onet), principal
        )


st.set_page_config(
    page_title="Agentic HRMS — Workforce Intelligence",
    page_icon="📊",
    layout="wide",
)

# Keep the dashboard compact: avoid global card wrappers and extra visual gutters.
st.markdown("""
<style>
/* Remove the big extra borders/gaps caused by generic Streamlit blocks. */
div[data-testid="stVerticalBlock"] > div {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    box-shadow: none !important;
}

/* KPI card coloring - Light theme with pastel backgrounds and dark text */
.kpi-card {
    background-color: #f0f9ff;
    border: 1px solid #bfdbfe;
    border-radius: 8px;
    padding: 10px;
    margin: 5px 0;
}

/* Light theme text colors */
.kpi-label {
    color: #475569 !important;
}

.kpi-value {
    color: #0c4a6e !important;
}

.caption-muted {
    color: #64748b !important;
}
</style>
""", unsafe_allow_html=True)

# --- Authentication gate (runs before any protected UI or data access) ---
try:
    current_principal = get_authenticated_principal(st.session_state)
except DatabaseConfigError:
    st.error("Database service is not configured. Contact an administrator.")
    st.stop()
if current_principal is None:
    st.title("Agentic HRMS — Sign In")
    st.caption("Authentication is required to access workforce intelligence features.")
    with st.form("login_form"):
        login_username = st.text_input("Username")
        login_password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        try:
            login_session(st.session_state, login_username, login_password)
            st.rerun()
        except DatabaseConfigError:
            st.error("Database service is not configured. Contact an administrator.")
        except AuthConfigError:
            st.error("Authentication service is not configured. Contact an administrator.")
        except AuthenticationError as exc:
            st.error(str(exc))
        except DATABASE_ERRORS as exc:
            get_logger().error("Login database error (%s)", type(exc).__name__)
            st.error("Unable to connect to the database. Please try again.")

    with st.expander("Accept Invitation", expanded=False):
        with st.form("accept_invite_form", clear_on_submit=True):
            inv_token = st.text_input("Invitation token", type="password", key="inv_token")
            inv_username = st.text_input("Username (optional verification)", key="inv_username")
            inv_password = st.text_input("New password", type="password", key="inv_password")
            inv_confirm = st.text_input("Confirm new password", type="password", key="inv_confirm")
            inv_submit = st.form_submit_button("Activate account")
        if inv_submit:
            try:
                account_ui.accept_invitation_ui(
                    token=inv_token,
                    password=inv_password,
                    confirm_password=inv_confirm,
                    username=inv_username or None,
                )
                st.success("Account activated. You can now sign in with your new password.")
            except Exception as exc:
                st.error(account_ui.safe_error_message(exc))

    with st.expander("Complete Password Reset", expanded=False):
        with st.form("reset_password_form", clear_on_submit=True):
            rst_token = st.text_input("Reset token", type="password", key="rst_token")
            rst_password = st.text_input("New password", type="password", key="rst_password")
            rst_confirm = st.text_input("Confirm new password", type="password", key="rst_confirm")
            rst_submit = st.form_submit_button("Reset password")
        if rst_submit:
            try:
                account_ui.complete_password_reset_ui(
                    token=rst_token,
                    new_password=rst_password,
                    confirm_password=rst_confirm,
                )
                st.success("Password updated. You can now sign in with your new password.")
            except Exception as exc:
                st.error(account_ui.safe_error_message(exc))
    st.stop()

with st.sidebar:
    st.caption(f"Signed in as **{current_principal.username}**")
    st.caption(f"Role: `{current_principal.role}`")
    if current_principal.employee_id is not None:
        st.caption(f"Employee ID: `{current_principal.employee_id}`")
    if st.button("Log out"):
        logout_session(st.session_state)
        st.rerun()
    st.divider()

st.title("Workforce Intelligence Dashboard")
st.caption("Authenticated workforce intelligence view with server-side RBAC enforcement.")
_can_manage_users = has_permission(current_principal, Permission.USERS_MANAGE)
_tab_labels = ["Dashboard", "Ask HR Policy", "Workforce Intelligence Agent", "Career Path Simulation", "Account"]
if _can_manage_users:
    _tab_labels.append("User Management")
_tabs = st.tabs(_tab_labels)
tab1, tab2, tab3, tab4, tab_account = _tabs[0], _tabs[1], _tabs[2], _tabs[3], _tabs[4]
tab_admin = _tabs[5] if _can_manage_users else None

with tab1:
    _can_view_dashboard = has_permission(current_principal, Permission.DASHBOARD_READ)
    if not _can_view_dashboard:
        st.warning("Your role does not have permission to view organization-wide dashboards.")
        if has_permission(current_principal, Permission.EMPLOYEE_READ) and current_principal.employee_id is not None:
            st.info(f"You can view your own employee record (ID: {current_principal.employee_id}) in the Agent or Career Path tabs.")
    with st.sidebar:
        st.header("⚙️ Controls")
        st.caption("Backend services run directly in this process (Streamlit Cloud compatible).")

    try:
        if _can_view_dashboard:
            summary = fetch_json(DEFAULT_API_URL, "/dashboard/summary", current_principal)
            dept_rows = fetch_json(DEFAULT_API_URL, "/dashboard/attrition-by-department", current_principal)
            skill_payload = fetch_json(DEFAULT_API_URL, "/dashboard/skill-gaps?limit=100", current_principal)
            recs_payload = summary.get("recommendations", {}) if isinstance(summary, dict) else {}
        else:
            summary, dept_rows, skill_payload, recs_payload = {}, [], [], {}

        # Ensure data types are correct
        if not isinstance(summary, dict):
            summary = {}
        if not isinstance(dept_rows, list):
            dept_rows = []
        if not isinstance(skill_payload, list):
            skill_payload = []
        if not isinstance(recs_payload, dict):
            recs_payload = {}

    except DatabaseConfigError:
        st.error("Database service is not configured. Contact an administrator.")
        st.stop()
    except AuthorizationError as exc:
        st.warning(str(exc))
        summary, dept_rows, skill_payload, recs_payload = {}, [], [], {}
    except Exception:
        st.error("Unable to load dashboard data from the database.")
        st.stop()

    dept_df = pd.DataFrame(dept_rows)
    departments = ["All departments"]
    if not dept_df.empty:
        departments += sorted(dept_df["department"].tolist())

    with st.sidebar:
        selected_dept = st.selectbox("Department filter", departments)

    filtered_dept_df = dept_df.copy()
    if selected_dept != "All departments" and not dept_df.empty:
        filtered_dept_df = dept_df[dept_df["department"] == selected_dept]

    attrition = summary.get("attrition", {})
    engagement = summary.get("engagement", {})
    skills = summary.get("skills", {})
    recommendations = summary.get("recommendations", {})
    risk_counts = attrition.get("risk_counts", {}) or {}

    if selected_dept != "All departments" and not filtered_dept_df.empty:
        row = filtered_dept_df.iloc[0]
        kpi_employees = int(row["total_employees"])
        kpi_avg_prob = float(row["average_probability"])
        dept_risk = row.get("risk_distribution") or {}
        kpi_high = int(dept_risk.get("High", 0))
    else:
        kpi_employees = int(attrition.get("total_employees", 0))
        kpi_avg_prob = float(attrition.get("average_probability", 0.0))
        kpi_high = int(risk_counts.get("High", 0))

    kpi_engagement = engagement.get("avg_engagement_score")
    kpi_high_gaps = (skills.get("severity_distribution") or {}).get("HIGH", 0)
    kpi_recs = int(recommendations.get("total_recommendations", 0))

    # KPI block
    with st.container():
        st.subheader("KPI snapshot — employee master")
        st.caption(
            "These figures come from the attrition / employee-master population "
            f"(`employee_intelligence.csv`, n={attrition.get('total_employees', kpi_employees)}). "
            + (
                f"Attrition KPIs are scoped to **{selected_dept}**."
                if selected_dept != "All departments"
                else "They are **not** joined to the engagement survey."
            )
        )
        low_max_threshold, high_min_threshold = get_risk_thresholds()
        st.caption(
            f"Risk buckets: Low (< {low_max_threshold:.2f}), "
            f"Medium ({low_max_threshold:.2f} to < {high_min_threshold:.2f}), "
            f"High (>= {high_min_threshold:.2f}). "
            f"Binary model alert threshold = {low_max_threshold:.2f} (Low vs. Medium+High). "
            "HIGH skill gap severity = 100+ employees missing that skill (MEDIUM 50-99, LOW <50)."
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.markdown(f'<div class="kpi-card" style="background-color: #dbeafe; border: 1px solid #93c5fd; border-radius: 8px; padding: 15px; margin: 5px 0; text-align: center;"><div style="font-size: 24px;">👥</div><div style="font-size: 12px; color: #475569; margin-top: 5px;">Employees</div><div style="font-size: 24px; font-weight: bold; color: #0c4a6e; margin-top: 10px;">{kpi_employees:,}</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="kpi-card" style="background-color: #d1fae5; border: 1px solid #6ee7b7; border-radius: 8px; padding: 15px; margin: 5px 0; text-align: center;"><div style="font-size: 24px;">⚠️</div><div style="font-size: 12px; color: #0d504c; margin-top: 5px;">Avg attrition risk</div><div style="font-size: 24px; font-weight: bold; color: #065f46; margin-top: 10px;">{kpi_avg_prob:.1%}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="kpi-card" style="background-color: #fed7aa; border: 1px solid #fdba74; border-radius: 8px; padding: 15px; margin: 5px 0; text-align: center;"><div style="font-size: 24px;">🔴</div><div style="font-size: 12px; color: #5e4d3b; margin-top: 5px;">High-risk employees</div><div style="font-size: 24px; font-weight: bold; color: #92400e; margin-top: 10px;">{kpi_high:,}</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="kpi-card" style="background-color: #e0e7ff; border: 1px solid #c7d2fe; border-radius: 8px; padding: 15px; margin: 5px 0; text-align: center;"><div style="font-size: 24px;">📊</div><div style="font-size: 12px; color: #3730a3; margin-top: 5px;">HIGH skill gaps</div><div style="font-size: 24px; font-weight: bold; color: #3730a3; margin-top: 10px;">{int(kpi_high_gaps):,}</div></div>', unsafe_allow_html=True)
        c5.markdown(f'<div class="kpi-card" style="background-color: #fce7f3; border: 1px solid #fbcfe8; border-radius: 8px; padding: 15px; margin: 5px 0; text-align: center;"><div style="font-size: 24px;">🎓</div><div style="font-size: 12px; color: #500724; margin-top: 5px;">Course recommendations</div><div style="font-size: 24px; font-weight: bold; color: #831843; margin-top: 10px;">{kpi_recs:,}</div></div>', unsafe_allow_html=True)

    # Engagement block
    with st.container():
        eng_n = int(engagement.get("total_records", 0) or 0)
        st.subheader("Engagement survey — separate population")
        st.caption(
            f"Avg engagement (survey pop., n={eng_n:,}). "
            "This is a separate dataset, **not** joined to the 1,470 employee master."
        )
        with st.expander("ℹ️ How this is calculated"):
            st.caption(
                "Source: `GET /dashboard/summary` → `engagement.avg_engagement_score` = "
                "mean(`Engagement Score`) on `data/processed/engagement_data.csv` "
                f"(n={eng_n:,} survey records). This is **not** computed from "
                "`employee_intelligence.csv` and is **not** the average of the 1,470 employee-master rows."
            )
        st.metric(
            f"Avg engagement (survey pop., n={eng_n:,})",
            f"{kpi_engagement:.2f}" if kpi_engagement is not None else "n/a",
        )

    # Charts block
    with st.container():
        chart_col, gap_col = st.columns(2)

        with chart_col:
            st.subheader("Attrition risk by department")
            st.caption("Bar height/count = headcount at each risk level, not risk severity - see avg_risk_pct for the actual per-department comparison.")
            if filtered_dept_df.empty:
                st.info("No department attrition data returned.")
            else:
                chart_source = filtered_dept_df.copy()
                
                # Overall risk distribution donut chart (from overall attrition data)
                overall_risk_df = pd.DataFrame([
                    {"Risk Level": "High", "Count": risk_counts.get("High", 0)},
                    {"Risk Level": "Medium", "Count": risk_counts.get("Medium", 0)},
                    {"Risk Level": "Low", "Count": risk_counts.get("Low", 0)}
                ])
                overall_risk_df = overall_risk_df[overall_risk_df["Count"] > 0]

                fig_pie = px.pie(
                    overall_risk_df,
                    values="Count",
                    names="Risk Level",
                    hole=0.5,
                    color="Risk Level",
                    color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"},
                    title="Overall Risk Distribution"
                )
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                fig_pie.update_layout(
                    template="plotly_white",
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(t=30, b=30, l=30, r=30),
                    font=dict(color="#1a1a1a"),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#f8f9fa"
                )
                st.plotly_chart(fig_pie, use_container_width=True)

                # Keep a single compact per-department avg_risk_pct view.
                # The stacked headcount chart is intentionally removed to avoid
                # showing the same risk data in three parallel forms.
                dept_risk_view = chart_source[["department", "average_probability"]].copy()
                dept_risk_view["avg_risk_pct"] = (dept_risk_view["average_probability"] * 100).round(1)
                dept_risk_view = dept_risk_view[["department", "avg_risk_pct"]]
                st.dataframe(dept_risk_view, hide_index=True, width="stretch")

        with gap_col:
            st.subheader("Org-wide skill gap view")
            st.caption("Required vs Available skills across the org. Gap = Required - Available.")
            with st.expander("ℹ️ How gaps are split"):
                st.caption(
                    "For workforce planning: Required = employees whose mapped role requires the skill; "
                    "Available = employees who already have it; Gap = Required - Available. "
                    "The 60% / 40% split suggests 60% of the gap should be addressed via internal reskilling "
                    "and 40% via external hiring."
                )
            if _can_view_dashboard:
                org_gap_df = build_org_gap_analytics(current_principal)
            else:
                org_gap_df = pd.DataFrame()
            if org_gap_df.empty:
                st.info("No org-wide gap data returned.")
            else:
                org_gap_df = org_gap_df[["skill", "Required", "Available", "Gap", "Reskill (60%)", "Hire externally (40%)"]]
                gap_chart_df = org_gap_df.head(15).copy()
                st.bar_chart(gap_chart_df.set_index("skill")["Gap"], y_label="Gap (Required - Available)")
                st.dataframe(org_gap_df.head(15), hide_index=True, width="stretch")
                with st.expander("View full org-wide gap table"):
                    st.dataframe(org_gap_df, hide_index=True, width="stretch")

            # Preserve the legacy top-skill summary as a secondary detail if available.
            top_skills = skill_payload if isinstance(skill_payload, list) else []
            if top_skills:
                st.caption("Legacy top missing-skill summary (for reference only):")
                legacy_df = pd.DataFrame(top_skills)[["skill", "missing_count", "avg_importance_score", "severity"]]
                st.dataframe(legacy_df.head(10), hide_index=True, width="stretch")

    # Course catalog block
    with st.container():
        st.subheader("Course recommendation catalog")
        st.caption("times_recommended = number of employees this course was suggested to (not completions).")
        
        # Handle different response structures
        if isinstance(recs_payload, dict):
            catalog = recs_payload.get("catalog") or []
            distribution = (recs_payload.get("summary") or {}).get("course_distribution") or {}
        else:
            catalog = []
            distribution = {}
            
        if catalog:
            recs_df = pd.DataFrame(catalog)
            recs_df["times_recommended"] = recs_df["course_title"].map(distribution).fillna(0).astype(int)
            recs_df = recs_df.sort_values("times_recommended", ascending=False)
            st.dataframe(recs_df.head(10), hide_index=True, width="stretch")
            with st.expander("View all courses"):
                st.dataframe(recs_df, hide_index=True, width="stretch")
        else:
            st.info("No course catalog returned.")

    # Employee drill-down block
    with st.container():
        st.subheader("Employee drill-down")
        drill_col, detail_col = st.columns([1, 3])
        with drill_col:
            employee_id = st.number_input("Employee ID", min_value=1, step=1, value=1, key="drilldown_employee_id")
            st.caption("IDs are EmployeeNumber values and are **not sequential** (e.g. 3, 6, 9 are unused).")
            load_profile = st.button("Load profile", type="primary")

        if load_profile:
            try:
                record = fetch_employee(DEFAULT_API_URL, int(employee_id), current_principal)
            except AuthorizationError as exc:
                st.error(str(exc))
                record = None
            except DatabaseConfigError:
                st.error("Database service is not configured.")
                record = None
            except Exception:
                st.error("Employee lookup failed. Please try again later.")
                record = None

            if record is None:
                st.warning(
                    f"Employee ID {int(employee_id)} was not found in the employee master "
                    "(HTTP 404). This is expected when the ID has a gap in `EmployeeNumber` "
                    "— it is not a lookup crash."
                )
            else:
                if selected_dept != "All departments" and record.get("Department") != selected_dept:
                    st.info(
                        f"This employee is in **{record.get('Department')}**, "
                        f"which is outside the current department filter (**{selected_dept}**)."
                    )
                with detail_col:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Role", record.get("JobRole") or "n/a")
                    m2.metric("Department", record.get("Department") or "n/a")
                    probability = record.get("attrition_probability")
                    m3.metric(
                        "Attrition probability",
                        f"{probability:.1%}" if probability is not None else "n/a",
                    )
                    
                    # Risk bucket as colored badge
                    risk_bucket = record.get("risk_bucket")
                    if risk_bucket == "High":
                        m4.markdown("🔴 **High**")
                    elif risk_bucket == "Medium":
                        m4.markdown("🟡 **Medium**")
                    elif risk_bucket == "Low":
                        m4.markdown("🟢 **Low**")
                    else:
                        m4.metric("Risk bucket", risk_bucket or "n/a")

                eng = record.get("avg_engagement_score")
                skill_gap_count = record.get('total_skill_gap_count', 'n/a')
                
                # Calculate org average skill gap count
                org_avg_gaps = skills.get("avg_skill_gap_count", 0)
                
                # Calculate readiness scores & course recommendations from SQL
                readiness_today = 0.0
                projected_readiness = 0.0
                rec_details = []
                try:
                    with db_session() as db:
                        readiness_data = dashboard_service.get_employee_readiness_and_courses_db(
                            db, int(employee_id), current_principal
                        )
                    readiness_today = float(readiness_data.get("readiness_today", 0.0))
                    projected_readiness = float(readiness_data.get("projected_readiness", 0.0))
                    rec_details = readiness_data.get("course_details") or []
                except AuthorizationError as exc:
                    st.error(str(exc))
                except DatabaseConfigError:
                    st.error("Database service is not configured.")
                except Exception:
                    st.warning("Could not calculate readiness scores from the database.")

                st.write(
                    f"**Engagement score:** {eng if eng is not None else 'not linked (separate engagement dataset)'}  \n"
                    f"**Skill gap count:** {skill_gap_count} (org average: {org_avg_gaps:.1f})"
                )

                # Readiness scoring section
                if readiness_today > 0 or projected_readiness > 0:
                    st.write("**Readiness scoring**")
                    r1, r2 = st.columns(2)
                    r1.metric("Readiness today", f"{readiness_today:.1f}%")
                    r2.metric("Projected after plan", f"{projected_readiness:.1f}%")

                    # Before/after bar chart
                    readiness_df = pd.DataFrame({
                        "Scenario": ["Today", "After completing courses"],
                        "Readiness %": [readiness_today, projected_readiness]
                    })
                    fig_readiness = px.bar(
                        readiness_df,
                        x="Scenario",
                        y="Readiness %",
                        color="Scenario",
                        color_discrete_map={"Today": "#94a3b8", "After completing courses": "#10b981"},
                        title="Readiness improvement projection"
                    )
                    fig_readiness.update_layout(
                        template="plotly_white",
                        showlegend=False,
                        yaxis_range=[0, 100],
                        font=dict(color="#1a1a1a"),
                        paper_bgcolor="#ffffff",
                        plot_bgcolor="#f8f9fa"
                    )
                    st.plotly_chart(fig_readiness, use_container_width=True)

                # Course recommendations - show all 3 from SQL
                if rec_details:
                    st.write("**Course recommendations**")
                    st.dataframe(pd.DataFrame(rec_details), hide_index=True, width="stretch")
                
                # Missing skills section
                gaps = record.get("skill_gap_list")
                if gaps:
                    gap_items = [item.strip() for item in str(gaps).split(",") if item.strip()]
                    st.write("**Missing skills**")
                    st.dataframe(pd.DataFrame({"missing_skill": gap_items[:10]}), hide_index=True, width="stretch")
                    with st.expander("View all missing skills"):
                        st.dataframe(pd.DataFrame({"missing_skill": gap_items}), hide_index=True, width="stretch")

with tab2:
    st.subheader("Ask HR Policy (RAG)")
    st.caption(
        "Answers HR policy questions using hybrid retrieval (BM25 + vector search) with cross-encoder reranking. "
        "Answer generated by an LLM (via OpenRouter), grounded in the retrieved policy excerpts shown below."
    )
    
    rag_query = st.text_input("Your question about HR policies", placeholder="e.g., What is the company's leave policy?")
    top_k = st.slider("Number of relevant documents to retrieve", min_value=1, max_value=10, value=3)
    
    if st.button("Ask", type="primary"):
        if not rag_query:
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("🔍 Retrieving policies... This may take a few seconds."):
                    result = post_json(DEFAULT_API_URL, "/rag/ask", {"query": rag_query, "top_k": top_k}, current_principal)
                
                st.subheader("Answer")
                answer = result.get("answer", "No answer generated.")
                # Remove redundant template response disclaimer if present
                if "Note: This is a template response" in answer:
                    # Remove everything from "Note:" onwards
                    answer = answer.split("Note:")[0].strip()
                elif "In production, an LLM would generate" in answer:
                    # Alternative template response format
                    answer = answer.split("In production")[0].strip()
                st.write(answer)
                
                # Display timing breakdown
                timing = result.get("timing", {})
                if timing:
                    with st.expander("⏱️ Performance timing"):
                        timing_col1, timing_col2, timing_col3 = st.columns(3)
                        with timing_col1:
                            st.metric("Hybrid Search", f"{timing.get('hybrid_search', 0):.2f}s")
                        with timing_col2:
                            st.metric("Reranking", f"{timing.get('rerank', 0):.2f}s")
                        with timing_col3:
                            st.metric("LLM Answer", f"{timing.get('llm_answer', 0):.2f}s")
                        st.metric("Total", f"{timing.get('total', 0):.2f}s", delta=None)
                
                st.subheader("Retrieved Sources")
                sources = result.get("sources", [])
                if sources:
                    for i, source in enumerate(sources, 1):
                        score = source.get('score', 0)
                        source_meta = source.get('metadata') or {}
                        file_name = source_meta.get('source_file') or source_meta.get('source') or 'Unknown'
                        document = source.get('document', '')
                        
                        # Trim document to whole word boundaries
                        if document:
                            # Trim leading partial word by splitting on first space
                            if document and not document[0].isalnum():
                                parts = document.split(maxsplit=1)
                                document = parts[1] if len(parts) > 1 else document
                            
                            # Trim trailing partial word by splitting on last space
                            if document and not document[-1].isalnum():
                                parts = document.rsplit(maxsplit=1)
                                document = parts[0] if len(parts) > 1 else document
                        
                        with st.expander(f"Source {i} (score: {score:.3f})"):
                            st.caption(f"📄 {file_name}")
                            st.text_area("Document excerpt", document, height=150, key=f"rag_source_{i}")
                else:
                    st.info("No sources retrieved.")
                    
            except AuthorizationError as exc:
                st.error(str(exc))
            except Exception:
                st.error("RAG query failed. Please try again later.")

with tab4:
    st.subheader("Career Path Simulation")
    st.caption(
        "Pick an employee and a target role. The dashboard compares the employee's current-role skills to the target-role requirements, then shows readiness before and after completing the recommended course plan."
    )
    try:
        with db_session() as db:
            role_list = dashboard_service.list_target_roles_db(db, current_principal)
        role_options = pd.DataFrame(role_list)
    except DatabaseConfigError:
        st.error("Database service is not configured. Contact an administrator.")
        role_options = pd.DataFrame(columns=["onet_soc_code", "role_title"])
    except AuthorizationError as exc:
        st.warning(str(exc))
        role_options = pd.DataFrame(columns=["onet_soc_code", "role_title"])
    except Exception:
        st.error("Unable to load target roles from the database.")
        role_options = pd.DataFrame(columns=["onet_soc_code", "role_title"])

    if role_options.empty:
        st.info("No target roles available in the database.")
    else:
        sim_col1, sim_col2 = st.columns(2)
        with sim_col1:
            if current_principal.role == "employee" and current_principal.employee_id is not None:
                sim_employee_id = int(current_principal.employee_id)
                st.number_input("Employee ID", min_value=1, step=1, value=sim_employee_id, key="sim_employee_id", disabled=True)
            else:
                sim_employee_id = st.number_input("Employee ID", min_value=1, step=1, value=1, key="sim_employee_id")
        with sim_col2:
            role_titles = role_options["role_title"].tolist()
            sim_target_title = st.selectbox("Target role", role_titles, index=role_titles.index("Sales Engineers") if "Sales Engineers" in role_titles else 0)

        sim_target_onet = role_options.loc[role_options["role_title"] == sim_target_title, "onet_soc_code"].iloc[0]
        if st.button("Run career path simulation", type="primary"):
            try:
                require_permission(current_principal, Permission.CAREER_SIMULATE)
                require_employee_access(current_principal, int(sim_employee_id))
                result = compute_target_role_readiness(int(sim_employee_id), str(sim_target_onet), current_principal)
            except AuthorizationError as exc:
                st.error(str(exc))
                result = None
            except DatabaseConfigError:
                st.error("Database service is not configured.")
                result = None
            if result is None:
                pass
            elif "error" in result:
                st.error(result["error"])
            else:
                st.subheader(f"Target role: {result['target_role']} ({result['target_onet']})")
                st.write(f"Current role: {result['current_role']} ({result['current_onet']})")
                readiness_df = pd.DataFrame({
                    "Scenario": ["Current role readiness", "After recommended course plan"],
                    "Readiness %": [result["readiness_today"], result["projected_after"]],
                })
                fig = px.bar(
                    readiness_df,
                    x="Scenario",
                    y="Readiness %",
                    color="Scenario",
                    color_discrete_map={"Current role readiness": "#94a3b8", "After recommended course plan": "#10b981"},
                    title="Readiness before vs after completing the recommended gap plan",
                )
                fig.update_layout(
                    template="plotly_white",
                    showlegend=False,
                    yaxis_range=[0, 100],
                    font=dict(color="#1a1a1a"),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#f8f9fa"
                )
                st.plotly_chart(fig, use_container_width=True)

                c1, c2 = st.columns(2)
                c1.metric("Readiness today", f"{result['readiness_today']:.1f}%")
                c2.metric("Projected after plan", f"{result['projected_after']:.1f}%")

                st.write("**Skills that remain missing for the target role**")
                missing = pd.DataFrame({
                    "missing_skill": result["missing_skills"],
                    "importance": result["missing_skill_importance"],
                })
                st.dataframe(missing, hide_index=True, width="stretch")

                st.write("**Current-role vs target-role comparison**")
                current_role_name = result.get("current_role") or "Unknown"
                st.write(f"Employee {sim_employee_id} is currently in {current_role_name} and is evaluating a move to {result['target_role']}.")
                st.write(f"Current skills held: {result['current_skill_count']}")
                st.write(f"Target-role requirements: {result['required_skill_count']} skills")

with tab3:
    st.subheader("Workforce Intelligence Agent")
    st.caption(
        "Runs a 5-step tool sequence for workforce intelligence analysis. "
        "**Note:** Agent routing is currently simplified/rule-based, not full LLM-driven tool selection. "
        "Tool authorization is enforced based on user role."
    )
    
    agent_col1, agent_col2 = st.columns(2)
    with agent_col1:
        if current_principal.role == "employee" and current_principal.employee_id is not None:
            agent_employee_id = int(current_principal.employee_id)
            st.number_input("Employee ID", min_value=1, step=1, value=agent_employee_id, key="agent_employee_id", disabled=True)
        else:
            agent_employee_id = st.number_input("Employee ID", min_value=1, step=1, value=1, key="agent_employee_id")
    with agent_col2:
        st.text_input("Authenticated role (server-verified)", value=current_principal.role, disabled=True)
    
    if st.button("Run Workforce Check", type="primary"):
        try:
            result = post_json(
                DEFAULT_API_URL,
                "/agent/workforce-check",
                {"employee_id": int(agent_employee_id)},
                current_principal,
            )
            
            st.subheader("Workflow Summary")
            summary = result.get("summary", {})
            st.write(f"Total steps: {summary.get('total_steps', 0)}")
            st.write(f"Successful: {summary.get('successful_steps', 0)}")
            st.write(f"Blocked: {summary.get('blocked_steps', 0)}")
            st.write(f"Errors: {summary.get('error_steps', 0)}")
            
            st.subheader("Step-by-Step Trace")
            trace = result.get("trace", [])
            
            # Find first blocked step if any
            first_blocked_idx = None
            for i, step in enumerate(trace):
                if step.get("status") == "blocked":
                    first_blocked_idx = i
                    break
            
            for i, step in enumerate(trace):
                step_status = step.get("status", "unknown")
                step_num = step.get("step", 0)
                tool_name = step.get("tool", "unknown")
                
                status_color = {
                    "success": "🟢",
                    "blocked": "🔴",
                    "error": "⚠️",
                    "pending": "⏳"
                }.get(step_status, "❓")
                
                # Auto-expand first blocked step, otherwise collapse all
                auto_expand = (i == first_blocked_idx)
                
                with st.expander(f"Step {step_num}: {tool_name} {status_color} ({step_status.upper()})", expanded=auto_expand):
                    # Plain-language input summary
                    inputs = step.get("inputs", {})
                    emp_id = inputs.get("employee_id", "N/A")
                    user_role = inputs.get("user_role", "N/A")
                    st.write(f"**Input:** Checking employee #{emp_id} as role: {user_role}")
                    
                    # Raw inputs in collapsed expander
                    with st.expander("Show raw input", expanded=False):
                        st.json(inputs)
                    
                    if step_status == "blocked":
                        st.error(f"Blocked: {step.get('blocked_reason', 'No reason provided')}")
                    elif step_status == "error":
                        st.error(f"Error: {step.get('error', 'No error details')}")
                    elif step_status == "success":
                        output = step.get("output", {})
                        
                        # Human-readable summary based on tool type
                        if tool_name == "get_employee_profile":
                            job_role = output.get("JobRole", "N/A")
                            dept = output.get("Department", "N/A")
                            risk = output.get("risk_bucket", "N/A")
                            gap_count = output.get("total_skill_gap_count", "N/A")
                            st.write(f"**Result:** {job_role}, {dept} department, Risk: {risk}, {gap_count} skill gaps")
                        elif tool_name == "get_skills":
                            skill_count = output.get("skill_count", "N/A")
                            st.write(f"**Result:** Found {skill_count} current skills")
                        elif tool_name == "calculate_skill_gap":
                            gap_count = output.get("gap_count", "N/A")
                            avg_importance = output.get("avg_importance", "N/A")
                            st.write(f"**Result:** {gap_count} missing skills, avg importance: {avg_importance:.2f}")
                        elif tool_name == "recommend_courses":
                            rec_count = len(output.get("recommendations", []))
                            st.write(f"**Result:** {rec_count} course recommendations")
                        elif tool_name == "generate_learning_plan":
                            plan_summary = output.get("plan_summary", "N/A")
                            weeks = output.get("estimated_completion_weeks", "N/A")
                            st.write(f"**Result:** {plan_summary} (estimated {weeks} weeks)")
                        else:
                            st.write(f"**Result:** Tool executed successfully")
                        
                        # Full output in collapsed expander
                        with st.expander("Show raw output", expanded=False):
                            st.json(output)
                    else:
                        st.info(f"Status: {step_status}")
                        
        except AuthorizationError as exc:
            st.error(str(exc))
        except DatabaseConfigError:
            st.error("Database service is not configured.")
        except Exception:
            st.error("Agent workflow failed. Please try again later.")

with tab_account:
    st.subheader("Account & Password")
    st.caption("Changing your password immediately signs you out and invalidates all active tokens.")
    with st.form("change_password_form", clear_on_submit=True):
        cur_pw = st.text_input("Current password", type="password", key="chg_cur_pw")
        new_pw = st.text_input("New password", type="password", key="chg_new_pw")
        confirm_pw = st.text_input("Confirm new password", type="password", key="chg_confirm_pw")
        pw_submit = st.form_submit_button("Change password", type="primary")
    if pw_submit:
        try:
            account_ui.change_password_ui(
                st.session_state,
                current_principal,
                current_password=cur_pw,
                new_password=new_pw,
                confirm_password=confirm_pw,
            )
            st.success("Password changed. Redirecting to sign in...")
            st.rerun()
        except Exception as exc:
            st.error(account_ui.safe_error_message(exc))

if tab_admin is not None:
    with tab_admin:
        st.subheader("User Management (HR Admin)")
        st.caption("Roles cannot be edited here. One-time tokens are shown only once on creation.")

        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            role_filter = st.selectbox("Role filter", ["All", "hr_admin", "manager", "employee"])
        with filter_col2:
            status_filter = st.selectbox("Status filter", ["All", "Active", "Inactive"])
        with filter_col3:
            page_num = st.number_input("Page", min_value=1, value=1, step=1)
        page_size = 25
        role_arg = None if role_filter == "All" else role_filter
        active_arg = None if status_filter == "All" else (status_filter == "Active")

        try:
            listing = account_ui.list_users_ui(
                current_principal,
                limit=page_size,
                offset=(int(page_num) - 1) * page_size,
                role=role_arg,
                is_active=active_arg,
            )
            users = listing.get("items", [])
            st.caption(f"Showing {len(users)} of {listing.get('total', 0)} accounts")
            if users:
                st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)
            else:
                st.info("No matching user accounts found.")
        except Exception as exc:
            st.error(account_ui.safe_error_message(exc))
            users = []

        st.divider()
        st.markdown("#### Invite Employee or Manager")
        with st.form("admin_invite_form", clear_on_submit=True):
            inv_col1, inv_col2 = st.columns(2)
            with inv_col1:
                new_username = st.text_input("Username")
                new_role = st.selectbox("Role", ["employee", "manager"])
                new_email = st.text_input("Email (optional)")
            with inv_col2:
                new_dept = st.text_input("Department (optional)")
                new_emp_id_raw = st.text_input("Employee ID (optional integer)")
                new_ttl = st.number_input("Expiry (hours)", min_value=1, max_value=336, value=72, step=1)
            invite_submit = st.form_submit_button("Create invitation", type="primary")
        if invite_submit:
            try:
                parsed_emp_id = account_ui.parse_optional_employee_id(new_emp_id_raw)
                created = account_ui.invite_user_ui(
                    current_principal,
                    username=new_username,
                    role=new_role,
                    email=new_email.strip() or None,
                    employee_id=parsed_emp_id,
                    department=new_dept.strip() or None,
                    expires_in_hours=int(new_ttl),
                )
                st.success(f"Invitation created for '{created['user']['username']}'.")
                st.warning("Copy this one-time invitation token now and deliver it securely. It will not be shown again.")
                st.code(created["invite_token"], language=None)
                st.caption(f"Expires at: {created['expires_at']}")
            except Exception as exc:
                st.error(account_ui.safe_error_message(exc))

        if users:
            st.divider()
            st.markdown("#### Manage Existing Account")
            user_choices = {f"{u['username']} (#{u['id']} — {u['role']})": u for u in users}
            selected_label = st.selectbox("Select account", list(user_choices.keys()))
            selected_user = user_choices[selected_label]
            selected_id = int(selected_user["id"])

            with st.form("admin_edit_user_form"):
                edit_email = st.text_input("Email", value=selected_user.get("email") or "")
                edit_dept = st.text_input("Department", value=selected_user.get("department") or "")
                edit_emp_raw = st.text_input(
                    "Employee ID (blank to unlink)",
                    value=str(selected_user["employee_id"]) if selected_user.get("employee_id") is not None else "",
                )
                edit_submit = st.form_submit_button("Save profile changes")
            if edit_submit:
                try:
                    parsed_edit_emp = account_ui.parse_optional_employee_id(edit_emp_raw)
                    account_ui.update_user_ui(
                        current_principal,
                        selected_id,
                        email=edit_email.strip() or None,
                        department=edit_dept.strip() or None,
                        employee_id=parsed_edit_emp,
                    )
                    st.success("Account updated.")
                    st.rerun()
                except Exception as exc:
                    st.error(account_ui.safe_error_message(exc))

            act_col1, act_col2, act_col3 = st.columns(3)
            with act_col1:
                if selected_user.get("is_active"):
                    if st.button("Deactivate account", key=f"deact_{selected_id}"):
                        try:
                            account_ui.set_user_active_ui(current_principal, selected_id, is_active=False)
                            st.success("Account deactivated.")
                            st.rerun()
                        except Exception as exc:
                            st.error(account_ui.safe_error_message(exc))
                else:
                    if st.button("Activate account", key=f"act_{selected_id}"):
                        try:
                            account_ui.set_user_active_ui(current_principal, selected_id, is_active=True)
                            st.success("Account activated.")
                            st.rerun()
                        except Exception as exc:
                            st.error(account_ui.safe_error_message(exc))
            with act_col2:
                reset_ttl = st.number_input("Reset expiry (h)", min_value=1, max_value=72, value=1, step=1, key=f"rttl_{selected_id}")
            with act_col3:
                if st.button("Issue password reset token", key=f"rst_{selected_id}"):
                    try:
                        reset_out = account_ui.request_password_reset_ui(
                            current_principal,
                            selected_id,
                            expires_in_hours=int(reset_ttl),
                        )
                        st.warning("Copy this one-time password reset token now and deliver it securely. It will not be shown again.")
                        st.code(reset_out["reset_token"], language=None)
                        st.caption(f"Expires at: {reset_out['expires_at']}")
                    except Exception as exc:
                        st.error(account_ui.safe_error_message(exc))

            if selected_user.get("role") == "manager":
                st.markdown("##### Manager-to-Employee Assignments")
                current_assigned = selected_user.get("managed_employee_ids", [])
                st.caption(f"Currently assigned employee IDs: {current_assigned or 'None'}")
                asg_col1, asg_col2 = st.columns(2)
                with asg_col1:
                    add_emp_id = st.number_input("Assign employee ID", min_value=1, step=1, key=f"add_asg_{selected_id}")
                    if st.button("Assign", key=f"btn_add_asg_{selected_id}"):
                        try:
                            account_ui.assign_manager_employee_ui(
                                current_principal,
                                manager_user_id=selected_id,
                                employee_id=int(add_emp_id),
                            )
                            st.success(f"Assigned employee #{int(add_emp_id)}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(account_ui.safe_error_message(exc))
                with asg_col2:
                    if current_assigned:
                        rm_emp_id = st.selectbox("Remove employee ID", current_assigned, key=f"rm_asg_{selected_id}")
                        if st.button("Remove", key=f"btn_rm_asg_{selected_id}"):
                            try:
                                account_ui.remove_manager_employee_ui(
                                    current_principal,
                                    manager_user_id=selected_id,
                                    employee_id=int(rm_emp_id),
                                )
                                st.success(f"Removed employee #{int(rm_emp_id)}.")
                                st.rerun()
                            except Exception as exc:
                                st.error(account_ui.safe_error_message(exc))
