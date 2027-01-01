import pandas as pd
from typing import Dict, Any, List, Annotated, Optional
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from typing_extensions import TypedDict

# Import existing services
from app.security.auth import Principal
from app.security.rbac import TOOL_PERMISSIONS, require_employee_access
from app.services import skill_gap_service, recommendation_service, attrition_service

DEFAULT_MAX_ITERATIONS = 5

# Define the state for the agent
class AgentState(TypedDict, total=False):
    messages: Annotated[List[Any], add_messages]
    employee_id: int
    context: Dict[str, Any]
    iteration_count: int
    max_iterations: int

# Tool authorization layer - enforced OUTSIDE the LLM
class ToolAuthorizer:
    """Authorizes tool execution based on centralized RBAC rules."""

    # Permission matrix sourced from app.security.rbac.TOOL_PERMISSIONS
    PERMISSIONS = {tool_name: sorted(roles) for tool_name, roles in TOOL_PERMISSIONS.items()}

    @staticmethod
    def authorize(tool_name: str, user_role: str = "employee") -> bool:
        """Check if a user role is authorized to use a tool."""
        allowed = TOOL_PERMISSIONS.get(tool_name)
        if not allowed:
            return False
        return user_role in allowed

# Tool implementations with inline authorization
@tool
def get_employee_profile(employee_id: int, user_role: str = "hr_admin") -> Dict[str, Any]:
    """Get the complete profile for an employee including demographics, risk, and engagement."""
    if not ToolAuthorizer.authorize("get_employee_profile", user_role):
        raise PermissionError(f"User role '{user_role}' is not authorized to use tool 'get_employee_profile'")
    
    profile = attrition_service.get_employee_intelligence(employee_id)
    if profile is None:
        return {"error": f"Employee {employee_id} not found"}
    return profile

@tool
def get_skills(employee_id: int, user_role: str = "hr_admin") -> Dict[str, Any]:
    """Get the current skills possessed by an employee."""
    if not ToolAuthorizer.authorize("get_skills", user_role):
        raise PermissionError(f"User role '{user_role}' is not authorized to use tool 'get_skills'")
    
    employee_skills = pd.read_csv("data/processed/employee_skills.csv")
    emp_skills = employee_skills[employee_skills["employee_id"] == employee_id]
    
    if emp_skills.empty:
        return {"error": f"No skills found for employee {employee_id}"}
    
    return {
        "employee_id": employee_id,
        "skills": emp_skills["current_skill"].tolist(),
        "skill_count": len(emp_skills)
    }

@tool
def get_role_requirements(employee_id: int, user_role: str = "hr_admin") -> Dict[str, Any]:
    """Get the role requirements for an employee's current role."""
    if not ToolAuthorizer.authorize("get_role_requirements", user_role):
        raise PermissionError(f"User role '{user_role}' is not authorized to use tool 'get_role_requirements'")
    
    # Get employee's role
    employees = pd.read_csv("data/processed/employees.csv")
    emp = employees[employees["EmployeeNumber"] == employee_id]
    
    if emp.empty:
        return {"error": f"Employee {employee_id} not found"}
    
    job_role = emp.iloc[0]["JobRole"]
    
    # Get role skills from the role_skills file (which uses O*NET titles, not JobRole)
    # For now, return a simplified response since the mapping is complex
    role_skills = pd.read_csv("data/processed/role_skills.csv")
    
    return {
        "employee_id": employee_id,
        "job_role": job_role,
        "note": "Role skills are mapped via O*NET titles, not directly via JobRole",
        "total_role_skills_available": len(role_skills),
        "skill_types": role_skills["Skill Type"].unique().tolist()
    }

@tool
def calculate_skill_gap(employee_id: int, user_role: str = "hr_admin") -> Dict[str, Any]:
    """Calculate the skill gap between an employee's current skills and role requirements."""
    if not ToolAuthorizer.authorize("calculate_skill_gap", user_role):
        raise PermissionError(f"User role '{user_role}' is not authorized to use tool 'calculate_skill_gap'")
    
    skill_gaps = pd.read_csv("data/processed/employee_skill_gaps.csv")
    emp_gaps = skill_gaps[skill_gaps["employee_id"] == employee_id]
    
    if emp_gaps.empty:
        return {"error": f"No skill gaps found for employee {employee_id}"}
    
    return {
        "employee_id": employee_id,
        "missing_skills": emp_gaps["missing_skill"].tolist(),
        "gap_count": len(emp_gaps),
        "avg_importance": emp_gaps["importance_score"].mean()
    }

@tool
def recommend_courses(employee_id: int, user_role: str = "hr_admin") -> Dict[str, Any]:
    """Get course recommendations for an employee based on their skill gaps."""
    if not ToolAuthorizer.authorize("recommend_courses", user_role):
        raise PermissionError(f"User role '{user_role}' is not authorized to use tool 'recommend_courses'")
    
    recommendations = pd.read_csv("data/processed/employee_course_recommendations_v3.csv")
    emp_recs = recommendations[recommendations["employee_id"] == employee_id]
    
    if emp_recs.empty:
        return {"error": f"No recommendations found for employee {employee_id}"}
    
    # Sort by rank
    emp_recs = emp_recs.sort_values("rank")
    
    return {
        "employee_id": employee_id,
        "recommendations": [
            {
                "rank": row["rank"],
                "course": row["recommended_course"],
                "target_skill": row["target_skill"],
                "cosine_score": row["cosine_score"]
            }
            for _, row in emp_recs.iterrows()
        ]
    }

@tool
def generate_learning_plan(employee_id: int, user_role: str = "hr_admin") -> Dict[str, Any]:
    """Generate a structured learning plan based on skill gaps and recommendations."""
    if not ToolAuthorizer.authorize("generate_learning_plan", user_role):
        raise PermissionError(f"User role '{user_role}' is not authorized to use tool 'generate_learning_plan'")
    
    # Get skill gaps directly (not using the tool wrapper)
    skill_gaps = pd.read_csv("data/processed/employee_skill_gaps.csv")
    emp_gaps = skill_gaps[skill_gaps["employee_id"] == employee_id]
    
    if emp_gaps.empty:
        return {"error": f"No skill gaps found for employee {employee_id}"}
    
    gaps_data = {
        "employee_id": employee_id,
        "missing_skills": emp_gaps["missing_skill"].tolist(),
        "gap_count": len(emp_gaps),
        "avg_importance": emp_gaps["importance_score"].mean()
    }
    
    # Get recommendations directly (not using the tool wrapper)
    recommendations = pd.read_csv("data/processed/employee_course_recommendations_v3.csv")
    emp_recs = recommendations[recommendations["employee_id"] == employee_id]
    
    if emp_recs.empty:
        return {"error": f"No recommendations found for employee {employee_id}"}
    
    # Sort by rank
    emp_recs = emp_recs.sort_values("rank")
    
    recs_data = {
        "employee_id": employee_id,
        "recommendations": [
            {
                "rank": row["rank"],
                "course": row["recommended_course"],
                "target_skill": row["target_skill"],
                "cosine_score": row["cosine_score"]
            }
            for _, row in emp_recs.iterrows()
        ]
    }
    
    # Create a prioritized learning plan
    learning_plan = {
        "employee_id": employee_id,
        "priority_gaps": gaps_data["missing_skills"][:5],  # Top 5 gaps
        "recommended_courses": recs_data["recommendations"],
        "estimated_completion_weeks": len(recs_data["recommendations"]) * 2,
        "plan_summary": f"Focus on closing {gaps_data['gap_count']} skill gaps through {len(recs_data['recommendations'])} recommended courses"
    }
    
    return learning_plan

# Create the tool list
tools = [
    get_employee_profile,
    get_skills,
    get_role_requirements,
    calculate_skill_gap,
    recommend_courses,
    generate_learning_plan,
]

# Create tool node (retained for compatibility) and lookup map
tool_node = ToolNode(tools)
TOOLS_BY_NAME = {t.name: t for t in tools}


def _extract_message_text(message: Any) -> str:
    """Safely extract lowercase text content from a dict or LangChain message."""
    if isinstance(message, dict):
        return str(message.get("content", "")).lower()
    content = getattr(message, "content", None)
    if content is None:
        return str(message).lower()
    return str(content).lower()


def _is_tool_message(message: Any) -> bool:
    """Return True if message represents a completed tool response."""
    if isinstance(message, ToolMessage):
        return True
    if isinstance(message, dict):
        return message.get("role") == "tool" or message.get("type") == "tool"
    return False


def _select_tool_name(query: str, requested_tool: Optional[str] = None) -> str:
    """Rule-based keyword router (NOT an LLM) selecting a tool name from the query."""
    if requested_tool is not None:
        return str(requested_tool)
    if "profile" in query or "information" in query:
        return "get_employee_profile"
    if "skills" in query and "current" in query:
        return "get_skills"
    if "role" in query or "requirements" in query:
        return "get_role_requirements"
    if "gap" in query or "missing" in query:
        return "calculate_skill_gap"
    if "recommend" in query or "course" in query:
        return "recommend_courses"
    if "plan" in query or "learning" in query:
        return "generate_learning_plan"
    return "generate_learning_plan"


# Simple agent nodes (deterministic keyword router - not an LLM)
def agent_node(state: AgentState) -> Dict[str, Any]:
    """Decide whether to emit a single tool call or terminate the workflow."""
    if not isinstance(state, dict):
        return {
            "messages": [AIMessage(content="Stopped: invalid agent state.")],
            "iteration_count": 0,
        }

    messages = state.get("messages") or []
    if not isinstance(messages, list):
        return {
            "messages": [AIMessage(content="Stopped: malformed messages state.")],
            "iteration_count": 0,
        }

    context = state.get("context")
    if not isinstance(context, dict):
        context = {}

    user_role = context.get("user_role", "hr_admin")
    raw_max = state.get("max_iterations", context.get("max_iterations", DEFAULT_MAX_ITERATIONS))
    try:
        max_iterations = int(raw_max)
    except (TypeError, ValueError):
        max_iterations = DEFAULT_MAX_ITERATIONS
    max_iterations = max(0, max_iterations)

    try:
        iteration_count = int(state.get("iteration_count", 0))
    except (TypeError, ValueError):
        iteration_count = 0

    # Terminate cleanly after a tool response (success or error) to prevent loops/retries
    if messages and _is_tool_message(messages[-1]):
        last_tool_msg = messages[-1]
        tool_name = (
            getattr(last_tool_msg, "name", None)
            or (last_tool_msg.get("name") if isinstance(last_tool_msg, dict) else None)
            or "tool"
        )
        tool_status = (
            getattr(last_tool_msg, "status", None)
            or (last_tool_msg.get("status") if isinstance(last_tool_msg, dict) else None)
        )
        tool_content = (
            getattr(last_tool_msg, "content", None)
            if not isinstance(last_tool_msg, dict)
            else last_tool_msg.get("content", "")
        )
        if tool_status == "error":
            return {
                "messages": [
                    AIMessage(content=f"Workflow stopped after tool error in '{tool_name}': {tool_content}")
                ]
            }
        return {
            "messages": [
                AIMessage(content=f"Completed '{tool_name}' successfully.")
            ]
        }

    # Enforce maximum iterations guard
    if iteration_count >= max_iterations:
        return {
            "messages": [
                AIMessage(
                    content=f"Stopped: maximum iteration limit ({max_iterations}) reached."
                )
            ]
        }

    # Require a valid non-empty query
    if not messages:
        return {
            "messages": [AIMessage(content="Stopped: no input message provided.")]
        }

    employee_id = state.get("employee_id")
    if not isinstance(employee_id, int) or isinstance(employee_id, bool) or employee_id <= 0:
        return {
            "messages": [AIMessage(content="Stopped: valid positive integer employee_id is required.")]
        }

    query = _extract_message_text(messages[-1])
    if not query.strip():
        return {
            "messages": [AIMessage(content="Stopped: empty query provided.")]
        }

    requested_tool = context.get("requested_tool")
    tool_name = _select_tool_name(query, requested_tool=requested_tool)

    if tool_name not in TOOLS_BY_NAME:
        return {
            "messages": [
                AIMessage(content=f"Stopped: invalid tool name '{tool_name}'.")
            ]
        }

    call_id = f"tool_call_{iteration_count + 1}"
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": tool_name,
                    "args": {"employee_id": employee_id, "user_role": user_role},
                    "id": call_id,
                }],
            )
        ]
    }


def execute_tools_node(state: AgentState) -> Dict[str, Any]:
    """Execute requested tool calls with error handling and iteration counting."""
    messages = state.get("messages") or []
    last_message = messages[-1] if messages else None
    tool_calls = getattr(last_message, "tool_calls", None) or []

    try:
        iteration_count = int(state.get("iteration_count", 0))
    except (TypeError, ValueError):
        iteration_count = 0

    responses: List[ToolMessage] = []
    for call in tool_calls:
        name = call.get("name", "")
        args = call.get("args", {})
        call_id = call.get("id", f"tool_call_{iteration_count + 1}")

        tool_fn = TOOLS_BY_NAME.get(name)
        if tool_fn is None:
            responses.append(
                ToolMessage(
                    content=f"Error: unknown tool '{name}'",
                    name=name or "unknown",
                    tool_call_id=call_id,
                    status="error",
                )
            )
            continue

        try:
            output = tool_fn.invoke(args)
            responses.append(
                ToolMessage(
                    content=str(output),
                    name=name,
                    tool_call_id=call_id,
                    status="success",
                )
            )
        except Exception as exc:
            responses.append(
                ToolMessage(
                    content=f"Error executing '{name}': {exc}",
                    name=name,
                    tool_call_id=call_id,
                    status="error",
                )
            )

    return {
        "messages": responses,
        "iteration_count": iteration_count + 1,
    }


def should_continue(state: AgentState) -> str:
    """Route to tools only when the latest message contains tool calls and budget remains."""
    messages = state.get("messages") or []
    if not messages:
        return END

    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", None)
    if not tool_calls:
        return END

    try:
        iteration_count = int(state.get("iteration_count", 0))
        max_iterations = int(state.get("max_iterations", DEFAULT_MAX_ITERATIONS))
    except (TypeError, ValueError):
        return END

    if iteration_count >= max_iterations:
        return END

    return "tools"


# Build the graph
def build_agentic_graph():
    """Build the LangGraph orchestrator with governed tool-calling and bounded loops."""
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", execute_tools_node)

    workflow.set_entry_point("agent")

    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile()

# Global graph instance
_agentic_graph = None

def get_agentic_graph():
    """Get or create the agentic graph singleton."""
    global _agentic_graph
    if _agentic_graph is None:
        _agentic_graph = build_agentic_graph()
    return _agentic_graph


def _run_workforce_check_impl(employee_id: int, user_role: str = "hr_admin") -> Dict[str, Any]:
    """Execute the governed workforce-check workflow and return a structured trace."""
    logger = None
    try:
        from app.utils.logging_config import get_logger

        logger = get_logger()
        logger.info("Workforce check requested for employee_id=%s by user_role=%s", employee_id, user_role)

        from app.services.agentic_service import (
            get_employee_profile,
            get_skills,
            calculate_skill_gap,
            recommend_courses,
            generate_learning_plan,
            ToolAuthorizer,
        )

        trace = []

        # Step 1: get_employee_profile
        step_1 = {
            "step": 1,
            "tool": "get_employee_profile",
            "inputs": {"employee_id": employee_id, "user_role": user_role},
            "status": "pending",
        }
        if ToolAuthorizer.authorize("get_employee_profile", user_role):
            try:
                result = get_employee_profile.invoke({"employee_id": employee_id, "user_role": user_role})
                step_1["output"] = result
                step_1["status"] = "success"
            except Exception as e:
                step_1["status"] = "error"
                step_1["error"] = str(e)
        else:
            step_1["status"] = "blocked"
            step_1["blocked_reason"] = (
                f"User role '{user_role}' is not authorized to use tool 'get_employee_profile'"
            )
        trace.append(step_1)

        # Step 2: get_skills
        step_2 = {
            "step": 2,
            "tool": "get_skills",
            "inputs": {"employee_id": employee_id, "user_role": user_role},
            "status": "pending",
        }
        if ToolAuthorizer.authorize("get_skills", user_role):
            try:
                result = get_skills.invoke({"employee_id": employee_id, "user_role": user_role})
                step_2["output"] = result
                step_2["status"] = "success"
            except Exception as e:
                step_2["status"] = "error"
                step_2["error"] = str(e)
        else:
            step_2["status"] = "blocked"
            step_2["blocked_reason"] = f"User role '{user_role}' is not authorized to use tool 'get_skills'"
        trace.append(step_2)

        # Step 3: calculate_skill_gap
        step_3 = {
            "step": 3,
            "tool": "calculate_skill_gap",
            "inputs": {"employee_id": employee_id, "user_role": user_role},
            "status": "pending",
        }
        if ToolAuthorizer.authorize("calculate_skill_gap", user_role):
            try:
                result = calculate_skill_gap.invoke({"employee_id": employee_id, "user_role": user_role})
                step_3["output"] = result
                step_3["status"] = "success"
            except Exception as e:
                step_3["status"] = "error"
                step_3["error"] = str(e)
        else:
            step_3["status"] = "blocked"
            step_3["blocked_reason"] = (
                f"User role '{user_role}' is not authorized to use tool 'calculate_skill_gap'"
            )
        trace.append(step_3)

        # Step 4: recommend_courses
        step_4 = {
            "step": 4,
            "tool": "recommend_courses",
            "inputs": {"employee_id": employee_id, "user_role": user_role},
            "status": "pending",
        }
        if ToolAuthorizer.authorize("recommend_courses", user_role):
            try:
                result = recommend_courses.invoke({"employee_id": employee_id, "user_role": user_role})
                step_4["output"] = result
                step_4["status"] = "success"
            except Exception as e:
                step_4["status"] = "error"
                step_4["error"] = str(e)
        else:
            step_4["status"] = "blocked"
            step_4["blocked_reason"] = (
                f"User role '{user_role}' is not authorized to use tool 'recommend_courses'"
            )
        trace.append(step_4)

        # Step 5: generate_learning_plan
        step_5 = {
            "step": 5,
            "tool": "generate_learning_plan",
            "inputs": {"employee_id": employee_id, "user_role": user_role},
            "status": "pending",
        }
        if ToolAuthorizer.authorize("generate_learning_plan", user_role):
            try:
                result = generate_learning_plan.invoke({"employee_id": employee_id, "user_role": user_role})
                step_5["output"] = result
                step_5["status"] = "success"
            except Exception as e:
                step_5["status"] = "error"
                step_5["error"] = str(e)
        else:
            step_5["status"] = "blocked"
            step_5["blocked_reason"] = (
                f"User role '{user_role}' is not authorized to use tool 'generate_learning_plan'"
            )
        trace.append(step_5)

        return {
            "employee_id": employee_id,
            "user_role": user_role,
            "trace": trace,
            "summary": {
                "total_steps": 5,
                "successful_steps": len([s for s in trace if s["status"] == "success"]),
                "blocked_steps": len([s for s in trace if s["status"] == "blocked"]),
                "error_steps": len([s for s in trace if s["status"] == "error"]),
            },
        }
    except Exception as e:
        if logger is not None:
            logger.exception("Workforce check failed")
        raise


def run_workforce_check_db(
    employee_id: int,
    principal: Principal,
    db: Any,
) -> Dict[str, Any]:
    """Execute the 5-step governed workforce check backed by SQLAlchemy repositories.

    Role and employee-level scope are ALWAYS derived from `principal`.
    """
    from app.repositories import course_repo, employee_repo, skill_repo

    require_employee_access(principal, employee_id)
    effective_role = principal.role
    trace = []

    def _blocked(step_num: int, tool_name: str) -> Dict[str, Any]:
        return {
            "step": step_num,
            "tool": tool_name,
            "inputs": {"employee_id": employee_id, "user_role": effective_role},
            "status": "blocked",
            "blocked_reason": (
                f"User role '{effective_role}' is not authorized to use tool '{tool_name}'"
            ),
        }

    # Step 1: get_employee_profile
    if ToolAuthorizer.authorize("get_employee_profile", effective_role):
        try:
            profile = attrition_service.get_employee_intelligence_db(db, employee_id, principal)
            output = profile if profile is not None else {"error": f"Employee {employee_id} not found"}
            trace.append({
                "step": 1,
                "tool": "get_employee_profile",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "success",
                "output": output,
            })
        except Exception:
            trace.append({
                "step": 1,
                "tool": "get_employee_profile",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "error",
                "error": "Internal step error.",
            })
    else:
        trace.append(_blocked(1, "get_employee_profile"))

    # Step 2: get_skills
    if ToolAuthorizer.authorize("get_skills", effective_role):
        try:
            skills = skill_repo.get_employee_skills(db, employee_id, principal)
            if not skills:
                output = {"error": f"No skills found for employee {employee_id}"}
            else:
                output = {
                    "employee_id": employee_id,
                    "skills": [s.skill.name for s in skills],
                    "skill_count": len(skills),
                }
            trace.append({
                "step": 2,
                "tool": "get_skills",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "success",
                "output": output,
            })
        except Exception:
            trace.append({
                "step": 2,
                "tool": "get_skills",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "error",
                "error": "Internal step error.",
            })
    else:
        trace.append(_blocked(2, "get_skills"))

    # Step 3: calculate_skill_gap
    gaps_data = None
    if ToolAuthorizer.authorize("calculate_skill_gap", effective_role):
        try:
            gaps = skill_repo.get_employee_skill_gaps(db, employee_id, principal)
            if not gaps:
                output = {"error": f"No skill gaps found for employee {employee_id}"}
            else:
                avg_imp = sum(float(g.importance_score) for g in gaps) / len(gaps)
                gaps_data = {
                    "employee_id": employee_id,
                    "missing_skills": [g.skill.name for g in gaps],
                    "gap_count": len(gaps),
                    "avg_importance": avg_imp,
                }
                output = gaps_data
            trace.append({
                "step": 3,
                "tool": "calculate_skill_gap",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "success",
                "output": output,
            })
        except Exception:
            trace.append({
                "step": 3,
                "tool": "calculate_skill_gap",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "error",
                "error": "Internal step error.",
            })
    else:
        trace.append(_blocked(3, "calculate_skill_gap"))

    # Step 4: recommend_courses
    recs_data = None
    if ToolAuthorizer.authorize("recommend_courses", effective_role):
        try:
            recs = course_repo.get_employee_recommendations(db, employee_id, principal)
            if not recs:
                output = {"error": f"No recommendations found for employee {employee_id}"}
            else:
                recs_data = {
                    "employee_id": employee_id,
                    "recommendations": [
                        {
                            "rank": r.rank,
                            "course": r.course.course_title,
                            "target_skill": r.target_skill,
                            "cosine_score": float(r.cosine_score),
                        }
                        for r in recs
                    ],
                }
                output = recs_data
            trace.append({
                "step": 4,
                "tool": "recommend_courses",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "success",
                "output": output,
            })
        except Exception:
            trace.append({
                "step": 4,
                "tool": "recommend_courses",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "error",
                "error": "Internal step error.",
            })
    else:
        trace.append(_blocked(4, "recommend_courses"))

    # Step 5: generate_learning_plan
    if ToolAuthorizer.authorize("generate_learning_plan", effective_role):
        try:
            if gaps_data is None:
                output = {"error": f"No skill gaps found for employee {employee_id}"}
            elif recs_data is None:
                output = {"error": f"No recommendations found for employee {employee_id}"}
            else:
                output = {
                    "employee_id": employee_id,
                    "priority_gaps": gaps_data["missing_skills"][:5],
                    "recommended_courses": recs_data["recommendations"],
                    "estimated_completion_weeks": len(recs_data["recommendations"]) * 2,
                    "plan_summary": (
                        f"Focus on closing {gaps_data['gap_count']} skill gaps through "
                        f"{len(recs_data['recommendations'])} recommended courses"
                    ),
                }
            trace.append({
                "step": 5,
                "tool": "generate_learning_plan",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "success",
                "output": output,
            })
        except Exception:
            trace.append({
                "step": 5,
                "tool": "generate_learning_plan",
                "inputs": {"employee_id": employee_id, "user_role": effective_role},
                "status": "error",
                "error": "Internal step error.",
            })
    else:
        trace.append(_blocked(5, "generate_learning_plan"))

    return {
        "employee_id": employee_id,
        "user_role": effective_role,
        "trace": trace,
        "summary": {
            "total_steps": 5,
            "successful_steps": len([s for s in trace if s["status"] == "success"]),
            "blocked_steps": len([s for s in trace if s["status"] == "blocked"]),
            "error_steps": len([s for s in trace if s["status"] == "error"]),
        },
    }


def run_workforce_check(
    employee_id: int,
    user_role: Optional[str] = None,
    principal: Optional[Principal] = None,
) -> Dict[str, Any]:
    """Execute the governed workforce-check workflow.

    When a verified `principal` is provided, the effective role is ALWAYS
    derived from `principal.role` (ignoring any supplied `user_role`) and
    employee-level access scope is enforced server-side.
    """
    if principal is not None:
        require_employee_access(principal, employee_id)
        effective_role = principal.role
    else:
        effective_role = user_role or "employee"
    return _run_workforce_check_impl(employee_id, effective_role)

def run_agentic_workflow(
    employee_id: int,
    query: str,
    user_role: Optional[str] = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    principal: Optional[Principal] = None,
) -> Dict[str, Any]:
    """
    Run the bounded agentic workflow for an employee query.

    When `principal` is provided, role and employee scope are enforced from the
    verified principal (ignoring any caller-supplied `user_role`). Without a
    principal, execution fails closed to the least-privileged `employee` role.
    """
    if principal is not None:
        require_employee_access(principal, employee_id)
        effective_role = principal.role
    else:
        effective_role = user_role or "employee"

    graph = get_agentic_graph()

    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "employee_id": employee_id,
        "context": {"user_role": effective_role},
        "iteration_count": 0,
        "max_iterations": max_iterations,
    }

    result = graph.invoke(initial_state)

    return result
