from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.services import agentic_service


def test_agent_graph_terminates_after_successful_tool_execution():
    result = agentic_service.run_agentic_workflow(
        employee_id=1,
        query="Show employee profile",
        user_role="hr_admin",
    )

    messages = result["messages"]
    assert result["iteration_count"] == 1
    assert any(isinstance(m, ToolMessage) and m.status == "success" for m in messages)
    last_message = messages[-1]
    assert isinstance(last_message, AIMessage)
    assert not last_message.tool_calls
    assert "Completed 'get_employee_profile' successfully." in last_message.content


def test_agent_graph_enforces_max_iterations():
    result = agentic_service.run_agentic_workflow(
        employee_id=1,
        query="Show employee profile",
        user_role="hr_admin",
        max_iterations=0,
    )

    assert result["iteration_count"] == 0
    last_message = result["messages"][-1]
    assert isinstance(last_message, AIMessage)
    assert not last_message.tool_calls
    assert "maximum iteration limit" in last_message.content.lower()


def test_agent_graph_handles_tool_execution_failure_without_retries():
    result = agentic_service.run_agentic_workflow(
        employee_id=1,
        query="Calculate skill gap",
        user_role="employee",
    )

    messages = result["messages"]
    assert result["iteration_count"] == 1
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].status == "error"
    assert "not authorized" in tool_msgs[0].content.lower()
    last_message = messages[-1]
    assert isinstance(last_message, AIMessage)
    assert not last_message.tool_calls
    assert "tool error" in last_message.content.lower()


def test_agent_graph_rejects_invalid_tool_name():
    graph = agentic_service.build_agentic_graph()
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Run unknown")],
            "employee_id": 1,
            "context": {"user_role": "hr_admin", "requested_tool": "nonexistent_tool"},
            "iteration_count": 0,
            "max_iterations": 3,
        }
    )

    assert result["iteration_count"] == 0
    last_message = result["messages"][-1]
    assert isinstance(last_message, AIMessage)
    assert not last_message.tool_calls
    assert "invalid tool name" in last_message.content.lower()


def test_agent_node_handles_empty_or_malformed_state():
    empty_res = agentic_service.agent_node({})
    assert isinstance(empty_res["messages"][-1], AIMessage)
    assert not empty_res["messages"][-1].tool_calls

    malformed_res = agentic_service.agent_node({"messages": "not-a-list"})
    assert isinstance(malformed_res["messages"][-1], AIMessage)
    assert not malformed_res["messages"][-1].tool_calls

    invalid_id_res = agentic_service.agent_node(
        {"messages": [HumanMessage(content="profile")], "employee_id": 0, "context": {}}
    )
    assert isinstance(invalid_id_res["messages"][-1], AIMessage)
    assert not invalid_id_res["messages"][-1].tool_calls

    empty_query_res = agentic_service.agent_node(
        {"messages": [HumanMessage(content="   ")], "employee_id": 1, "context": {}}
    )
    assert isinstance(empty_query_res["messages"][-1], AIMessage)
    assert not empty_query_res["messages"][-1].tool_calls


def test_should_continue_stops_when_max_iterations_reached():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "get_skills", "args": {"employee_id": 1}, "id": "tc_1"}],
            )
        ],
        "iteration_count": 2,
        "max_iterations": 2,
    }
    assert agentic_service.should_continue(state) == agentic_service.END


def test_workforce_check_preserves_role_governance():
    admin_result = agentic_service.run_workforce_check(1, "hr_admin")
    assert admin_result["summary"]["total_steps"] == 5
    assert admin_result["summary"]["successful_steps"] == 5
    assert admin_result["summary"]["blocked_steps"] == 0

    emp_result = agentic_service.run_workforce_check(1, "employee")
    assert emp_result["summary"]["total_steps"] == 5
    assert emp_result["summary"]["blocked_steps"] == 2
