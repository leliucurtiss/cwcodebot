import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from local_ai_harness.app import create_app
from local_ai_harness.config import AppConfig, AuthConfig, ContextConfig, MaasConfig, ServerConfig, StorageConfig, WorkspaceConfig


class Gateway:
    def __init__(self, chunks: list[dict[str, Any]] | None = None, done: bool = True):
        self.payload: dict[str, Any] = {}
        self.chunks = chunks or []
        self.done = done

    async def chat_completion(self, payload):
        self.payload = payload
        return {"choices": [{"message": {"content": "hello", "tool_calls": [
            {"id": "call_1", "function": {"name": "read_file", "arguments": '{"path":"x"}'}}
        ]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}

    async def stream_chat_completion(self, payload):
        self.payload = payload
        data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in self.chunks)
        if self.done:
            data += "data: [DONE]\n\n"
        encoded = data.encode()
        for i in range(0, len(encoded), 13):
            yield encoded[i:i + 13]


def client_for(tmp_path: Path, gateway: Gateway) -> TestClient:
    config = AppConfig(
        server=ServerConfig(),
        maas=MaasConfig(base_url="http://maas.test/v1", api_key="", default_model="test"),
        auth=AuthConfig(),
        context=ContextConfig(),
        workspace=WorkspaceConfig(root=tmp_path),
        storage=StorageConfig(sqlite_path=tmp_path / "test.db"),
    )
    return TestClient(create_app(config=config, gateway=gateway))  # type: ignore[arg-type]


def test_responses_string_input_and_nonstream_output(tmp_path):
    gateway = Gateway()
    with client_for(tmp_path, gateway) as client:
        response = client.post("/v1/responses", json={"input": "hello", "max_output_tokens": 42})
    assert response.status_code == 200
    assert gateway.payload["messages"] == [{"role": "user", "content": "hello"}]
    assert gateway.payload["max_tokens"] == 42
    result = response.json()
    assert result["output"][0]["content"][0] == {"type": "output_text", "text": "hello", "annotations": []}
    assert result["output"][1]["call_id"] == "call_1"
    assert result["usage"]["input_tokens"] == 2
    assert result["usage"]["output_tokens"] == 3


def test_responses_stream_tools_and_followup_history(tmp_path):
    gateway = Gateway([
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read_", "arguments": '{"path":'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": '"x"}'}}]}, "finish_reason": "tool_calls"}]},
    ])
    with client_for(tmp_path, gateway) as client:
        response = client.post("/v1/responses", json={
            "stream": True,
            "instructions": "Be helpful.",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "read x"}]},
                {"type": "function_call", "call_id": "previous", "name": "read_file", "arguments": '{"path":"x"}'},
                {"type": "function_call_output", "call_id": "previous", "output": "contents"},
            ],
            "tools": [{"type": "function", "name": "read_file", "parameters": {"type": "object"}}],
        })
    assert response.status_code == 200
    assert gateway.payload["tools"][0]["function"]["name"] == "read_file"
    assert gateway.payload["messages"][2]["tool_calls"][0]["id"] == "previous"
    assert gateway.payload["messages"][3]["tool_call_id"] == "previous"
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] == "response.completed"
    item = events[-1]["response"]["output"][0]
    assert (item["type"], item["call_id"], item["name"], json.loads(item["arguments"])) == ("function_call", "call_1", "read_file", {"path": "x"})
    assert any(event["type"] == "response.output_item.done" and event["item"] == item for event in events)


def test_stream_text_and_truncated_stream(tmp_path):
    chunks = [{"choices": [{"delta": {"content": "hi"}}]}]
    with client_for(tmp_path, Gateway(chunks)) as client:
        response = client.post("/v1/responses", json={"stream": True, "input": "hi"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert next(event["delta"] for event in events if event["type"] == "response.output_text.delta") == "hi"
    assert events[-1]["response"]["output"][0]["content"][0]["text"] == "hi"
    with client_for(tmp_path, Gateway(chunks, done=False)) as client:
        response = client.post("/v1/responses", json={"stream": True, "input": "hi"})
    assert '"type": "response.failed"' in response.text
    assert '"type": "response.completed"' not in response.text


def test_responses_reject_unsupported_inputs(tmp_path):
    with client_for(tmp_path, Gateway()) as client:
        for body in [
            {"input": "hi", "tools": [{"type": "web_search"}]},
            {"input": "hi", "previous_response_id": "resp_old"},
            {"input": "hi", "store": True},
            {"input": "hi", "reasoning": {"effort": "invalid"}},
            {"input": "hi", "reasoning": {"context": "invalid"}},
            {"input": "hi", "reasoning": {"unsupported": True}},
            {"input": "hi", "reasoning": {"summary": "detailed"}},
            {"input": "hi", "include": ["message.input_image.image_url"]},
            {"input": "hi", "text": {"format": {"type": "json_object"}}},
            {"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "url"}]}]},
            {"input": "hi", "tool_choice": {"type": "unsupported"}},
        ]:
            assert client.post("/v1/responses", json=body).status_code == 400


def test_codex_reasoning_effort_is_forwarded(tmp_path):
    gateway = Gateway()
    with client_for(tmp_path, gateway) as client:
        response = client.post("/v1/responses", json={
            "input": "hi",
            "reasoning": {"effort": "low", "summary": "auto"},
            "include": ["reasoning.encrypted_content"],
        })
    assert response.status_code == 200
    assert gateway.payload["reasoning_effort"] == "low"
    assert "reasoning" not in gateway.payload
    assert "include" not in gateway.payload


def test_codex_extension_reasoning_context(tmp_path, caplog):
    gateway = Gateway()
    with client_for(tmp_path, gateway) as client:
        response = client.post("/v1/responses", json={
            "input": "hi",
            "reasoning": {"effort": "low", "context": "all_turns"},
            "include": ["reasoning.encrypted_content"],
        })
    assert response.status_code == 200
    assert gateway.payload["reasoning_effort"] == "low"
    assert "cannot provide reasoning summaries or encrypted reasoning" in caplog.text


def test_custom_tool_stream_and_history(tmp_path):
    arguments = json.dumps({"input": "*** Begin Patch\n*** End Patch"})
    gateway = Gateway([{"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "call_patch", "function": {"name": "apply_patch", "arguments": arguments}}
    ]}, "finish_reason": "tool_calls"}]}])
    with client_for(tmp_path, gateway) as client:
        response = client.post("/v1/responses", json={
            "stream": True,
            "input": [
                {"role": "user", "content": "edit"},
                {"type": "custom_tool_call", "name": "apply_patch", "call_id": "previous", "input": "patch"},
                {"type": "custom_tool_call_output", "call_id": "previous", "output": "done"},
            ],
            "tools": [{"type": "custom", "name": "apply_patch", "description": "Edit",
                       "format": {"type": "grammar", "syntax": "lark", "definition": "start: PATCH"}}],
        })
    assert response.status_code == 200
    assert gateway.payload["tools"][0]["function"]["parameters"]["properties"]["input"]["type"] == "string"
    assert "start: PATCH" in gateway.payload["tools"][0]["function"]["description"]
    assert json.loads(gateway.payload["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {"input": "patch"}
    assert gateway.payload["messages"][2]["tool_call_id"] == "previous"
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    item = events[-1]["response"]["output"][0]
    assert item["type"] == "custom_tool_call"
    assert item["call_id"] == "call_patch"
    assert item["input"] == "*** Begin Patch\n*** End Patch"
    assert any(event["type"] == "response.custom_tool_call_input.done" for event in events)


def test_additional_namespaced_tools_roundtrip(tmp_path):
    gateway = Gateway([{"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "call_new", "function": {"name": "functions__exec", "arguments": '{"input":"echo hi"}'}}
    ]}, "finish_reason": "tool_calls"}]}])
    with client_for(tmp_path, gateway) as client:
        response = client.post("/v1/responses", json={
            "stream": True,
            "input": [
                {"type": "additional_tools", "role": "developer", "tools": [{
                    "type": "namespace", "name": "functions", "tools": [
                        {"type": "custom", "name": "exec", "description": "Run a command"},
                        {"type": "function", "name": "wait", "parameters": {"type": "object"}},
                    ],
                }]},
                {"role": "user", "content": "run a command"},
                {"type": "custom_tool_call", "namespace": "functions", "name": "exec", "call_id": "old", "input": "pwd"},
                {"type": "custom_tool_call_output", "call_id": "old", "output": "/tmp"},
            ],
        })
    assert response.status_code == 200
    assert [tool["function"]["name"] for tool in gateway.payload["tools"]] == ["functions__exec", "functions__wait"]
    assert gateway.payload["messages"][1]["tool_calls"][0]["function"]["name"] == "functions__exec"
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    item = events[-1]["response"]["output"][0]
    assert (item["type"], item["namespace"], item["name"], item["input"]) == ("custom_tool_call", "functions", "exec", "echo hi")


def test_reject_ambiguous_namespaced_tools(tmp_path):
    with client_for(tmp_path, Gateway()) as client:
        response = client.post("/v1/responses", json={
            "input": [{"role": "user", "content": "hi"}, {
                "type": "additional_tools", "role": "developer", "tools": [{
                    "type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "run"}],
                }],
            }],
            "tools": [{"type": "function", "name": "ns__run"}],
        })
    assert response.status_code == 400


def test_namespaced_function_call_nonstream(tmp_path):
    class NamespaceGateway(Gateway):
        async def chat_completion(self, payload):
            self.payload = payload
            return {"choices": [{"message": {"tool_calls": [
                {"id": "call_wait", "function": {"name": "functions__wait", "arguments": "{}"}}
            ]}, "finish_reason": "tool_calls"}]}

    gateway = NamespaceGateway()
    with client_for(tmp_path, gateway) as client:
        response = client.post("/v1/responses", json={
            "input": [
                {"role": "user", "content": "wait"},
                {"type": "function_call", "namespace": "functions", "name": "wait", "call_id": "previous", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "previous", "output": "done"},
            ],
            "tools": [{"type": "namespace", "name": "functions", "tools": [
                {"type": "function", "name": "wait", "parameters": {"type": "object"}}
            ]}],
        })
    assert response.status_code == 200
    assert gateway.payload["messages"][1]["tool_calls"][0]["function"]["name"] == "functions__wait"
    item = response.json()["output"][0]
    assert (item["type"], item["namespace"], item["name"]) == ("function_call", "functions", "wait")
