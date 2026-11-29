import json

import httpx
import pytest

from autoface.images import load_photo
from autoface.models import ProviderConfig
from autoface.providers import Budget, Cancelled, ProviderError, VisionProvider, parse_json


@pytest.mark.parametrize("protocol,path", [("openai_chat","chat/completions"),("openai_responses","responses"),("claude","messages")])
def test_wire_protocols(protocol, path, fixture_photos):
    seen = []
    def respond(request):
        body = json.loads(request.content); seen.append(body)
        assert request.url.path == "/v1/" + path
        assert body["model"] == "custom-vision"
        if protocol == "claude":
            assert request.headers["x-api-key"] == "secret-key"
            assert body["messages"][0]["content"][-1]["source"]["media_type"] == "image/jpeg"
            answer = {"content": [{"type":"text", "text":'{"ok":true}'}]}
        elif protocol == "openai_responses":
            assert body["input"][0]["content"][-1]["image_url"].startswith("data:image/jpeg")
            answer = {"output": [{"type":"message", "content":[{"type":"output_text","text":'{"ok":true}'}]}]}
        else:
            assert body["messages"][0]["content"][-1]["image_url"]["url"].startswith("data:image/jpeg")
            answer = {"choices":[{"message":{"content":'{"ok":true}'}}]}
        return httpx.Response(200, json=answer)
    provider = VisionProvider(ProviderConfig(protocol=protocol, base_url="https://custom.invalid/v1", model="custom-vision"),
                              "secret-key", httpx.MockTransport(respond))
    budget = Budget(1)
    assert provider.request("test", [("front",load_photo(fixture_photos))], budget) == {"ok": True}
    assert budget.used == 1 and len(seen) == 1


@pytest.mark.parametrize("status", [400,401,403,404,413,429,500,503,302])
def test_http_failures_no_echo_or_retries(status):
    attempts = []
    def respond(request):
        attempts.append(1)
        return httpx.Response(status, text="secret-key and private-photo")
    provider = VisionProvider(ProviderConfig(model="vision"), "secret-key", httpx.MockTransport(respond))
    budget = Budget(6)
    with pytest.raises(ProviderError) as result:
        provider.request("test", [], budget)
    assert "secret-key" not in str(result.value)
    assert len(attempts) == 1 and budget.used == 1


def test_timeout_spends_one_call():
    def respond(request): raise httpx.ReadTimeout("secret-key")
    provider = VisionProvider(ProviderConfig(model="vision"), "secret-key", httpx.MockTransport(respond))
    budget = Budget(6)
    with pytest.raises(ProviderError, match="超时"): provider.request("test", [], budget)
    assert budget.used == 1
    assert provider.last_exchange["elapsed_seconds"] >= 0
    assert "secret-key" not in json.dumps(provider.last_exchange)


@pytest.mark.parametrize("content", ["not-json", "[]", "", "null"])
def test_bad_model_output(content):
    provider = VisionProvider(ProviderConfig(model="vision"), "key", httpx.MockTransport(
        lambda _: httpx.Response(200,json={"choices":[{"message":{"content":content}}]})))
    with pytest.raises(ProviderError): provider.request("test", [], Budget(1))


def test_hard_budget_and_cancel():
    budget = Budget(1); budget.consume()
    with pytest.raises(ProviderError): budget.consume()
    budget.cancel.set()
    with pytest.raises(Cancelled): budget.check()
    assert budget.used == 1


def test_fenced_json_and_endpoint():
    assert parse_json('```json\n{"a":1}\n```') == {"a":1}
    provider = VisionProvider(ProviderConfig(model="vision",base_url="https://example.invalid/v1/chat/completions"),"key",
        httpx.MockTransport(lambda r: httpx.Response(200,json={"choices":[{"message":{"content":'{"path":"'+r.url.path+'"}'}}]})))
    assert provider.request("test",[],Budget(1))["path"] == "/v1/chat/completions"


@pytest.mark.parametrize("payload", [[], None, {"choices": []}, {"choices": [{"message": None}]}])
def test_malformed_provider_envelope(payload):
    provider = VisionProvider(ProviderConfig(model="vision"), "key", httpx.MockTransport(
        lambda _: httpx.Response(200, content=json.dumps(payload), headers={"content-type": "application/json"})))
    with pytest.raises(ProviderError): provider.request("test", [], Budget(1))


@pytest.mark.parametrize("protocol", ["openai_chat", "openai_responses", "claude"])
@pytest.mark.parametrize("effort", ["default", "xhigh", "provider_custom"])
def test_reasoning_effort_wire_and_no_silent_downgrade(protocol, effort):
    seen = []
    def respond(request):
        body = json.loads(request.content)
        seen.append(body)
        assert body["model"] == "gpt-6.1-sol"
        if effort == "default":
            assert not {"reasoning_effort", "reasoning", "output_config"} & body.keys()
        elif protocol == "openai_responses":
            assert body["reasoning"] == {"effort": effort}
        elif protocol == "claude":
            assert body["output_config"] == {"effort": effort}
        else:
            assert body["reasoning_effort"] == effort
        # A rejected effort must fail once, never retry at a lower setting.
        return httpx.Response(400, json={"error": {"message": "unsupported effort secret-key"}})
    provider = VisionProvider(ProviderConfig(protocol=protocol, model="gpt-6.1-sol", reasoning_effort=effort),
                              "secret-key", httpx.MockTransport(respond))
    budget = Budget(6)
    with pytest.raises(ProviderError, match="推理档位"):
        provider.request("test", [], budget)
    assert budget.used == len(seen) == 1
    assert provider.last_exchange["requested_reasoning_effort"] == effort
    assert "secret-key" not in json.dumps(provider.last_exchange)


@pytest.mark.parametrize("value,expected", [("", "default"), (" default ", "default"), (" XHIGH ", "xhigh"),
                                          ("future-tier_2", "future-tier_2")])
def test_effort_normalization(value, expected):
    assert ProviderConfig(reasoning_effort=value).reasoning_effort == expected
    assert ProviderConfig().reasoning_effort == "default"


@pytest.mark.parametrize("value", ["x high", "xhigh\r\nheader", "a" * 33, '{"effort":"high"}'])
def test_invalid_effort_rejected(value):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ProviderConfig(reasoning_effort=value)


def test_exchange_metadata_is_allowlisted():
    payload = {"model": "gpt-6.1-sol", "reasoning": {"effort": "xhigh", "trace": "secret-key"},
               "usage": {"input_tokens": 123, "output_tokens": 42, "total_tokens": 165,
                         "output_tokens_details": {"reasoning_tokens": 30, "raw": "private-photo"},
                         "unexpected": "secret-key"},
               "output": [{"content": [{"type": "output_text", "text": '{"ok":true}'}]}],
               "secret": "secret-key"}
    provider = VisionProvider(ProviderConfig(protocol="openai_responses", model="gpt-6.1-sol", reasoning_effort="xhigh"),
                              "secret-key", httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))
    assert provider.request("private-photo", [], Budget(1)) == {"ok": True}
    assert provider.last_exchange["reported_reasoning_effort"] == "xhigh"
    assert provider.last_exchange["usage"]["reasoning_tokens"] == 30
    assert "secret-key" not in json.dumps(provider.last_exchange)
    assert "private-photo" not in json.dumps(provider.last_exchange)


def test_malformed_metadata_does_not_break_valid_output():
    provider = VisionProvider(ProviderConfig(protocol="openai_responses", model="vision"), "key",
                              httpx.MockTransport(lambda _: httpx.Response(200, json={"reasoning": {"effort": []},
                              "output": [{"content": [{"type": "output_text", "text": '{"ok":true}'}]}]})))
    assert provider.request("test", [], Budget(1)) == {"ok": True}


def response_stream(events, *, chunk_size=7):
    wire = (": keepalive\r\n\r\n" + "".join("data: " + json.dumps(event, ensure_ascii=False) + "\r\n\r\n"
                                          for event in events)).encode("utf-8")
    class Chunks(httpx.SyncByteStream):
        def __iter__(self):
            for start in range(0, len(wire), chunk_size):
                yield wire[start:start + chunk_size]
    return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=Chunks())


@pytest.mark.parametrize("include_final_text", [True, False])
def test_responses_streamed_completion_and_audit(include_final_text):
    text = '{"ok":true,"label":"眼睛"}'
    completed = {"model": "gpt-6.1-sol", "reasoning": {"effort": "xhigh"},
                 "usage": {"input_tokens": 100, "output_tokens": 50}}
    if include_final_text:
        completed["output"] = [{"content": [{"type": "output_text", "text": text}]}]
    events = [{"type": "response.created", "response": {}},
              {"type": "response.reasoning_text.delta", "delta": "secret-key private reasoning"},
              {"type": "response.output_text.delta", "delta": text[:10]},
              {"type": "response.output_text.delta", "delta": text[10:]},
              {"type": "response.completed", "response": completed}]
    seen = []
    def respond(request):
        body = json.loads(request.content)
        seen.append(body)
        assert body["stream"] is True and body["reasoning"] == {"effort": "xhigh"}
        return response_stream(events)
    provider = VisionProvider(ProviderConfig(protocol="openai_responses", model="gpt-6.1-sol", reasoning_effort="xhigh"),
                              "secret-key", httpx.MockTransport(respond))
    budget = Budget(6)
    assert provider.request("test", [], budget) == {"ok": True, "label": "眼睛"}
    assert provider.last_exchange["reported_model"] == "gpt-6.1-sol"
    assert provider.last_exchange["reported_reasoning_effort"] == "xhigh"
    assert budget.used == len(seen) == 1
    assert "secret-key" not in json.dumps(provider.last_exchange)


@pytest.mark.parametrize("last", [None, "error", "response.failed", "response.incomplete"])
def test_unfinished_response_stream_never_accepted_or_retried(last):
    events = [{"type": "response.output_text.delta", "delta": '{"ok":true}'}]
    if last:
        events.append({"type": last, "message": "secret-key"})
    provider = VisionProvider(ProviderConfig(protocol="openai_responses", model="vision"), "secret-key",
                              httpx.MockTransport(lambda _: response_stream(events)))
    budget = Budget(6)
    with pytest.raises(ProviderError, match="流式") as error:
        provider.request("test", [], budget)
    assert "secret-key" not in str(error.value) and budget.used == 1
