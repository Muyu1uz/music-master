from __future__ import annotations

import httpx
import pytest

from agents_platform_sdk.contracts import AgentMessage
import examples.music_workshop.agent as music_agent
from examples.music_workshop.agent import (
    ARRANGEMENT_AGENT_ID,
    COMPOSITION_AGENT_ID,
    COVER_AGENT_ID,
    LYRICS_AGENT_ID,
    SONG_SUMMARY_AGENT_ID,
    create_arrangement_agent,
    create_composition_agent,
    create_cover_agent,
    create_lyrics_agent,
    create_song_summary_agent,
    create_workshop_agent,
)


@pytest.fixture(autouse=True)
def disable_live_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUSIC_WORKSHOP_MODEL_MODE", "off")
    monkeypatch.setenv("MUSIC_WORKSHOP_AGENT_ENGINE", "off")


def _message(payload: dict, run_id: str = "workshop-run") -> AgentMessage:
    return AgentMessage(
        session_id="s1",
        trace_id="t1",
        user_id="u1",
        tenant_id="tenant",
        run_id=run_id,
        payload=payload,
    )


@pytest.mark.asyncio
async def test_workshop_requests_missing_requirements() -> None:
    agent = create_workshop_agent(endpoint=None, gateway_token=None)

    response = await agent.invoke(_message({"prompt": "我想写一首关于城市夜归的歌"}))

    assert response.output["status"] == "needs_input"
    fields = {item["field"] for item in response.output["clarification_questions"]}
    assert "genre" in fields
    assert "arrangement_feel" in fields
    assert response.output["normalized_requirements"]["theme"]["value"] == "城市夜归的歌"


@pytest.mark.asyncio
async def test_workshop_randomly_fills_unclear_answers_with_seed() -> None:
    agent = create_workshop_agent(endpoint=None, gateway_token=None)
    payload = {
        "prompt": "想做一首歌",
        "random_seed": 7,
        "answers": {
            "genre": "不清楚",
            "theme": "不清楚",
            "emotion": "不清楚",
            "structure": "不清楚",
            "arrangement_feel": "不清楚",
            "cover_feel": "不清楚",
        },
    }

    first = await agent.invoke(_message(payload))
    second = await agent.invoke(_message(payload))

    assert first.output["status"] == "completed"
    assert first.output["normalized_requirements"] == second.output["normalized_requirements"]
    assert first.output["normalized_requirements"]["genre"]["source"] == "template_random"
    assert first.output["creative_brief"]
    assert first.output["generation_prompt"]["style_prompt"]


@pytest.mark.asyncio
async def test_workshop_completes_when_prompt_contains_all_fields() -> None:
    agent = create_workshop_agent(endpoint=None, gateway_token=None)
    prompt = (
        "音乐类型：电子流行；主题：城市夜归；情感：孤独但不绝望；"
        "歌曲结构：主歌A+预副歌+副歌B+桥段C+副歌B；"
        "伴奏感觉：轻电子律动；封面感觉：夜色霓虹"
    )

    response = await agent.invoke(_message({"prompt": prompt}))

    assert response.output["status"] == "completed"
    assert response.output["normalized_requirements"]["genre"]["value"] == "电子流行"
    assert "lyrics" in response.output["agents"]
    assert response.output["generation_prompt"]["cover_prompt"]


@pytest.mark.asyncio
async def test_specialist_agents_return_expected_sections() -> None:
    requirements = {
        "genre": {"value": "流行", "source": "answer"},
        "theme": {"value": "成长告别", "source": "answer"},
        "emotion": {"value": "克制而坚定", "source": "answer"},
        "structure": {"value": "主歌A+副歌B", "source": "answer"},
        "arrangement_feel": {"value": "现代流行层层推进", "source": "answer"},
        "cover_feel": {"value": "电影感干净构图", "source": "answer"},
    }

    lyrics = await create_lyrics_agent(endpoint=None).invoke(_message({"requirements": requirements}))
    arrangement = await create_arrangement_agent(endpoint=None).invoke(_message({"requirements": requirements}))
    composition = await create_composition_agent(endpoint=None).invoke(_message({"requirements": requirements}))
    cover = await create_cover_agent(endpoint=None).invoke(_message({"requirements": requirements}))
    summary = await create_song_summary_agent(endpoint=None).invoke(
        _message(
            {
                "requirements": requirements,
                "lyrics": lyrics.output,
                "arrangement": arrangement.output,
                "composition": composition.output,
                "cover": cover.output,
            }
        )
    )

    assert lyrics.output["lyrics"]
    assert arrangement.output["arrangement"]["chorus"]
    assert composition.output["composition"]["melody"]
    assert cover.output["cover_prompt"]
    assert summary.output["creative_brief"]["lyrics"] == lyrics.output
    assert summary.output["generation_prompt"]["style_prompt"]


@pytest.mark.asyncio
async def test_specialist_agent_uses_valid_model_json(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_generate_text(system_prompt: str, user_prompt: str) -> str:
        return """
        {
          "title_candidates": ["夜归线", "灯下回声", "没说完的海"],
          "hook_line": "我把夜色唱给你听",
          "lyrics": [{"section": "副歌 B", "text": "我把夜色唱给你听，把孤独留在黎明。"}],
          "rhyme_notes": "副歌用 ing 韵脚形成记忆点。",
          "revision_notes": ["根据旋律重音微调字数。"]
        }
        """

    monkeypatch.setattr(music_agent, "_generate_text", fake_generate_text)

    response = await create_lyrics_agent(endpoint=None).invoke(
        _message(
            {
                "requirements": {
                    "genre": {"value": "电子流行", "source": "answer"},
                    "theme": {"value": "城市夜归", "source": "answer"},
                    "emotion": {"value": "孤独但不绝望", "source": "answer"},
                    "structure": {"value": "主歌A+副歌B", "source": "answer"},
                    "arrangement_feel": {"value": "轻电子律动", "source": "answer"},
                    "cover_feel": {"value": "夜色霓虹", "source": "answer"},
                }
            }
        )
    )

    assert response.output["mode"] == "model"
    assert response.output["hook_line"] == "我把夜色唱给你听"
    assert response.output["lyrics"][0]["text"] == "我把夜色唱给你听，把孤独留在黎明。"


@pytest.mark.asyncio
async def test_specialist_agent_prefers_deepagents_json(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDeepAgentRuntime:
        async def invoke(self, message: AgentMessage):
            class Response:
                output = {
                    "messages": [
                        {
                            "content": """
                            {
                              "title_candidates": ["夜归线"],
                              "hook_line": "夜色替我回答",
                              "lyrics": [{"section": "副歌 B", "text": "夜色替我回答，把沉默唱到天亮。"}],
                              "rhyme_notes": "副歌使用重复短句。",
                              "revision_notes": ["保持句尾韵脚统一。"]
                            }
                            """
                        }
                    ]
                }

            return Response()

    def fake_from_prompt(manifest, instructions, tools=None, model=None, cancellation_store=None):
        return FakeDeepAgentRuntime()

    async def fake_generate_text(system_prompt: str, user_prompt: str) -> str:
        raise AssertionError("Qwen fallback should not run when Deep Agents returns valid JSON")

    monkeypatch.setenv("MUSIC_WORKSHOP_AGENT_ENGINE", "deepagents")
    monkeypatch.setattr(music_agent.DeepAgentRuntime, "from_prompt", staticmethod(fake_from_prompt))
    monkeypatch.setattr(music_agent, "_generate_text", fake_generate_text)

    response = await create_lyrics_agent(endpoint=None).invoke(
        _message(
            {
                "requirements": {
                    "genre": {"value": "电子流行", "source": "answer"},
                    "theme": {"value": "城市夜归", "source": "answer"},
                    "emotion": {"value": "孤独但不绝望", "source": "answer"},
                    "structure": {"value": "主歌A+副歌B", "source": "answer"},
                    "arrangement_feel": {"value": "轻电子律动", "source": "answer"},
                    "cover_feel": {"value": "夜色霓虹", "source": "answer"},
                }
            }
        )
    )

    assert response.output["mode"] == "deepagents"
    assert response.output["hook_line"] == "夜色替我回答"


@pytest.mark.asyncio
async def test_specialist_agent_falls_back_from_deepagents_to_model_json(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDeepAgentRuntime:
        async def invoke(self, message: AgentMessage):
            class Response:
                output = {"messages": [{"content": "not json"}]}

            return Response()

    def fake_from_prompt(manifest, instructions, tools=None, model=None, cancellation_store=None):
        return FakeDeepAgentRuntime()

    async def fake_generate_text(system_prompt: str, user_prompt: str) -> str:
        return """
        {
          "cover_prompt": "夜色霓虹，城市天桥，一个独行人影，方形单曲封面，无文字",
          "negative_prompt": "杂乱文字，低清晰度",
          "visual_concept": "用霓虹和空旷街道表现孤独但不绝望",
          "palette": ["深蓝", "霓虹紫", "暖白"],
          "composition_notes": "主体放在三分线，远处保留城市灯光。"
        }
        """

    monkeypatch.setenv("MUSIC_WORKSHOP_AGENT_ENGINE", "deepagents")
    monkeypatch.setattr(music_agent.DeepAgentRuntime, "from_prompt", staticmethod(fake_from_prompt))
    monkeypatch.setattr(music_agent, "_generate_text", fake_generate_text)

    response = await create_cover_agent(endpoint=None).invoke(
        _message(
            {
                "requirements": {
                    "genre": {"value": "电子流行", "source": "answer"},
                    "theme": {"value": "城市夜归", "source": "answer"},
                    "emotion": {"value": "孤独但不绝望", "source": "answer"},
                    "structure": {"value": "主歌A+副歌B", "source": "answer"},
                    "arrangement_feel": {"value": "轻电子律动", "source": "answer"},
                    "cover_feel": {"value": "夜色霓虹", "source": "answer"},
                }
            }
        )
    )

    assert response.output["mode"] == "model"
    assert response.output["visual_concept"] == "用霓虹和空旷街道表现孤独但不绝望"


@pytest.mark.asyncio
async def test_specialist_agent_falls_back_when_model_json_is_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_generate_text(system_prompt: str, user_prompt: str) -> str:
        return "这里不是 JSON"

    monkeypatch.setattr(music_agent, "_generate_text", fake_generate_text)

    response = await create_cover_agent(endpoint=None).invoke(
        _message(
            {
                "requirements": {
                    "genre": {"value": "流行", "source": "answer"},
                    "theme": {"value": "成长告别", "source": "answer"},
                    "emotion": {"value": "克制而坚定", "source": "answer"},
                    "structure": {"value": "主歌A+副歌B", "source": "answer"},
                    "arrangement_feel": {"value": "现代流行层层推进", "source": "answer"},
                    "cover_feel": {"value": "电影感干净构图", "source": "answer"},
                }
            }
        )
    )

    assert response.output["mode"] == "template"
    assert response.output["cover_prompt"]


@pytest.mark.asyncio
async def test_workshop_calls_specialists_through_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    class FakeResponse:
        def __init__(self, output: dict) -> None:
            self._output = output

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"output": self._output}

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, json: dict, headers: dict) -> FakeResponse:
            captured.append({"url": url, "json": json, "headers": headers})
            if url.endswith(f"/{SONG_SUMMARY_AGENT_ID}/invoke"):
                return FakeResponse(
                    {
                        "creative_brief": {"ok": True},
                        "generation_prompt": {"style_prompt": "demo"},
                    }
                )
            agent_id = url.rsplit("/v1/agents/", 1)[1].split("/invoke", 1)[0]
            return FakeResponse({"agent_id": agent_id})

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    agent = create_workshop_agent(endpoint=None, gateway_url="http://gateway.test", gateway_token="token-1")
    payload = {
        "prompt": "demo",
        "answers": {
            "genre": "流行",
            "theme": "城市夜归",
            "emotion": "孤独但不绝望",
            "structure": "主歌A+副歌B",
            "arrangement_feel": "轻电子律动",
            "cover_feel": "夜色霓虹",
        },
    }

    response = await agent.invoke(_message(payload))

    assert response.output["status"] == "completed"
    assert [item["url"].rsplit("/v1/agents/", 1)[1].split("/invoke", 1)[0] for item in captured] == [
        LYRICS_AGENT_ID,
        ARRANGEMENT_AGENT_ID,
        COMPOSITION_AGENT_ID,
        COVER_AGENT_ID,
        SONG_SUMMARY_AGENT_ID,
    ]
    for item in captured:
        assert item["json"]["caller_agent_id"] == "music-workshop-agent"
        assert item["json"]["parent_run_id"] == "workshop-run"
        assert item["json"]["metadata"]["a2a_depth"] == 1
        assert item["headers"]["Authorization"] == "Bearer token-1"
