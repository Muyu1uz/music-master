from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from agents_platform_sdk.contracts import (
    AgentManifest,
    AgentMessage,
    AgentResponse,
    AgentRuntimeKind,
    Capability,
    PermissionSet,
)
from agents_platform_sdk.runtime import BaseAgent, DeepAgentRuntime


WORKSHOP_AGENT_ID = "music-workshop-agent"
LYRICS_AGENT_ID = "lyrics-agent"
ARRANGEMENT_AGENT_ID = "arrangement-agent"
COMPOSITION_AGENT_ID = "composition-agent"
COVER_AGENT_ID = "cover-agent"
SONG_SUMMARY_AGENT_ID = "song-summary-agent"

REQUIRED_FIELDS = [
    "genre",
    "theme",
    "emotion",
    "structure",
    "arrangement_feel",
    "cover_feel",
]

FIELD_LABELS = {
    "genre": "音乐类型",
    "theme": "主题",
    "emotion": "歌曲想传递的情感",
    "structure": "歌曲结构",
    "arrangement_feel": "伴奏想要的感觉",
    "cover_feel": "封面的感觉",
}

FIELD_ALIASES = {
    "genre": ["音乐类型", "类型", "曲风", "风格", "genre"],
    "theme": ["主题", "歌名主题", "关于", "theme"],
    "emotion": ["情感", "情绪", "传递的情感", "emotion"],
    "structure": ["歌曲结构", "结构", "structure"],
    "arrangement_feel": ["伴奏感觉", "伴奏想要的感觉", "伴奏", "编曲感觉", "arrangement"],
    "cover_feel": ["封面感觉", "封面的感觉", "封面", "cover"],
}

TEMPLATE_POOLS = {
    "genre": ["流行", "独立摇滚", "电子流行", "R&B", "民谣流行"],
    "theme": ["自我表达", "错过后的释怀", "城市夜归", "重逢", "成长告别"],
    "emotion": ["温暖但带一点遗憾", "克制而坚定", "明亮治愈", "孤独但不绝望", "浪漫梦幻"],
    "structure": [
        "主歌 A + 预副歌 + 副歌 B + 间奏 + 主歌 A + 预副歌 + 副歌 B + 桥段 C + 副歌 B×2 + 尾奏",
        "前奏 + 主歌 A + 副歌 B + 主歌 A2 + 副歌 B + 桥段 C + 最终副歌 B + 尾奏",
        "主歌 A + 副歌 B + 间奏 + 主歌 A2 + 副歌 B + 器乐桥段 + 副歌 B×2",
    ],
    "arrangement_feel": [
        "现代流行层层推进",
        "轻电子律动",
        "原声吉他温暖铺底",
        "鼓贝斯明确驱动",
        "氛围合成器宽阔空间",
    ],
    "cover_feel": ["电影感干净构图", "极简平面设计", "夜色霓虹", "胶片质感人像", "抽象意象插画"],
}

GENRE_KEYWORDS = ["电子流行", "独立摇滚", "民谣流行", "R&B", "流行", "摇滚", "民谣", "电子"]
EMOTION_KEYWORDS = ["温暖", "遗憾", "克制", "坚定", "治愈", "孤独", "绝望", "浪漫", "梦幻", "开心", "悲伤"]


def _load_env_file(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


async def _generate_text(system_prompt: str, user_prompt: str) -> str | None:
    _load_env_file()
    if os.getenv("MUSIC_WORKSHOP_MODEL_MODE", "").lower() != "live":
        return None
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
    model = os.getenv("QWEN_MODEL", "qwen-plus")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(os.getenv("QWEN_TEMPERATURE", "0.8")),
    }
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
    data = response.json()
    return str(data["choices"][0]["message"]["content"])


async def _generate_deepagents_text(system_prompt: str, user_prompt: str) -> str | None:
    _load_env_file()
    if os.getenv("MUSIC_WORKSHOP_AGENT_ENGINE", "").lower() not in {"deepagents", "hybrid"}:
        return None
    manifest = AgentManifest(
        agent_id="music-workshop-deepagents-runtime",
        version="0.1.0",
        name="Music Workshop DeepAgents Runtime",
        runtime=AgentRuntimeKind.DEEP_AGENTS,
    )
    try:
        runtime = DeepAgentRuntime.from_prompt(manifest, instructions=system_prompt)
        response = await runtime.invoke(
            AgentMessage(
                session_id="music-workshop-deepagents",
                trace_id=str(uuid4()),
                user_id="system",
                tenant_id="local",
                payload={"messages": [{"role": "user", "content": user_prompt}]},
            )
        )
    except Exception:
        return None
    return _output_to_text(response.output)


def _output_to_text(output: dict[str, Any]) -> str | None:
    for key in ("content", "text", "result", "output"):
        value = output.get(key)
        if isinstance(value, str) and value.strip():
            return value
    messages = output.get("messages")
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict):
            content = last.get("content")
        else:
            content = getattr(last, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
            if parts:
                return "\n".join(parts)
    if output:
        return json.dumps(output, ensure_ascii=False)
    return None


def _requirements_values(requirements: dict[str, Any]) -> dict[str, str]:
    values = {}
    for field in REQUIRED_FIELDS:
        item = requirements.get(field)
        if isinstance(item, dict):
            values[field] = str(item.get("value") or "")
        else:
            values[field] = str(item or "")
    return values


def _prompt_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


async def _generate_json_output(
    system_prompt: str,
    user_data: dict[str, Any],
    fallback: dict[str, Any],
    required_keys: list[str],
) -> dict[str, Any]:
    user_prompt = (
        "请基于以下输入生成结果。只返回一个合法 JSON 对象，不要 Markdown，不要解释，不要额外文本。\n\n"
        f"{_prompt_json(user_data)}"
    )
    deepagents_text = await _generate_deepagents_text(system_prompt, user_prompt)
    deepagents_output = _json_output_from_text(deepagents_text, required_keys, "deepagents")
    if deepagents_output:
        return deepagents_output

    model_text = await _generate_text(system_prompt, user_prompt)
    model_output = _json_output_from_text(model_text, required_keys, "model")
    return model_output or fallback


def _json_output_from_text(text: str | None, required_keys: list[str], mode: str) -> dict[str, Any] | None:
    if not text:
        return None
    data = _extract_json_object(text)
    if not data or any(key not in data for key in required_keys):
        return None
    data["mode"] = mode
    return data


LYRICS_SYSTEM_PROMPT = """
你是资深中文流行歌词创作人，擅长把抽象情绪转化成具体意象和可演唱的句子。
你的职责只包含歌词与歌词写作说明，不要写编曲、作曲、封面建议。

创作要求：
1. 根据用户给出的 genre、theme、emotion、structure 写中文歌词草案。
2. 歌词要有明确叙事视角、核心意象和副歌 hook，避免空泛口号。
3. 每个段落要适合演唱，句长不要过长，副歌要比主歌更直接。
4. 如果结构复杂，至少覆盖主歌、预副歌、副歌、桥段这些关键段落。

只返回 JSON，字段必须包含：
{
  "title_candidates": ["歌名候选1", "歌名候选2", "歌名候选3"],
  "hook_line": "最核心、最适合反复出现的一句",
  "lyrics": [{"section": "段落名", "text": "该段歌词"}],
  "rhyme_notes": "押韵、重复句、口语化处理说明",
  "revision_notes": ["后续可优化点"]
}
""".strip()

ARRANGEMENT_SYSTEM_PROMPT = """
你是流行音乐编曲制作人，负责把歌曲需求转成可执行的编曲和制作方案。
你的职责只包含编曲、配器、动态推进和混音制作方向，不要写歌词或封面。

创作要求：
1. 说明每个主要段落的乐器层次、鼓组/贝斯/和声/音色进入方式。
2. 体现 arrangement_feel，并让副歌相对主歌有明显能量抬升。
3. 给出制作人可以直接执行的段落动态和混音重点。
4. 注意人声空间，不要让编曲抢走歌词表达。

只返回 JSON，字段必须包含：
{
  "arrangement": {
    "feel": "总体伴奏感觉",
    "intro": "前奏方案",
    "verse": "主歌方案",
    "pre_chorus": "预副歌方案",
    "chorus": "副歌方案",
    "bridge": "桥段方案",
    "outro": "尾奏方案"
  },
  "instrumentation": ["主要乐器或音色"],
  "dynamic_map": [{"section": "段落", "energy": "能量等级", "notes": "推进方式"}],
  "production_notes": ["混音或制作注意事项"]
}
""".strip()

COMPOSITION_SYSTEM_PROMPT = """
你是作曲与旋律设计助手，负责旋律、和声、速度、调性和结构落点。
你的职责只包含作曲层面的建议，不要写完整歌词、编曲或封面。

创作要求：
1. 给出 BPM、调性、和弦进行和旋律轮廓。
2. 明确主歌、副歌、桥段的旋律差异，副歌需要有记忆点。
3. 说明 hook 的最高音或节奏重心应该放在哪里。
4. 方案要适配 genre、emotion 和 structure。

只返回 JSON，字段必须包含：
{
  "composition": {
    "tempo": "BPM 或范围",
    "key": "建议调性",
    "harmony": "核心和弦进行",
    "melody": "旋律轮廓",
    "structure": "结构处理建议"
  },
  "section_melody_plan": [{"section": "段落", "range": "音区", "notes": "旋律设计"}],
  "hook_design": "副歌记忆点设计",
  "composition_notes": "作曲注意事项"
}
""".strip()

COVER_SYSTEM_PROMPT = """
你是音乐封面视觉创意总监，负责把歌曲主题转成图像生成提示词。
你的职责只包含封面视觉，不要写歌词、编曲或作曲。

创作要求：
1. 明确主体、环境、构图、色彩、光线、材质和镜头感。
2. 体现 cover_feel、theme 和 emotion，避免泛泛的“高级感”。
3. 输出可直接给图像模型使用的中文提示词和负面提示词。
4. 封面应为方形单曲封面，默认不包含文字。

只返回 JSON，字段必须包含：
{
  "cover_prompt": "完整中文图像生成提示词",
  "negative_prompt": "负面提示词",
  "visual_concept": "封面核心概念",
  "palette": ["颜色1", "颜色2", "颜色3"],
  "composition_notes": "构图、镜头、材质说明"
}
""".strip()

SONG_SUMMARY_SYSTEM_PROMPT = """
你是歌曲生成方案总结 agent，负责把歌词、编曲、作曲、封面 agent 的结果整合成统一方案。
你的职责是消除冲突、统一风格，并输出制作 brief 与可投喂音乐生成模型的紧凑 prompt。

整合要求：
1. 不要丢失任何子 agent 的关键结果。
2. 如果子 agent 之间风格冲突，以用户 normalized_requirements 为最高优先级。
3. generation_prompt 要适合投喂 Suno/Udio/类似音乐生成模型，简洁但信息密集。
4. creative_brief 要适合人类制作人继续制作。

只返回 JSON，字段必须包含：
{
  "summary": "一句话总结歌曲方向",
  "creative_brief": {
    "requirements": {},
    "lyrics": {},
    "arrangement": {},
    "composition": {},
    "cover": {},
    "producer_notes": ["统一制作建议"]
  },
  "generation_prompt": {
    "style_prompt": "音乐生成模型风格提示词",
    "lyrics_prompt": "歌词或歌词摘要",
    "cover_prompt": "封面生成提示词",
    "negative_prompt": "需要避免的音乐或视觉问题"
  }
}
""".strip()


class MusicWorkshopAgent(BaseAgent):
    def __init__(
        self,
        manifest: AgentManifest,
        gateway_url: str = "http://localhost:8000",
        gateway_token: str | None = None,
    ) -> None:
        super().__init__(manifest)
        self.gateway_url = gateway_url.rstrip("/")
        self.gateway_token = gateway_token

    async def invoke(self, message: AgentMessage) -> AgentResponse:
        prompt = str(message.payload.get("prompt") or "")
        answers = message.payload.get("answers") or {}
        seed = message.payload.get("random_seed")
        requirements = self._normalize_requirements(prompt, answers, seed)
        missing = [field for field in REQUIRED_FIELDS if not requirements.get(field, {}).get("value")]
        if missing:
            return AgentResponse(
                run_id=message.run_id,
                trace_id=message.trace_id,
                session_id=message.session_id,
                output={
                    "status": "needs_input",
                    "normalized_requirements": requirements,
                    "clarification_questions": [
                        {
                            "field": field,
                            "question": f"请补充{FIELD_LABELS[field]}；如果不确定，可以回答“不清楚”。",
                            "allow_unclear": True,
                        }
                        for field in missing
                    ],
                },
            )

        lyrics = await self._call_agent(message, LYRICS_AGENT_ID, {"requirements": requirements})
        arrangement = await self._call_agent(message, ARRANGEMENT_AGENT_ID, {"requirements": requirements})
        composition = await self._call_agent(message, COMPOSITION_AGENT_ID, {"requirements": requirements})
        cover = await self._call_agent(message, COVER_AGENT_ID, {"requirements": requirements})
        summary = await self._call_agent(
            message,
            SONG_SUMMARY_AGENT_ID,
            {
                "requirements": requirements,
                "lyrics": lyrics,
                "arrangement": arrangement,
                "composition": composition,
                "cover": cover,
            },
        )

        return AgentResponse(
            run_id=message.run_id,
            trace_id=message.trace_id,
            session_id=message.session_id,
            output={
                "status": "completed",
                "normalized_requirements": requirements,
                "creative_brief": summary.get("creative_brief", {}),
                "generation_prompt": summary.get("generation_prompt", {}),
                "agents": {
                    "lyrics": lyrics,
                    "arrangement": arrangement,
                    "composition": composition,
                    "cover": cover,
                    "song_summary": summary,
                },
            },
        )

    def _normalize_requirements(
        self,
        prompt: str,
        answers: dict[str, Any],
        seed: int | None,
    ) -> dict[str, dict[str, str]]:
        rng = random.Random(seed) if seed is not None else random.Random()
        requirements: dict[str, dict[str, str]] = {}
        for field in REQUIRED_FIELDS:
            answer = _answer_for_field(answers, field)
            if answer:
                if answer == "不清楚":
                    requirements[field] = {"value": rng.choice(TEMPLATE_POOLS[field]), "source": "template_random"}
                else:
                    requirements[field] = {"value": answer, "source": "answer"}
                continue
            extracted = _extract_field(prompt, field)
            requirements[field] = {"value": extracted, "source": "prompt"} if extracted else {}
        return requirements

    async def _call_agent(self, message: AgentMessage, agent_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.gateway_token:
            return await _invoke_local_agent(agent_id, message, payload)
        body = {
            "session_id": message.session_id,
            "trace_id": message.trace_id,
            "payload": payload,
            "caller_agent_id": self.manifest.agent_id,
            "parent_run_id": message.run_id,
            "metadata": {"a2a_depth": int(message.metadata.get("a2a_depth") or 0) + 1},
            "run_id": str(uuid4()),
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.gateway_url}/v1/agents/{agent_id}/invoke",
                json=body,
                headers={"Authorization": f"Bearer {self.gateway_token}"},
            )
            response.raise_for_status()
            return response.json().get("output", {})


class LyricsAgent(BaseAgent):
    async def invoke(self, message: AgentMessage) -> AgentResponse:
        values = _requirements_values(message.payload.get("requirements") or {})
        fallback = {
            "mode": "template",
            "title_candidates": [values["theme"], f"{values['theme']}以后", "还没说完"],
            "hook_line": f"我用{values['genre']}的声音，把没说完的话唱成海。",
            "lyrics": [
                {"section": "主歌 A", "text": f"沿着{values['theme']}的线索醒来，把{values['emotion']}藏进口袋。"},
                {"section": "预副歌", "text": "灯光一点点靠近，心跳也开始把答案打开。"},
                {"section": "副歌 B", "text": f"我用{values['genre']}的声音，把没说完的话唱成海。"},
                {"section": "桥段 C", "text": "如果明天还会迟疑，就让今晚先替我释怀。"},
            ],
            "rhyme_notes": "主歌保留叙事细节，副歌用短句和重复句强化记忆点。",
            "revision_notes": ["后续可根据旋律重音调整每句字数。"],
            "writing_notes": "歌词保留清晰主线，副歌句子更短，方便旋律记忆。",
        }
        output = await _generate_json_output(
            LYRICS_SYSTEM_PROMPT,
            {"task": "写歌词", "requirements": values},
            fallback,
            ["title_candidates", "hook_line", "lyrics", "rhyme_notes", "revision_notes"],
        )
        return AgentResponse(run_id=message.run_id, trace_id=message.trace_id, session_id=message.session_id, output=output)


class ArrangementAgent(BaseAgent):
    async def invoke(self, message: AgentMessage) -> AgentResponse:
        values = _requirements_values(message.payload.get("requirements") or {})
        fallback = {
            "mode": "template",
            "arrangement": {
                "feel": values["arrangement_feel"],
                "intro": "用主和弦动机或环境音建立空间。",
                "verse": "低频和鼓组收住，让人声叙事靠前。",
                "pre_chorus": "加入上行铺底和轻微节奏加密，为副歌蓄力。",
                "chorus": "加入完整鼓组、贝斯和铺底和声，形成抬升。",
                "bridge": "短暂抽空或换音色，为最终副歌制造对比。",
                "outro": "保留主题动机，渐弱或停在开放和弦。",
            },
            "instrumentation": ["主唱", "鼓组", "贝斯", "钢琴或吉他", "氛围合成器", "和声铺底"],
            "dynamic_map": [
                {"section": "主歌", "energy": "低", "notes": "保留空间给叙事。"},
                {"section": "预副歌", "energy": "中", "notes": "节奏和和声逐步推进。"},
                {"section": "副歌", "energy": "高", "notes": "鼓贝斯完整进入。"},
            ],
            "production_notes": ["人声居中", "副歌加宽立体声", "尾奏保留封面意象对应的音色"],
        }
        output = await _generate_json_output(
            ARRANGEMENT_SYSTEM_PROMPT,
            {"task": "写编曲方案", "requirements": values},
            fallback,
            ["arrangement", "instrumentation", "dynamic_map", "production_notes"],
        )
        return AgentResponse(run_id=message.run_id, trace_id=message.trace_id, session_id=message.session_id, output=output)


class CompositionAgent(BaseAgent):
    async def invoke(self, message: AgentMessage) -> AgentResponse:
        values = _requirements_values(message.payload.get("requirements") or {})
        fallback = {
            "mode": "template",
            "composition": {
                "tempo": "88-104 BPM",
                "key": "A major 或 F# minor",
                "harmony": "I - V - vi - IV 为核心，桥段可转向 ii - IV - V",
                "melody": "主歌以级进为主，副歌上行跳进制造记忆点。",
                "structure": values["structure"],
            },
            "section_melody_plan": [
                {"section": "主歌", "range": "中低音区", "notes": "级进为主，贴近口语重音。"},
                {"section": "副歌", "range": "中高音区", "notes": "标题句上行，结尾留长音。"},
                {"section": "桥段", "range": "中音区", "notes": "节奏放松，制造最终副歌前的留白。"},
            ],
            "hook_design": "副歌第一句设置最高音或最长音值，便于记忆。",
            "composition_notes": "旋律需要给副歌标题句留出最高音。",
        }
        output = await _generate_json_output(
            COMPOSITION_SYSTEM_PROMPT,
            {"task": "写作曲方案", "requirements": values},
            fallback,
            ["composition", "section_melody_plan", "hook_design", "composition_notes"],
        )
        return AgentResponse(run_id=message.run_id, trace_id=message.trace_id, session_id=message.session_id, output=output)


class CoverAgent(BaseAgent):
    async def invoke(self, message: AgentMessage) -> AgentResponse:
        values = _requirements_values(message.payload.get("requirements") or {})
        fallback = {
            "mode": "template",
            "cover_prompt": (
                f"{values['cover_feel']}，主题是{values['theme']}，情绪为{values['emotion']}，"
                "专辑封面，方形构图，中文音乐单曲视觉，高质感，无文字"
            ),
            "negative_prompt": "低清晰度，杂乱文字，畸形人物，过度锐化",
            "visual_concept": f"用{values['cover_feel']}表达{values['theme']}中的{values['emotion']}。",
            "palette": ["深灰蓝", "暖白", "一点霓虹色或主题强调色"],
            "composition_notes": "方形构图，主体居中或三分线位置，留出干净负空间。",
        }
        output = await _generate_json_output(
            COVER_SYSTEM_PROMPT,
            {"task": "写封面提示词", "requirements": values},
            fallback,
            ["cover_prompt", "negative_prompt", "visual_concept", "palette", "composition_notes"],
        )
        return AgentResponse(run_id=message.run_id, trace_id=message.trace_id, session_id=message.session_id, output=output)


class SongSummaryAgent(BaseAgent):
    async def invoke(self, message: AgentMessage) -> AgentResponse:
        requirements = message.payload.get("requirements") or {}
        values = _requirements_values(requirements)
        lyrics = message.payload.get("lyrics") or {}
        arrangement = message.payload.get("arrangement") or {}
        composition = message.payload.get("composition") or {}
        cover = message.payload.get("cover") or {}
        creative_brief = {
            "requirements": requirements,
            "lyrics": lyrics,
            "arrangement": arrangement,
            "composition": composition,
            "cover": cover,
            "producer_notes": ["以用户需求为最高优先级统一风格。"],
        }
        generation_prompt = {
            "style_prompt": (
                f"{values['genre']}，{values['theme']}主题，{values['emotion']}，"
                f"{values['arrangement_feel']}，结构：{values['structure']}"
            ),
            "lyrics_prompt": lyrics.get("lyrics", []),
            "cover_prompt": cover.get("cover_prompt", ""),
            "negative_prompt": "避免歌词空泛、编曲堆叠过满、封面出现杂乱文字。",
        }
        output = {
            "mode": "template",
            "creative_brief": creative_brief,
            "generation_prompt": generation_prompt,
            "summary": f"一首{values['genre']}歌曲，围绕{values['theme']}，以{values['emotion']}作为核心表达。",
        }
        output = await _generate_json_output(
            SONG_SUMMARY_SYSTEM_PROMPT,
            {"task": "总结歌曲制作 brief 和生成模型提示词", "brief": creative_brief},
            output,
            ["summary", "creative_brief", "generation_prompt"],
        )
        return AgentResponse(run_id=message.run_id, trace_id=message.trace_id, session_id=message.session_id, output=output)


async def _invoke_local_agent(agent_id: str, parent_message: AgentMessage, payload: dict[str, Any]) -> dict[str, Any]:
    factory = {
        LYRICS_AGENT_ID: create_lyrics_agent,
        ARRANGEMENT_AGENT_ID: create_arrangement_agent,
        COMPOSITION_AGENT_ID: create_composition_agent,
        COVER_AGENT_ID: create_cover_agent,
        SONG_SUMMARY_AGENT_ID: create_song_summary_agent,
    }[agent_id]
    message = AgentMessage(
        session_id=parent_message.session_id,
        trace_id=parent_message.trace_id,
        user_id=parent_message.user_id,
        tenant_id=parent_message.tenant_id,
        payload=payload,
        metadata={
            "caller_agent_id": WORKSHOP_AGENT_ID,
            "parent_run_id": parent_message.run_id,
            "a2a_depth": int(parent_message.metadata.get("a2a_depth") or 0) + 1,
        },
    )
    response = await factory(endpoint=None).invoke(message)
    return response.output


def _answer_for_field(answers: dict[str, Any], field: str) -> str:
    for key in [field, *FIELD_ALIASES[field]]:
        if key in answers and answers[key] is not None:
            return str(answers[key]).strip()
    return ""


def _extract_field(prompt: str, field: str) -> str:
    for alias in FIELD_ALIASES[field]:
        pattern = rf"{re.escape(alias)}\s*[：:=是为]?\s*([^，。；;\n]+)"
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    if field == "genre":
        for keyword in GENRE_KEYWORDS:
            if keyword.lower() in prompt.lower():
                return keyword
    if field == "emotion":
        found = [keyword for keyword in EMOTION_KEYWORDS if keyword in prompt]
        if found:
            return "、".join(found[:3])
    if field == "structure" and "主歌" in prompt and "副歌" in prompt:
        return prompt.strip()
    return ""


def create_workshop_manifest(endpoint: str | None = "http://localhost:8020") -> AgentManifest:
    return AgentManifest(
        agent_id=WORKSHOP_AGENT_ID,
        version="0.1.0",
        name="Music Workshop Agent",
        description="Collects music requirements and delegates song creation work to specialist agents.",
        runtime=AgentRuntimeKind.CUSTOM,
        endpoint=endpoint,
        capabilities=[Capability(name="music_workshop", description="Create a complete song brief from a prompt.")],
        input_schema={
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "answers": {"type": "object"},
                "random_seed": {"type": "integer"},
            },
            "required": ["prompt"],
        },
        output_schema={"type": "object"},
        permissions=PermissionSet(
            scopes=["agent:invoke"],
            allowed_agents=[
                LYRICS_AGENT_ID,
                ARRANGEMENT_AGENT_ID,
                COMPOSITION_AGENT_ID,
                COVER_AGENT_ID,
                SONG_SUMMARY_AGENT_ID,
            ],
            allowed_tools=[],
        ),
    )


def _specialist_manifest(
    agent_id: str,
    name: str,
    description: str,
    capability: str,
    endpoint: str | None,
) -> AgentManifest:
    return AgentManifest(
        agent_id=agent_id,
        version="0.1.0",
        name=name,
        description=description,
        runtime=AgentRuntimeKind.CUSTOM,
        endpoint=endpoint,
        capabilities=[Capability(name=capability)],
        input_schema={"type": "object", "properties": {"requirements": {"type": "object"}}, "required": ["requirements"]},
        output_schema={"type": "object"},
        permissions=PermissionSet(scopes=["agent:invoke"], allowed_agents=[], allowed_tools=[]),
    )


def create_lyrics_manifest(endpoint: str | None = "http://localhost:8021") -> AgentManifest:
    return _specialist_manifest(LYRICS_AGENT_ID, "Lyrics Agent", "Writes lyrics drafts.", "write_lyrics", endpoint)


def create_arrangement_manifest(endpoint: str | None = "http://localhost:8022") -> AgentManifest:
    return _specialist_manifest(
        ARRANGEMENT_AGENT_ID,
        "Arrangement Agent",
        "Designs arrangement and production direction.",
        "design_arrangement",
        endpoint,
    )


def create_composition_manifest(endpoint: str | None = "http://localhost:8023") -> AgentManifest:
    return _specialist_manifest(
        COMPOSITION_AGENT_ID,
        "Composition Agent",
        "Suggests melody, harmony, tempo, and structure.",
        "compose_song",
        endpoint,
    )


def create_cover_manifest(endpoint: str | None = "http://localhost:8024") -> AgentManifest:
    return _specialist_manifest(COVER_AGENT_ID, "Cover Agent", "Creates cover art prompts.", "create_cover_prompt", endpoint)


def create_song_summary_manifest(endpoint: str | None = "http://localhost:8025") -> AgentManifest:
    return _specialist_manifest(
        SONG_SUMMARY_AGENT_ID,
        "Song Summary Agent",
        "Combines specialist outputs into final song generation prompts.",
        "summarize_song",
        endpoint,
    )


def create_workshop_agent(
    endpoint: str | None = "http://localhost:8020",
    gateway_url: str = "http://localhost:8000",
    gateway_token: str | None = None,
) -> MusicWorkshopAgent:
    return MusicWorkshopAgent(create_workshop_manifest(endpoint), gateway_url=gateway_url, gateway_token=gateway_token)


def create_lyrics_agent(endpoint: str | None = "http://localhost:8021") -> LyricsAgent:
    return LyricsAgent(create_lyrics_manifest(endpoint))


def create_arrangement_agent(endpoint: str | None = "http://localhost:8022") -> ArrangementAgent:
    return ArrangementAgent(create_arrangement_manifest(endpoint))


def create_composition_agent(endpoint: str | None = "http://localhost:8023") -> CompositionAgent:
    return CompositionAgent(create_composition_manifest(endpoint))


def create_cover_agent(endpoint: str | None = "http://localhost:8024") -> CoverAgent:
    return CoverAgent(create_cover_manifest(endpoint))


def create_song_summary_agent(endpoint: str | None = "http://localhost:8025") -> SongSummaryAgent:
    return SongSummaryAgent(create_song_summary_manifest(endpoint))
