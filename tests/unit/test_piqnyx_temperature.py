# piqnyx: OpenViking sends no `temperature` the config does not give (PLAN-forma, «Температура»).
# SPDX-License-Identifier: AGPL-3.0
"""Every request OpenViking sent through the OpenAI backend carried `"temperature": 0.0`: the
config's field has the default 0.0, the builders of the instance's settings put it in always,
and the backend put it in every body but those of OpenAI's reasoning models. Gemini 4 and 3.6+
ignore it with a warning of deprecation (Google: «will return 400 errors in a future
release»); the earlier Gemini 3 are advised to keep their default 1.0. Vit's decision of 06.12:
the field goes into the body only when the config gives it -- 0.0 too, when given; the other
backends keep the value they had.

The seam is the body handed to `chat.completions.create`, by an instance the real
`VLMConfig.get_vlm_instance` makes.
"""

from types import SimpleNamespace

import pytest

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.models.vlm.backends import openai_vlm
from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking_cli.utils.config.vlm_config import VLMConfig

TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]


def answer():
    message = SimpleNamespace(content="ok", tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
    )


class Door:
    """The client of the door: writes down every body it is handed."""

    def __init__(self):
        self.bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **body):
        self.bodies.append(body)
        return answer()


class AsyncDoor(Door):
    def __init__(self):
        super().__init__()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._acreate))

    async def _acreate(self, **body):
        return self._create(**body)


def instance_of(monkeypatch, vlm):
    door, async_door = Door(), AsyncDoor()
    monkeypatch.setattr(vlm, "get_client", lambda: door)
    monkeypatch.setattr(vlm, "get_async_client", lambda: async_door)

    async def no_price(_kwargs, **_ignored):
        return None

    monkeypatch.setattr(openai_vlm, "priced_or_too_heavy", no_price)
    return door, async_door


def configured(**fields):
    config = VLMConfig(
        model=fields.pop("model", "gemini-4-hydrogen"),
        api_key="sk-test",
        provider="openai",
        api_base="http://127.0.0.1:9/v1",
        **fields,
    )
    vlm = config.get_vlm_instance()
    assert isinstance(vlm, OpenAIVLM)
    return vlm


async def every_body(monkeypatch, vlm):
    """The bodies of the four calls, with tools and without."""
    door, async_door = instance_of(monkeypatch, vlm)
    vlm.get_completion(prompt="hi")
    await vlm.get_completion_async(prompt="hi")
    await vlm.get_completion_async(
        messages=[{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="auto"
    )
    vlm.get_vision_completion(prompt="what is it", images=[])
    await vlm.get_vision_completion_async(prompt="what is it", images=[])
    return door.bodies + async_door.bodies


@pytest.mark.asyncio
async def test_no_temperature_in_the_config_none_in_any_body(monkeypatch):
    bodies = await every_body(monkeypatch, configured())

    assert len(bodies) == 5
    assert all("temperature" not in body for body in bodies)
    assert any(body.get("tools") == TOOLS for body in bodies)


@pytest.mark.asyncio
@pytest.mark.parametrize("given", [0.3, 0.0, 1.0])
async def test_a_temperature_the_config_gives_goes_into_every_body(monkeypatch, given):
    bodies = await every_body(monkeypatch, configured(temperature=given))

    assert [body["temperature"] for body in bodies] == [given] * 5


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{}, {"temperature": 0.3}])
async def test_a_reasoning_model_is_as_it_was(monkeypatch, fields):
    bodies = await every_body(monkeypatch, configured(model="o3-mini", **fields))

    assert all("temperature" not in body and "reasoning_effort" in body for body in bodies)


@pytest.mark.asyncio
async def test_an_instance_made_of_settings_without_temperature_sends_none(monkeypatch):
    vlm = OpenAIVLM({"api_key": "sk-test", "model": "gemini-4-hydrogen", "max_retries": 1})
    bodies = await every_body(monkeypatch, vlm)

    assert all("temperature" not in body for body in bodies)


def test_the_other_backends_keep_the_value_they_had():
    """The instance's value is what it was: 0.0 when the config gives none (the litellm and
    volcengine backends send it as before), the given one else."""
    assert configured().temperature == 0.0
    assert configured(temperature=0.3).temperature == 0.3


def test_both_builders_of_the_settings_put_only_a_given_temperature():
    """The settings of an instance by a credential (the way the config goes now) and the
    legacy ones."""
    for fields, expected in (({}, None), ({"temperature": 0.0}, 0.0)):
        config = VLMConfig(
            model="gemini-4-hydrogen",
            api_key="sk-test",
            provider="openai",
            api_base="http://127.0.0.1:9/v1",
            **fields,
        )
        by_credential = config._build_vlm_config_dict_for_credential(config.credentials[0])
        legacy = config._build_vlm_config_dict()
        assert by_credential.get("temperature", None) == expected
        assert legacy.get("temperature", None) == expected
        assert ("temperature" in by_credential) == ("temperature" in legacy) == bool(fields)
