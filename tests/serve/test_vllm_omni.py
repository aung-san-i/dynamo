# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import logging
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS
from tests.utils.vllm_omni import vllm_omni_skip_reason

if _omni_skip_reason := vllm_omni_skip_reason():
    pytest.skip(_omni_skip_reason, allow_module_level=True)

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message="'audioop' is deprecated", category=DeprecationWarning
    )
    try:
        from dynamo.vllm.omni.args import OmniConfig  # noqa: F401
    except (ImportError, OSError, NotImplementedError):
        pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

import vllm_omni

from tests.serve.common import (
    WORKSPACE_DIR,
    params_with_model_mark,
    run_serve_deployment,
)
from tests.utils.device import detect_target_device
from tests.utils.engine_process import EngineConfig
from tests.utils.payloads import (
    AudioSpeechPayload,
    ChatPayload,
    I2VPayload,
    ImageGenerationPayload,
    VideoGenerationPayload,
)

logger = logging.getLogger(__name__)

vllm_dir = os.environ.get("VLLM_DIR") or os.path.join(
    WORKSPACE_DIR, "examples/backends/vllm"
)


@dataclass
class VLLMOmniConfig(EngineConfig):
    """Configuration for vLLM-Omni test scenarios."""

    stragglers: list[str] = field(default_factory=lambda: ["VLLM:EngineCore"])


vllm_omni_configs = {
    "omni_cosmos3_edge_i2v": VLLMOmniConfig(
        name="omni_cosmos3_edge_i2v",
        directory=vllm_dir,
        script_name="agg_omni_cosmos3_i2v.sh",
        script_args=["--model", "nvidia/Cosmos3-Edge", "--no-guardrails"],
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.xpu_1,
            pytest.mark.post_merge,
            pytest.mark.installs_extra_dependencies,
            pytest.mark.timeout(1200),
            pytest.mark.profiled_vram_gib(12.0),  # GH200 peak 10.2 GiB, plus headroom.
            # Diffusion allocates no KV cache; declare zero for the GPU scheduler.
            pytest.mark.requested_vllm_kv_cache_bytes(0),
        ],
        model="nvidia/Cosmos3-Edge",
        # Omni 0.31's Cosmos pipeline imports media_utils, which requires PyAV.
        # Install it only for this worker; the runtime image intentionally omits it.
        env={"DYN_TEST_ONLY_PIP_INSTALL": VALIDATED_SPECS["av"]},
        health_check_workers=True,
        health_check_worker_count=1,
        request_payloads=[
            I2VPayload(
                body={
                    "prompt": "A red cube on a table rotates slowly.",
                    "size": "256x256",
                    "response_format": "b64_json",
                    "nvext": {
                        "num_inference_steps": 5,
                        "num_frames": 17,
                        "fps": 24,
                        "guidance_scale": 6.0,
                        "seed": 42,
                    },
                },
                expected_video_shape=(17, 256, 256),
                expected_video_fps=24,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "omni_disagg_t2i": VLLMOmniConfig(
        name="omni_disagg_t2i",
        directory=vllm_dir,
        script_name="disagg_omni_glm_image.sh",
        marks=[
            pytest.mark.gpu_2,
            pytest.mark.pre_merge,
            pytest.mark.timeout(1200),
            pytest.mark.skip(
                reason="zai-org/GLM-Image requires ~23GB per GPU across 2 GPUs, exceeds CI capacity"
            ),
        ],
        model="zai-org/GLM-Image",
        request_payloads=[
            ImageGenerationPayload(
                body={
                    "prompt": "A red apple on a white table",
                    "size": "1024x1024",
                    "response_format": "url",
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "omni_text": VLLMOmniConfig(
        name="omni_text",
        directory=vllm_dir,
        script_name="agg_omni.sh",
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.xpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.skip(
                reason="Qwen2.5-Omni-7B requires ~80GB GPU memory, exceeds CI capacity (22GB)"
            ),
        ],
        model="Qwen/Qwen2.5-Omni-7B",
        request_payloads=[
            ChatPayload(
                body={
                    "messages": [{"role": "user", "content": "Say hello"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                },
                repeat_count=1,
                expected_response=["hello", "Hello"],
                expected_log=[],
            ),
        ],
    ),
    "omni_image": VLLMOmniConfig(
        name="omni_image",
        directory=vllm_dir,
        script_name="agg_omni_image.sh",
        script_args=[
            "--vae-use-slicing",
            "--vae-use-tiling",
            "--enforce-eager",
        ],
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.xpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.skip(
                reason="Qwen/Qwen-Image requires ~40GB GPU memory, exceeds CI capacity (22GB)"
            ),
        ],
        model="Qwen/Qwen-Image",
        request_payloads=[
            ImageGenerationPayload(
                body={
                    "prompt": "A red apple on a table",
                    "size": "512x512",
                    "num_inference_steps": 20,
                    "response_format": "url",
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "omni_i2v": VLLMOmniConfig(
        name="omni_i2v",
        directory=vllm_dir,
        script_name="agg_omni_i2v.sh",
        script_args=[
            "--vae-use-slicing",
            "--vae-use-tiling",
            "--enforce-eager",
            "--enable-cpu-offload",
        ],
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.xpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.installs_extra_dependencies,
        ],
        # Wan imports PyAV at load; the image omits it (#15898).
        env={"DYN_TEST_ONLY_PIP_INSTALL": VALIDATED_SPECS["av"]},
        model="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        request_payloads=[
            I2VPayload(
                body={
                    "prompt": "Make it dance",
                    "size": "320x192",
                    "response_format": "url",
                    "nvext": {
                        "num_inference_steps": 5,
                        "num_frames": 9,
                        "guidance_scale": 1.0,
                        "boundary_ratio": 0.875,
                        "guidance_scale_2": 1.0,
                        "seed": 42,
                    },
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "omni_audio": VLLMOmniConfig(
        name="omni_audio",
        directory=vllm_dir,
        script_name="agg_omni_audio.sh",
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.xpu_1,
            pytest.mark.pre_merge,
            pytest.mark.timeout(1200),
        ],
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        request_payloads=[
            AudioSpeechPayload(
                body={
                    "input": "Hello, this is a test of Dynamo audio generation.",
                    "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                    "voice": "vivian",
                    "language": "English",
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    # vLLM defaults to FlashInfer only on SM100 (B200/GB200). CI's Blackwell
    # runners are SM120 and default to FlashAttention, so force it here.
    "omni_audio_flashinfer": VLLMOmniConfig(
        name="omni_audio_flashinfer",
        directory=vllm_dir,
        script_name="agg_omni_audio.sh",
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
        ],
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        request_payloads=[
            AudioSpeechPayload(
                body={
                    "input": "Hello, this is a test of Dynamo audio generation.",
                    "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                    "voice": "vivian",
                    "language": "English",
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[r"Warming up FlashInfer attention"],
                min_duration_s=1.0,
                min_rms=0.01,
            ),
        ],
    ),
    "omni_audex": VLLMOmniConfig(
        name="omni_audex",
        directory=vllm_dir,
        # Audex shares the audio launch script; only the model differs.
        script_name="agg_omni_audio.sh",
        script_args=["--model", "nvidia/Nemotron-Labs-Audex-2B"],
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.xpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            # Profiled with tests/utils/profile_pytest.py on 1x H200: peak
            # 117.6 GiB, unchanged at every probed KV cap (9-75 GiB). vLLM-Omni's
            # audex_tts.yaml sizes each stage as a fraction of *total* device
            # memory (0.4 for the thinker, 0.25 for code2wav) and the aggregated
            # worker forwards no engine memory args to AsyncOmni, so neither
            # --kv-cache-memory-bytes nor --gpu-memory-utilization can cap the
            # footprint from the CLI. Both VRAM markers are therefore omitted:
            # the H200 number is card-relative, not a portable requirement.
            # Re-enable once per-stage memory overrides are plumbed through
            # omni's _build_omni_kwargs, then re-profile on a 24 GiB card.
            pytest.mark.skip(
                reason="Audex peaked at 117.6 GiB on 1x H200; the shipped stage "
                "config sizes stages as a fraction of total device memory and "
                "the worker cannot cap it, so it exceeds CI capacity (24GB)"
            ),
        ],
        model="nvidia/Nemotron-Labs-Audex-2B",
        request_payloads=[
            AudioSpeechPayload(
                body={
                    "model": "nvidia/Nemotron-Labs-Audex-2B",
                    "input": "Hey, this is generated using Dynamo!",
                    # Audex is the only audio model that takes cfg_scale, so it
                    # travels in nvext rather than as an OpenAI field: unknown
                    # keys are dropped silently, so a plumbing regression would
                    # leave guidance unapplied without failing the request.
                    "nvext": {"cfg_scale": 1.5},
                },
                repeat_count=1,
                # Stage 1 is a streaming causal decoder: it emits one ~100 ms
                # delta per yield, the first of which is empty, and the worker
                # concatenates them. Mis-assembling that stream yields a short
                # or silent WAV that still parses, so check the waveform itself:
                # this prompt decodes to ~2.3s at rms ~0.055.
                min_duration_s=1.0,
                min_rms=0.01,
                expected_sample_rate=16000,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    # Known flake (post-merge): URL check fails after 600s with "StageDiffusionProc
    # died during handshake (exit code 143)" — the diffusion child process is
    # SIGTERM'd before the handshake completes. Bumping the timeout will not fix this;
    # needs investigation of why StageDiffusionProc is dying.
    #
    # The XPU variant was disabled in #11592 because it surfaced as
    # `RuntimeError: level_zero backend failed with error: 20
    # (UR_RESULT_ERROR_DEVICE_LOST)`. Note what was already true at that commit:
    # the requested_vllm_kv_cache_bytes mark below was present, and
    # agg_omni_video.sh has sourced gpu_utils.sh since #8916, so the worker was
    # launched with "--kv-cache-memory-bytes 6473647000
    # --gpu-memory-utilization 0.01" and lost the device anyway. The KV budget is
    # therefore not the thing to tune here -- vLLM was already reserving almost
    # none of the card. It is re-enabled with diffusion-side offload instead (see
    # _XPU_EXTRA_ENV), which targets the pool a video model actually fills.
    "omni_t2v": VLLMOmniConfig(
        name="omni_t2v",
        directory=vllm_dir,
        script_name="agg_omni_video.sh",
        script_args=[
            "--vae-use-slicing",
            "--vae-use-tiling",
            "--enforce-eager",
        ],
        marks=[
            pytest.mark.gpu_1,
            pytest.mark.xpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.profiled_vram_gib(16.8),  # actual profiled peak with kv-bytes
            pytest.mark.requested_vllm_kv_cache_bytes(
                6_473_647_000
            ),  # KV cache cap (2x safety over min=3_236_823_040)
            pytest.mark.installs_extra_dependencies,
        ],
        # PyAV for Wan, see omni_i2v.
        env={"DYN_TEST_ONLY_PIP_INSTALL": VALIDATED_SPECS["av"]},
        model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        request_payloads=[
            VideoGenerationPayload(
                body={
                    "prompt": "Dog running on a beach",
                    "size": "480x272",
                    "response_format": "url",
                    "nvext": {
                        "num_inference_steps": 10,
                        "num_frames": 17,
                    },
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
}


# Worker environment applied only when a config runs on XPU, keyed by config name.
#
# Keys set here take precedence over the requested_vllm_kv_cache_bytes mark: the
# dict is merged into the launch env before _prepare_deployment() applies the mark
# with setdefault() (tests/serve/common.py). So an entry naming
# _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES replaces the profiled budget on XPU rather
# than adding to it -- do not do that without a measurement, since the profiler
# chose those values with a deliberate 2x margin over the observed minimum.
#
# For the video configs the KV cache is the wrong pool to squeeze. #11592
# disabled them for UR_RESULT_ERROR_DEVICE_LOST while the profiled cap and its
# accompanying "--gpu-memory-utilization 0.01" were already in effect (see
# omni_t2v above), and omni_cosmos3_edge_i2v declares a cap of literally 0 on the
# grounds that diffusion allocates no KV cache at all. What those workers fill is
# diffusion memory, so that is what gets traded here.
#
# DYN_OMNI_* are vLLM-Omni's own diffusion knobs; every memory flag in
# components/src/dynamo/vllm/omni/args.py declares an env_var, so these reach the
# worker without touching a launch script. That matters because the omni scripts
# differ: agg_omni_video.sh and agg_omni_audio.sh source gpu_utils.sh, while
# agg_omni_i2v.sh and agg_omni_cosmos3.sh deliberately do not -- the latter says
# outright that Cosmos uses diffusion memory rather than the KV-cache budget.
# Going through env also leaves CUDA untouched, since this dict is only consulted
# when detect_target_device() == "xpu".
#
# Offload trades speed for memory. If a config starts failing on the 600s
# VideoGenerationPayload deadline rather than on memory, drop its entry here
# before touching the 1200s pytest timeout.
_XPU_EXTRA_ENV: dict[str, dict[str, str]] = {
    "omni_audio": {"_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES": "536870912"},  # 512 MiB
    # Wan2.1-T2V-1.3B, profiled at 16.8 GiB peak on CUDA. Its script_args already
    # carry --vae-use-slicing/--vae-use-tiling/--enforce-eager but, unlike omni_i2v,
    # not CPU offload -- so that is the one unused lever. The profiled KV cap on the
    # mark is left to stand.
    "omni_t2v": {"DYN_OMNI_ENABLE_CPU_OFFLOAD": "1"},
    # Wan2.2-TI2V-5B is the largest video model here and has no VRAM profile on any
    # device, so it gets the stronger knob: layerwise DiT offload stacks with the
    # --enable-cpu-offload already in its script_args.
    "omni_i2v": {"DYN_OMNI_ENABLE_LAYERWISE_OFFLOAD": "1"},
    # omni_cosmos3_edge_i2v has no entry on purpose: at 12.0 GiB profiled (GH200
    # peak 10.2 GiB) it is the smallest of the three and should fit without trading
    # throughput for memory. If it does drop the device, add
    # {"DYN_OMNI_ENABLE_CPU_OFFLOAD": "1"} here first.
}


def _write_flashinfer_qwen3_tts_stage_config(tmp_path: Path) -> str:
    source = Path(vllm_omni.__file__).parent / "deploy" / "qwen3_tts.yaml"
    config = yaml.safe_load(source.read_text())
    for stage in config["stages"]:
        stage["attention_config"] = {"backend": "FLASHINFER"}
    path = tmp_path / "qwen3_tts_flashinfer.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return str(path)


@pytest.fixture(params=params_with_model_mark(vllm_omni_configs))
def vllm_omni_config_test(request):
    """Fixture that provides different vLLM-Omni test configurations."""
    return vllm_omni_configs[request.param]


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.e2e
def test_omni_serve_deployment(
    vllm_omni_config_test,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_models,
    tmp_path,
):
    """Test dynamo serve deployments with vLLM-Omni configurations."""
    config = dataclasses.replace(
        vllm_omni_config_test, frontend_port=dynamo_dynamic_ports.frontend_port
    )
    extra_env = None
    if detect_target_device() == "xpu" and config.name in _XPU_EXTRA_ENV:
        extra_env = dict(_XPU_EXTRA_ENV[config.name])
    if config.name == "omni_audio_flashinfer":
        extra_env = {
            "DYN_OMNI_STAGE_CONFIGS_PATH": _write_flashinfer_qwen3_tts_stage_config(
                tmp_path
            )
        }
    run_serve_deployment(
        config, request, ports=dynamo_dynamic_ports, extra_env=extra_env
    )
