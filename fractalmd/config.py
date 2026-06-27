"""Configuration loader: YAML + environment variables."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import os
import re
import yaml


class LLMProvider(Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    DEEPSEEK = "deepseek"
    GLM = "glm"


@dataclass
class LLMConfig:
    provider: LLMProvider = LLMProvider.DEEPSEEK
    model: str = "deepseek-chat"
    max_tokens: int = 16384
    temperature: float = 0.7
    fallback_provider: LLMProvider = LLMProvider.GLM
    fallback_model: str = "glm-4"
    api_key_anthropic: str = ""
    api_key_openai: str = ""
    api_key_deepseek: str = ""
    api_key_glm: str = ""
    api_base_deepseek: str = "https://api.deepseek.com/v1"
    api_base_glm: str = "https://open.bigmodel.cn/api/paas/v4"


@dataclass
class CloudConfig:
    host: str = ""
    user: str = "ubuntu"
    key_path: str = "~/.ssh/cloud_gpu_rsa"
    gpu_id: int = 0


@dataclass
class ResourceQuotaConfig:
    max_time_s: int = 7200
    max_cost_usd: float = 15.0
    max_gpu_memory_mb: int = 24000


@dataclass
class SandboxConfig:
    default_backend: str = "local"
    cloud: CloudConfig = field(default_factory=CloudConfig)
    resource_quota: ResourceQuotaConfig = field(default_factory=ResourceQuotaConfig)


@dataclass
class PilotConfig:
    max_code_retries: int = 5
    simulation_timeout_s: int = 7200


@dataclass
class CriticConfig:
    bootstrap_samples: int = 1000
    energy_drift_threshold_pct: float = 2.0


@dataclass
class ArchitectConfig:
    max_hypotheses_per_task: int = 3


@dataclass
class AgentsConfig:
    pilot: PilotConfig = field(default_factory=PilotConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    architect: ArchitectConfig = field(default_factory=ArchitectConfig)


@dataclass
class TaskConfig:
    default_system: str = "alanine_dipeptide"
    produce_ns: float = 1.0


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str = "./logs/fractalmd.log"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    knowledge_forest: dict = field(default_factory=lambda: {"db_path": "./knowledge_forest.db"})
    agents: AgentsConfig = field(default_factory=AgentsConfig)
    tasks: TaskConfig = field(default_factory=TaskConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")


def _interpolate_env(value: str) -> str:
    """Replace ${VAR} patterns with environment variable values."""

    def _replace(match):
        return os.environ.get(match.group(1), "")

    return _VAR_PATTERN.sub(_replace, value)


def _interpolate_dict(data: dict) -> dict:
    """Recursively interpolate environment variables in dict values."""
    result = {}
    for k, v in data.items():
        if isinstance(v, str):
            result[k] = _interpolate_env(v)
        elif isinstance(v, dict):
            result[k] = _interpolate_dict(v)
        else:
            result[k] = v
    return result


def load_config(path: str = "config.yaml") -> Config:
    """Load configuration from YAML file with environment variable interpolation.

    Also loads API keys from environment variables if not set in YAML.
    """
    raw = {}
    if Path(path).exists():
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    raw = _interpolate_dict(raw)

    llm_raw = raw.get("llm", {})
    llm = LLMConfig(
        provider=LLMProvider(llm_raw.get("provider", "deepseek")),
        model=llm_raw.get("model", "deepseek-chat"),
        max_tokens=llm_raw.get("max_tokens", 16384),
        temperature=llm_raw.get("temperature", 0.7),
        fallback_provider=LLMProvider(llm_raw.get("fallback_provider", "glm")),
        fallback_model=llm_raw.get("fallback_model", "glm-4"),
        api_key_anthropic=llm_raw.get("api_key", "") or os.environ.get("ANTHROPIC_API_KEY", ""),
        api_key_openai=os.environ.get("OPENAI_API_KEY", ""),
        api_key_deepseek=llm_raw.get("api_key", "") or os.environ.get("DEEPSEEK_API_KEY", ""),
        api_key_glm=os.environ.get("GLM_API_KEY", ""),
        api_base_deepseek=llm_raw.get("api_base_deepseek", "https://api.deepseek.com/v1"),
        api_base_glm=llm_raw.get("api_base_glm", "https://open.bigmodel.cn/api/paas/v4"),
    )

    sandbox_raw = raw.get("sandbox", {})
    cloud_raw = sandbox_raw.get("cloud", {})
    quota_raw = sandbox_raw.get("resource_quota", {})
    sandbox = SandboxConfig(
        default_backend=sandbox_raw.get("default_backend", "local"),
        cloud=CloudConfig(
            host=cloud_raw.get("host", ""),
            user=cloud_raw.get("user", "ubuntu"),
            key_path=cloud_raw.get("key_path", "~/.ssh/cloud_gpu_rsa"),
            gpu_id=cloud_raw.get("gpu_id", 0),
        ),
        resource_quota=ResourceQuotaConfig(
            max_time_s=quota_raw.get("max_time_s", 7200),
            max_cost_usd=quota_raw.get("max_cost_usd", 15.0),
            max_gpu_memory_mb=quota_raw.get("max_gpu_memory_mb", 24000),
        ),
    )

    agents_raw = raw.get("agents", {})
    pilot_raw = agents_raw.get("pilot", {})
    critic_raw = agents_raw.get("critic", {})
    architect_raw = agents_raw.get("architect", {})
    agents = AgentsConfig(
        pilot=PilotConfig(
            max_code_retries=pilot_raw.get("max_code_retries", 5),
            simulation_timeout_s=pilot_raw.get("simulation_timeout_s", 7200),
        ),
        critic=CriticConfig(
            bootstrap_samples=critic_raw.get("bootstrap_samples", 1000),
            energy_drift_threshold_pct=critic_raw.get("energy_drift_threshold_pct", 2.0),
        ),
        architect=ArchitectConfig(
            max_hypotheses_per_task=architect_raw.get("max_hypotheses_per_task", 3),
        ),
    )

    tasks_raw = raw.get("tasks", {})
    tasks = TaskConfig(
        default_system=tasks_raw.get("default_system", "alanine_dipeptide"),
        produce_ns=tasks_raw.get("produce_ns", 1.0),
    )

    logging_raw = raw.get("logging", {})
    logging_cfg = LoggingConfig(
        level=logging_raw.get("level", "INFO"),
        file=logging_raw.get("file", "./logs/fractalmd.log"),
    )

    kf_raw = raw.get("knowledge_forest", {})

    return Config(
        llm=llm,
        sandbox=sandbox,
        knowledge_forest=kf_raw,
        agents=agents,
        tasks=tasks,
        logging=logging_cfg,
    )
