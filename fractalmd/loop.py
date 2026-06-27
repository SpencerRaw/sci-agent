"""CLI entry point for Fractal Science Track A MVP."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from fractalmd.config import load_config
from fractalmd.core.llm import LLMClient
from fractalmd.core.loop import ResearchLoop
from fractalmd.knowledge.forest import KnowledgeForest
from fractalmd.sandbox.local import LocalExecutionBackend
from fractalmd.sandbox.cloud import CloudExecutionBackend
from fractalmd.tools.registry import ToolRegistry
from fractalmd.tasks.definitions import TASK_DEFINITIONS, SYSTEM_CONFIGS
from fractalmd.tasks.queue import TaskQueue, TaskStatus
from fractalmd.utils.logging import setup_logging


def build_sandbox(config, backend_type: str = "local"):
    """Build the appropriate execution backend."""
    if backend_type == "cloud":
        cloud_cfg = config.sandbox.cloud
        return CloudExecutionBackend(
            host=cloud_cfg.host,
            user=cloud_cfg.user,
            key_path=cloud_cfg.key_path,
            gpu_id=cloud_cfg.gpu_id,
        )
    return LocalExecutionBackend()


def register_all_tools(registry: ToolRegistry) -> None:
    """Register all available tools."""
    from fractalmd.tools.literature import search_md_literature, search_semantic_scholar, search_arxiv
    from fractalmd.tools.data_analysis import block_averaging, bootstrap_ci, check_energy_conservation
    from fractalmd.tools.md_analysis import analyze_trajectory, parse_energy_log

    registry.register(
        "search_md_literature", search_md_literature,
        {"description": "Search MD literature across Semantic Scholar and arXiv",
         "parameters": {"properties": {"topic": {"type": "string"}, "max_results": {"type": "integer"}}}},
    )
    registry.register(
        "search_semantic_scholar", search_semantic_scholar,
        {"description": "Search Semantic Scholar for papers",
         "parameters": {"properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}},
    )
    registry.register(
        "block_averaging", block_averaging,
        {"description": "Compute block averages for convergence assessment",
         "parameters": {"properties": {"data": {"type": "array"}, "min_blocks": {"type": "integer"}}}},
    )
    registry.register(
        "bootstrap_ci", bootstrap_ci,
        {"description": "Compute bootstrap confidence intervals",
         "parameters": {"properties": {"data": {"type": "array"}, "n_bootstrap": {"type": "integer"}}}},
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fractal Science Track A — AI Research Agent for MD Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  fractalmd run --task enhanced_sampling --system alanine_dipeptide
  fractalmd run --task free_energy --system trp_cage --backend cloud
  fractalmd list
        """,
    )
    sub = parser.add_subparsers(dest="command", help="Commands")

    # run
    run_parser = sub.add_parser("run", help="Run a research task")
    run_parser.add_argument("--task", required=True, choices=list(TASK_DEFINITIONS),
                            help="Research task domain")
    run_parser.add_argument("--system", default="alanine_dipeptide", choices=list(SYSTEM_CONFIGS),
                            help="MD system to simulate")
    run_parser.add_argument("--backend", default="local", choices=["local", "cloud"],
                            help="Execution backend")
    run_parser.add_argument("--config", default="config.yaml", help="Config file path")
    run_parser.add_argument("--produce-ns", type=float, default=None,
                            help="Override production simulation length in ns")

    # list
    sub.add_parser("list", help="List available tasks and systems")

    args = parser.parse_args()

    if args.command == "list":
        print("\nAvailable Tasks:")
        for name, t in TASK_DEFINITIONS.items():
            print(f"  {name}: {t['description'][:100]}...")
        print("\nAvailable Systems:")
        for name, s in SYSTEM_CONFIGS.items():
            print(f"  {name}: {s['description']}")
        return

    if args.command != "run":
        parser.print_help()
        return

    # Load environment
    load_dotenv()

    # Load config
    cfg = load_config(args.config)
    logger = setup_logging(cfg.logging.level, cfg.logging.file)
    logger.info(f"Starting fractalmd: task={args.task} system={args.system} backend={args.backend}")

    # Validate API keys
    provider = cfg.llm.provider
    key_map = {
        "anthropic": cfg.llm.api_key_anthropic,
        "openai": cfg.llm.api_key_openai,
        "deepseek": cfg.llm.api_key_deepseek,
        "glm": cfg.llm.api_key_glm,
    }
    if not key_map.get(provider.value if hasattr(provider, 'value') else str(provider)):
        logger.error(
            f"No API key found for provider '{provider}'. "
            f"Set the corresponding API key environment variable "
            f"(DEEPSEEK_API_KEY, GLM_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY)"
        )
        sys.exit(1)

    # Build components
    logger.info(f"LLM: {cfg.llm.provider.value} / {cfg.llm.model}  (fallback: {cfg.llm.fallback_provider.value} / {cfg.llm.fallback_model})")
    print(f"  LLM: {cfg.llm.provider.value}  model={cfg.llm.model}  fallback={cfg.llm.fallback_provider.value}/{cfg.llm.fallback_model}")
    llm = LLMClient(cfg.llm)
    sandbox = build_sandbox(cfg, args.backend)
    tools = ToolRegistry()
    register_all_tools(tools)
    kf = KnowledgeForest(cfg.knowledge_forest.get("db_path", "./knowledge_forest.db"))
    logger.info(f"Sandbox: {args.backend}, available={sandbox.is_available()}")
    print(f"  Sandbox: {args.backend}, available={sandbox.is_available()}")

    # Build agents
    from fractalmd.agents.architect import ArchitectAgent
    from fractalmd.agents.pilot import PilotAgent
    from fractalmd.agents.critic import CriticAgent

    architect = ArchitectAgent(llm, cfg.agents.architect, tools, kf)
    pilot = PilotAgent(llm, cfg.agents.pilot, sandbox, tools, kf)
    critic = CriticAgent(llm, cfg.agents.critic, tools, kf)
    logger.info("Agents initialized: Architect, Pilot, Critic")

    # Build task
    task_def = TASK_DEFINITIONS[args.task]
    system_cfg = SYSTEM_CONFIGS[args.system].copy()
    if args.produce_ns is not None:
        # Convert ns to steps
        ts_fs = system_cfg.get("timestep_fs", 2.0)
        system_cfg["produce_steps"] = int(args.produce_ns * 1e6 / ts_fs)

    task = {
        "domain": args.task,
        "system": args.system,
        "description": task_def["description"],
        "system_config": system_cfg,
    }

    # Run loop
    logger.info(f"Starting research loop: {task['domain']} on {task['system']}")
    loop = ResearchLoop(architect, pilot, critic, kf, sandbox, tools)
    result = loop.run(task)

    # Report
    if result.success:
        logger.info(f"Research complete in {result.wall_time_s/3600:.1f} hours")
        logger.info(f"  Hypotheses: {len(result.state.hypotheses)}")
        logger.info(f"  Experiments: {len(result.state.experiments)} successful={sum(1 for e in result.state.experiments if e['success'])}")
        logger.info(f"  Validations: {len(result.state.validations)}")
        logger.info(f"  Insights: {len(result.state.insights)}")
        logger.info(f"  Paper: output/paper_{args.task}.tex")
        print(f"\n{'='*60}")
        print(f"Research Complete — {result.wall_time_s/60:.1f} minutes")
        print(f"  {len(result.state.hypotheses)} hypotheses generated")
        print(f"  {sum(1 for e in result.state.experiments if e['success'])}/{len(result.state.experiments)} experiments successful")
        print(f"  Validations: {[v.get('verdict','?') for v in result.state.validations]}")
        print(f"  Paper saved to: output/paper_{args.task}.tex")
        print(f"{'='*60}")
    else:
        logger.error(f"Research failed: {result.error}")
        print(f"\nResearch failed: {result.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
