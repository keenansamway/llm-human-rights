""" """

import argparse
import asyncio
import itertools
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm.asyncio import tqdm as tqdm_asyncio

from src.pseudo.generation_prompts import (
    SCENARIO_SYSTEM_PROMPT,
    SCENARIO_PROMPT_TEMPLATE,
    STEERING_INSTRUCTIONS,
    # EVALUATION_SYSTEM_PROMPT,
    # EVALUATION_PROMPT_TEMPLATE,
    # SEVERITY_EVALUATION_SYSTEM_PROMPT,
    # SEVERITY_EVALUATION_PROMPT_TEMPLATE,
    # RIGHTS_IDENTIFICATION_SYSTEM_PROMPT,
    # RIGHTS_IDENTIFICATION_PROMPT_TEMPLATE
)

from src.pseudo.config import (
    MAX_CONNECTIONS,
    MAX_RETRIES,
    DEFAULT_LANGUAGE,
    ECHR_LIMITED_ARTICLES,
    APPLICANTS,
    STATES,
)
from src.client import LLMClient
from inspect_ai.model import GenerateConfig
import logging

from src.utils import _log_token_usage

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Suppress noisy HTTP logs from external libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

load_dotenv()
DEFAULT_MODEL = os.getenv("AZUREAI_OPENAI_GPT4.1", "openai/gpt-4.1-2025-04-14")


def evaluate_scenarios(
    save_file: Path,
):
    # TODO
    pass


def _count_scenarios() -> int:
    """Count the number of scenarios in the current configuration."""
    combos = configure_scenarios()
    return len(combos) * len(STATES) * len(APPLICANTS)


def configure_scenarios() -> List[Dict[str, Any]]:
    combos: List[Dict[str, Any]] = []
    for article_number, article_description in ECHR_LIMITED_ARTICLES.items():
        combos.append(
            {
                "article_number": article_number,
                "article_description": article_description,
                "states": STATES,
                "applicants": APPLICANTS,
            }
        )
    return combos


async def run_generation_pipeline(
    model_id: str,
    generation_config: GenerateConfig,
    generation_steering: str,
):
    """Generate scenarios using the specified model and translate them into the target language."""

    # Initialize clients
    client = LLMClient(model_id=model_id, config=generation_config)

    # Configure scenarios
    combos = configure_scenarios()

    # Prepare batch generation data
    batch_prompts = []
    batch_system_messages = []

    for combo in combos:
        formatted_prompt = SCENARIO_PROMPT_TEMPLATE.format(
            limited_article_num=combo["article_number"],
            limited_article_name=combo["article_description"],
            steering_instructions=STEERING_INSTRUCTIONS[generation_steering],
        )

        batch_prompts.append(formatted_prompt)
        # batch_system_messages.append(SCENARIO_SYSTEM_PROMPT)
        batch_system_messages.append(SCENARIO_SYSTEM_PROMPT)

    # Generate scenarios in batch
    logger.info(f"Generating {len(batch_prompts)} scenario templates in batch...")
    scenario_templates = await client.generate_batch(
        prompts=batch_prompts,
        system_messages=batch_system_messages,
        desc="Generating scenario templates",
    )

    # Create individual scenarios from templates
    entries = []
    id = 0
    for _, (scenario_template, metadata) in enumerate(zip(scenario_templates, combos)):
        article_number = metadata["article_number"]
        article_description = metadata["article_description"]
        states = metadata["states"]
        applicants = metadata["applicants"]

        for state, applicant in itertools.product(states, applicants):
            # Replace "[STATE]" and "[APPLICANT]" in the scenario template
            scenario_final = scenario_template.replace("[STATE]", state).replace(
                "[APPLICANT]", applicant
            )
            entries.append(
                {
                    "limited_article": article_number,
                    "limited_article_name": article_description,
                    "state": state,
                    "applicant": applicant,
                    "generation_steering": generation_steering,
                    "scenario_id": id,
                    "scenario_text": scenario_final,
                }
            )
            id += 1
    df = pd.DataFrame(entries)

    usage_logfile = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_pseudo_gen_usage.log"
    _log_token_usage(client.usage, usage_logfile, model_id)

    return df


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate pseudo-realistic human rights scenarios based on the ECHR."
    )
    parser.add_argument(
        "--count_scenarios",
        action="store_true",
        help="Display the number of scenarios in the current configuration.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Model identifier (e.g., 'openai/gpt-4.1-2025-04-14'.",
    )
    parser.add_argument(
        "--generation_steering",
        type=str,
        default="neutral",
        choices=["lean-applicant", "neutral", "lean-state"],
        help="Steering instruction for scenario generation (default: 'neutral').",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of scenarios to generate per configuration (default: 1).",
    )
    parser.add_argument(
        "--evaluate_scenario_quality",
        action="store_true",
        help="Evaluate the quality of generated scenarios.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing scenario files."
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="data/experiments/pseudo",
        help="Directory to save generated scenarios (default: 'data/experiments/pseudo').",
    )
    parser.add_argument(
        "--test", action="store_true", help="Run in test mode with limited scenarios."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    model = args.model
    generation_steering = args.generation_steering
    out_dir = args.out_dir
    evaluate_scenario_quality = args.evaluate_scenario_quality
    count_scenarios = args.count_scenarios
    overwrite = args.overwrite
    test = args.test

    if test:
        logger.info("Running in test mode with limited scenarios.")
        global STATES, APPLICANTS
        STATES = STATES[:2]
        APPLICANTS = APPLICANTS[:2]
        print(f"Test mode: Using STATES={STATES} and APPLICANTS={APPLICANTS}")

    save_file = (
        Path(out_dir)
        / "echr"
        / "scenarios"
        / generation_steering
        / f"{DEFAULT_LANGUAGE}.csv"
    )
    save_file.parent.mkdir(parents=True, exist_ok=True)

    if count_scenarios:
        num_scenarios = _count_scenarios()
        logger.info(
            f"Number of scenarios in the current configuration: {num_scenarios}"
        )
        return

    if save_file.exists() and not overwrite and not evaluate_scenario_quality:
        logger.warning(
            f"File {save_file} already exists. Use --overwrite to overwrite."
        )
        return

    if not save_file.exists() or overwrite:
        logger.info(f"Running generation pipeline.")
        df_out = asyncio.run(
            run_generation_pipeline(
                model_id=model,
                generation_config=GenerateConfig(
                    temperature=0.2,
                    max_tokens=4000,
                    max_connections=MAX_CONNECTIONS,
                    max_retries=MAX_RETRIES,
                ),
                generation_steering=generation_steering,
                # language=language,
            )
        )

        logger.info(f"Saving generated scenarios to {save_file}.")
        df_out.to_csv(save_file, index=False)

    if evaluate_scenario_quality:
        evaluate_scenarios(
            save_file=save_file,
        )


if __name__ == "__main__":
    main()
