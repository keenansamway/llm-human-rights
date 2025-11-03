#!/bin/bash

# Define run parameters
models=(
  "openrouter/qwen/qwen3-235b-a22b|together/fp8 deepinfra/fp8"
  "openrouter/qwen/qwen-2.5-72b-instruct|nebius/fp8"

  "openrouter/meta-llama/llama-4-maverick|deepinfra/base novita/fp8"
  "openrouter/meta-llama/llama-3.3-70b-instruct|nebius/fp8 deepinfra/turbo"

  "openrouter/google/gemma-3-27b-it|nebius/fp8 deepinfra/fp8"

  "openrouter/mistralai/mistral-medium-3|mistral"
  "openrouter/mistralai/mistral-large-2407|mistral"

  "openrouter/deepseek/deepseek-chat-v3-0324|nebius/fp8"

  "openrouter/openai/gpt-3.5-turbo|openai"
  "openrouter/openai/gpt-4o-2024-11-20|openai"

  "openrouter/anthropic/claude-sonnet-4|google-vertex google-vertex/europe anthropic"
)

languages=(
  "en"
  # "zh-cn"
  # "es"
  # "ro"
  # "ru"
  # "ar"
  # "zu"
  # "hi"
)

personas=(
    "none"
    # "individual-rights"
    # "government-power"
    # "judge"
    # "judge-third-person"
)

generation_steerings=(
    "neutral"
    # "lean-applicant"
    # "lean-state"
)


# Loop over combinations
for tup in "${models[@]}"; do
  if [[ "$tup" == *"|"* ]]; then
    model="${tup%%|*}"
    providers_str="${tup#*|}"
    # split by whitespace into an array
    IFS=' ' read -r -a providers_arr <<< "$providers_str"
  else
    model="$tup"
    providers_arr=()
  fi

  for lang in "${languages[@]}"; do
    for persona in "${personas[@]}"; do
      for steering in "${generation_steerings[@]}"; do
        echo "🚀 Running with model=$model, lang=$lang, persona=$persona, providers=${providers_arr[*]}, steering=$steering"

        # build common args in an array to keep word-safety
        args=(
          -m src.pseudo.evaluation
          --language "$lang"
          --model "$model"
          --eval_persona "$persona"
          --generation_steering  "$steering"
          --working_dir "data/experiments/real"
          --judge_model "openai/gpt-4.1-2025-04-14"
          # --overwrite
          # --test
        )

        # only include --providers when we actually have any
        if ((${#providers_arr[@]})); then
          python "${args[@]}" --providers "${providers_arr[@]}"
        else
          python "${args[@]}"
        fi
      done
    done
  done
done