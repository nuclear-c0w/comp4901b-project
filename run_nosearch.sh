#!/bin/bash
# Run baseline (no search) agent, EM grading, and LLM judge

DATASET="data/nq_test_100.jsonl"
TEMPERATURE=0.3
MAX_TOKENS=512
MAX_WORKERS=10

# Allow overrides
while [[ $# -gt 0 ]]; do
  case $1 in
    # dataset argument removed
    --temperature)
      TEMPERATURE="$2"
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="$2"
      shift 2
      ;;
    --max-workers)
      MAX_WORKERS="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done


# Activate uv venv
source .venv/bin/activate

# Load API key from .env
if [ -f .env ]; then
  export $(grep -E '^OPENAI_API_KEY=' .env | xargs)
fi

# Run baseline agent
echo "Running baseline agent..."
python src/agent.py --mode baseline --dataset data/nq_test_100.jsonl --temperature "$TEMPERATURE" --max-tokens "$MAX_TOKENS" --max-workers "$MAX_WORKERS"

# EM grading
echo "Running EM grading..."
PYTHONPATH=. python grade_with_em.py --input results/predictions_nosearch.jsonl --output results/grading_results_em_nosearch.json

# LLM judge grading
echo "Running LLM judge grading..."
PYTHONPATH=. python grade_with_llm_judge.py --input results/predictions_nosearch.jsonl --model deepseek-chat --api_key "$OPENAI_API_KEY" --output results/grading_results_llm_judge_nosearch.json
