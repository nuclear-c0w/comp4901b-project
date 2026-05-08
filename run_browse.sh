#!/bin/bash
# Run browsing-augmented agent, EM grading, and LLM judge

DATASET="data/nq_test_100.jsonl"
MAX_STEPS=5
NUM_RESULTS=5
TEMPERATURE=0.3
MAX_TOKENS=512
MAX_WORKERS=10
MAX_CONTENT_LENGTH=8192

# Allow overrides
while [[ $# -gt 0 ]]; do
  case $1 in
    --max-steps)
      MAX_STEPS="$2"
      shift 2
      ;;
    --num-results)
      NUM_RESULTS="$2"
      shift 2
      ;;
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
    --max-content-length)
      MAX_CONTENT_LENGTH="$2"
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

# Run browsing-augmented agent
echo "Running browsing-augmented agent..."
python src/agent.py --mode browse --dataset "$DATASET" --max-steps "$MAX_STEPS" --num-results "$NUM_RESULTS" --temperature "$TEMPERATURE" --max-tokens "$MAX_TOKENS" --max-workers "$MAX_WORKERS" --max-content-length "$MAX_CONTENT_LENGTH"

# EM grading
echo "Running EM grading..."
PYTHONPATH=. python grade_with_em.py --input results/predictions_browse.jsonl --output results/grading_results_em_browse.json

# LLM judge grading
echo "Running LLM judge grading..."
PYTHONPATH=. python grade_with_llm_judge.py --input results/predictions_browse.jsonl --model deepseek-chat --api_key "$OPENAI_API_KEY" --output results/grading_results_llm_judge_browse.json
