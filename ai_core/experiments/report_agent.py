#!/usr/bin/env python3
"""
Report Agent for ai-core evaluations.

This script reads eval_results.json and uses the OpenAI API to generate
a markdown report with analysis and recommendations.

Usage:
    export OPENAI_API_KEY=sk-...
    python ai_core/experiments/report_agent.py

Output:
    - eval_report.md (in current working directory)
    - Report printed to stdout
"""

import json
import os

from openai import OpenAI


REPORT_SYSTEM_PROMPT = """You are an AI evaluation analyst for the ai-core Python library.

The ai-core library provides reusable AI modules for:
- Text difficulty assessment (CEFR levels A1-C2)
- Content classification (blog, product, landing, documentation, legal, media)
- Speaking evaluation (OPIC, SPAC)
- SEO/GEO scoring

Your task is to analyze evaluation results and provide actionable insights.
You must respond in Korean, using bullet points and clear markdown formatting."""

REPORT_USER_TEMPLATE = """다음은 ai-core 라이브러리의 평가 결과입니다:

```json
{eval_data}
```

위 평가 데이터를 분석하여 다음 내용을 작성해주세요:

## 1. 현재 정확도 요약
- 각 스킬(difficulty_baseline, content_baseline, content_dspy 등)별 정확도를 요약
- content_dspy가 있다면 baseline 대비 개선율 언급

## 2. 문제점 분석
- 오분류된 예제들을 분석하고 패턴 파악
- difficulty: 어떤 레벨에서 혼동이 많은지
- content: 어떤 main_type에서 오분류가 발생하는지
- 명확한 문제점 지적

## 3. 개선 방안
### Difficulty Evaluator 개선
- evaluate_difficulty 함수 개선을 위한 구체적인 2-3가지 제안

### Content Classifier 개선
- classify_content 함수 개선을 위한 구체적인 2-3가지 제안
- DSPy 최적화 결과가 있다면, 추가 최적화 방향 제안

## 4. 우선순위
- 가장 먼저 해결해야 할 문제와 그 이유
- 다음 단계로 진행할 작업 제안

답변은 한국어로, 마크다운 형식의 bullet point로 작성해주세요.
가능하면 구체적인 수치와 예시를 포함해주세요."""


def generate_report() -> None:
    """Generate evaluation report using OpenAI API."""
    # Check for API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        print("Please set it and try again:")
        print("  export OPENAI_API_KEY=sk-...")
        return

    # Read eval results
    input_path = "eval_results.json"
    if not os.path.exists(input_path):
        print(f"ERROR: {input_path} not found.")
        print("Please run 'python ai_core/experiments/run_all_evals.py' first.")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    # Format eval data for the prompt (compact but readable)
    eval_data_str = json.dumps(eval_data, indent=2, ensure_ascii=False)

    # Call OpenAI API
    print("=" * 60)
    print("AI-Core Report Agent")
    print("=" * 60)
    print()
    print("Generating report using gpt-4o-mini...")
    print()

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": REPORT_SYSTEM_PROMPT},
            {"role": "user", "content": REPORT_USER_TEMPLATE.format(eval_data=eval_data_str)},
        ],
        temperature=0.7,
        max_tokens=3000,
    )

    report_content = response.choices[0].message.content or ""

    # Build markdown report with summary header
    timestamp = eval_data.get("timestamp", "Unknown")
    results = eval_data.get("results", {})

    # Build quick stats
    quick_stats = []
    for name, result in results.items():
        acc = result.get("accuracy", 0)
        total = result.get("total", 0)
        correct = result.get("correct", 0)
        quick_stats.append(f"- **{name}**: {acc:.1%} ({correct}/{total})")

    quick_stats_str = "\n".join(quick_stats) if quick_stats else "- 데이터 없음"

    markdown_report = f"""# AI-Core 평가 보고서

**생성 시각**: {timestamp}

## 요약 (Quick Stats)

{quick_stats_str}

---

{report_content}

---

## 다음 단계

1. `python ai_core/experiments/run_all_evals.py` 실행하여 평가 재실행
2. `python ai_core/experiments/report_agent.py` 실행하여 새 보고서 생성
3. GitHub Actions에서 자동 실행 설정 (`ai-core-eval.yml`)

---

*이 보고서는 gpt-4o-mini를 사용하여 자동 생성되었습니다.*
"""

    # Save to file
    output_path = "eval_report.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(markdown_report)

    # Print to stdout
    print("=" * 60)
    print("Generated Report")
    print("=" * 60)
    print()
    print(markdown_report)
    print()
    print("=" * 60)
    print(f"Report saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    generate_report()
