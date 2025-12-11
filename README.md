# ai-core

Shared AI core library for OPIC/SPAC speaking evaluation, Bepicked SEO/GEO scoring, and Lani Korean learning features.

## Installation

```bash
# From git repository
pip install git+ssh://git@github.com/extl/ai-core.git

# For development
git clone git@github.com:extl/ai-core.git
cd ai-core
pip install -e ".[dev]"
```

## Quick Start

```python
from ai_core.text import DifficultyInput, evaluate_difficulty

result = evaluate_difficulty(DifficultyInput(
    text="Hello, how are you?",
    language="en",
))
print(result.level)  # e.g., "A1"
```

## Modules

- **ai_core.llm** - Unified LLM client supporting OpenAI, Anthropic, and Gemini
- **ai_core.speaking** - Speaking evaluation for OPIC and SPAC
- **ai_core.text** - Text analysis (difficulty, summarization)
- **ai_core.seo** - SEO/GEO scoring utilities
- **ai_core.utils** - Shared utilities (logging, JSON formatting)
- **ai_core.experiments** - Evaluation runners for experiments

## Environment Variables

```bash
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
```

## License

MIT
