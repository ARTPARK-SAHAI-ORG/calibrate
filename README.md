# Calibrate

[![WhatsApp](https://img.shields.io/badge/WhatsApp-Join%20Community-25D366?logo=whatsapp&logoColor=white)](https://chat.whatsapp.com/JygDNcZ943a3VmZDXYMg5Z)
[![codecov](https://codecov.io/gh/ARTPARK-SAHAI-ORG/calibrate/branch/main/graph/badge.svg)](https://codecov.io/gh/ARTPARK-SAHAI-ORG/calibrate)
[![License: AGPL v3][agpl-shield]][agpl]

Core engine powering [Calibrate](https://calibrate.artpark.ai), a framework for evaluating AI agents which let you move from slow, manual testing to a fast, automated, and repeatable testing process for your entire agent stack:

- `Text to Text (LLMs)`: Evaluate the response quality and tool calling of your LLMs for multi-turn conversations and find the find LLM for your agent
- `Human alignment`: Create LLM judges to make your evaluations scalable and reliable with human in the loop.
- `Speech to Text (STT)`: Benchmark multiple providers (Google, Sarvam, ElevenLabs and more) on your dataset across 10+ indic languages using metrics optimised for agentic use cases
- `Text to Speech (TTS)`: Benchmark generated speech by multiple providers automatically using an Audio LLM Judge across 10+ indic languages
- `Simulations`: Simulate realistic conversations using realistic user personas and scenarios to test failure modes for your agent (including interruptions for voice agents)


## Installation

```bash
pip install calibrate-agent
```

## Usage

```bash
calibrate-agent              # Interactive main menu
calibrate-agent stt          # Benchmark STT providers
calibrate-agent tts          # Benchmark TTS providers
calibrate-agent llm          # Interactive LLM evaluation
calibrate-agent simulations  # Interactive text or voice simulations
```

- [CLI Documentation](https://docs.calibrate.artpark.ai/cli/overview)

## Contributing

For the web version, see the [frontend](https://github.com/ARTPARK-SAHAI-ORG/calibrate-frontend) and [backend](https://github.com/ARTPARK-SAHAI-ORG/calibrate-backend) repositories.

Install development dependencies once (requires [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --extra dev
```

### Running tests

Run the full test suite:

```bash
uv run pytest tests/
```

### Pre-commit

Enable the project's git hooks so the pre-commit test
runner fires on commits to `main`:

```bash
git config core.hooksPath .githooks
```

Every contributor needs to run it once.

### Docs

- A pull request that changes `calibrate_agent/` must also change `docs/`, or have a `Docs:` line in its description (see `.github/pull_request_template.md`). `Docs: draft` makes a bot write the docs after the merge and open a pull request with them.

## Citation

If you use Calibrate in your work, please cite it:

```bibtex
@software{calibrate2026,
  author = {Dalmia, Aman and Doshi, Jigar},
  title  = {Calibrate: An open-source framework for evaluating AI agents},
  year   = {2026},
  url    = {https://calibrate.artpark.ai},
  note   = {Source code: \url{https://github.com/ARTPARK-SAHAI-ORG}}
}
```

## License

This project is licensed under the [GNU Affero General Public License v3.0][agpl]. See [LICENSE.md](LICENSE.md).

[agpl]: https://www.gnu.org/licenses/agpl-3.0
[agpl-shield]: https://img.shields.io/badge/License-AGPL_v3-blue.svg
