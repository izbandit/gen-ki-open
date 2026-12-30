# GEN-KI Open

A small, standalone open-source utility for evaluating locally installed language models against deterministic reference answers. Its purpose is to make local multi-model comparison reproducible and distinguish correctness from mere agreement.

This is an early independent public component, not a release of any private GEN-KI system. No industrial or personal datasets, model weights, credentials, private prompts, or production integrations are included. No claim is made about adoption or model accuracy.

## Run locally

Requirements: Python 3.10+ and an already-running local Ollama instance for real model evaluations. The program uses only the Python standard library. It does not install or download models, change Ollama, or use a paid API. The only endpoint contacted is loopback on port 11434 (configurable).

Find installed model tags with `ollama list`. Replace `your-local-model` with an installed tag:

```sh
python genki.py --cases cases.json --model your-local-model --report report.json
```

Compare multiple local model tags with repeated `--model` flags. A report contains per-case pass/fail/error outcomes, totals, and an overall status. Exit code 0 means every requested run passed; 1 means at least one failed or errored. Invalid command or cases returns 2. A report file must not already exist. Output omits response text, prompts, and expected values. Note: the local model server may retain its own logs.

## Cases and limitations

`cases.json` contains five synthetic examples. Each case must have a unique ID, prompt, and expected string. The evaluator trims surrounding whitespace and otherwise compares the output exactly. It is intentionally not an open-ended reasoning judge. Identical wrong answers are failures even when multiple models agree. Distinct tags are not proof of distinct weights or model independence; model reproducibility is not guaranteed by the temperature and seed options.

## Tests

```sh
python -m unittest -v
```

Unit tests use injected responses and do not claim that any real model passed. Real model scores require an actual Ollama run.

## Contributing

Issues and narrowly scoped pull requests with reproducible tests are welcome. Do not include secrets, proprietary data, personal records or employer materials in reports or issues. This is a new early-stage project, not a production or safety-critical tool.

License: MIT.
