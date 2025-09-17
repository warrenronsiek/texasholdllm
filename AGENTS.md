# Repository Guidelines

## Project Structure & Module Organization
- Notebooks live in `llm_book/` (e.g., `chap_2.ipynb`, `pytorch_walkthrough.ipynb`).
- Environment file: `enviornment.yml` (conda). Keep it as the single source of truth.
- If adding Python modules, prefer a `src/texasholdllm/` layout and import from there. Place data under `data/` (git-ignore large/raw files).

## Setup, Build & Run
- Create env: `conda env create -f enviornment.yml -n texasholdllm`
- Activate: `conda activate texasholdllm`
- Build Cython: `python setup.py build_ext --inplace`
- Note: `enviornment.yml` references `-r requirements.txt` via pip; add that file if you need extra Python deps.

## Coding Style & Naming Conventions
- Whenever possible, functions/methods/classes should have cython bindings and be vectorized/batch compatible
- Python: PEP 8 with 4-space indentation; prefer type hints in new code.
- Formatting: use `black` (line length 88) and `isort` for imports. Lint with `ruff` or `flake8` if added.
- Naming: `snake_case` for modules/functions, `PascalCase` for classes, `UPPER_CASE` for constants. Notebooks: `snake_case.ipynb` (e.g., `attention_demo.ipynb`).

## Testing Guidelines
- Framework: `pytest` for any library code added under `src/`.
- Fixtures: try to avoid re-creating test setup boilerplate. Create fixtures and re-use them.
- Conventions: place tests in `tests/`, name files `test_*.py`, functions `test_*`.
- Run: `pytest -q` (optionally `pytest -q --maxfail=1`). Aim for meaningful unit tests around core logic; keep exploratory checks in notebooks.
- Each test should be atomic. Only make multiple assertions per test if there is no alternative.
- One clue you aren't writing atomic tests is if you have several assert statements in sequence. This means you can re-write everything up to the asserts as a fixture, and then have several atomic tests run a single assert against the fixture.
- Each class should have its own test file with associated tests. Try to find an existing test file when adding more tests instead of creating new files. 

E.g. For the purposes of writing atomic tests, do not do:
```python
@pytest.fixture()
def game3_50_seed4():
    return Game(num_players=3, starting_stacks=[50, 50, 50], seed=4, shuffle=False)


def test_append_action_raise_to_and_fold(game3_50_seed4):
    g = game3_50_seed4
    g.append_action("BET 5")  # P0
    g.append_action("RAISE_TO 12")  # P1 makes it 12 total
    g.append_action("FOLD")  # P2
    # P0 calls remaining 7
    g.append_action("CALL")
    assert g.pot == 5 + 7 + 12
    # Ensure to_act moved to next active player (P1)
    assert g.to_act in (0, 1, 2)
```
Instead, do the following:
```python
@pytest.fixture()
def game3_50_seed4():
    g = Game(num_players=3, starting_stacks=[50, 50, 50], seed=4, shuffle=False)
    g.append_action("BET 5")  # P0
    g.append_action("RAISE_TO 12")  # P1 makes it 12 total
    g.append_action("FOLD")  # P2
    # P0 calls remaining 7
    g.append_action("CALL")
    return g


def test_append_action_raise_to_and_fold_pot(game3_50_seed4):
    assert game3_50_seed4.pot == 5 + 7 + 12
    
def test_append_action_raise_to_and_fold_action(game3_50_seed4):
    assert game3_50_seed4.to_act in (0, 1, 2)
```


## Commit & Pull Request Guidelines
- Commits: imperative, concise summaries (e.g., `Add dataset loader`), with a short body when needed. Existing history favors descriptive adds.
- Branches: `feature/…`, `fix/…`, `chore/…`.
- PRs: include purpose, key changes, how to run/verify (e.g., notebook cell/section), and note any env changes (`enviornment.yml`, `requirements.txt`). Add screenshots for notable notebook outputs.

## Security & Data Tips
- Do not commit secrets, credentials, or large raw datasets. Use `git-lfs` or external storage for big files; keep samples small.
- Torch/MPS/GPU: pick device at runtime (CPU/MPS/CUDA) as in the existing notebook; avoid hard-coding.
- Reproducibility: document seeds and data sources; prefer `data/README.md` for dataset notes.