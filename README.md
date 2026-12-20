# AI Shopping Assistant

A small Streamlit shopping assistant backed by a local SQLite catalog. You can ask it to find products by category, budget, or organic preference, compare customer ratings, save shopping preferences, review past orders, and confirm a checkout. It can also use an uploaded product image to search for similar items. Gemini powers the chat, request scope check, and image analysis.

## Requirements

- Python 3.12 or newer
- A Google Gemini API key
- [uv](https://docs.astral.sh/uv/) (optional; alternatively use Python's built-in `venv` and `pip`)

## Setup

Clone or open this project, then change into its directory:

```bash
cd shopping_agent
```

### Option A: Set up with uv

Install uv if it is not already installed, then create and populate the project environment from `pyproject.toml`:

```bash
uv sync
```

This creates `.venv` and installs the project dependencies. Activate it if you want to run commands directly inside the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux (bash or zsh)
source .venv/bin/activate
```

You can also run commands through uv without activating the environment (see [Run the app](#run-the-app)).

### Option B: Set up with venv and pip

Create and activate a virtual environment:

```bash
# Windows PowerShell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# macOS/Linux
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the dependencies declared in `pyproject.toml`:

```bash
python -m pip install --upgrade pip
python -m pip install .
```

## Configure API keys

Copy `.env.sample` to `.env` and set at least `GOOGLE_API_KEY` to a valid Gemini API key:

```dotenv
GOOGLE_API_KEY=your_google_api_key
```

The sample also lists optional Groq and LangSmith keys. The current shopping agent uses Google Gemini; those other keys are not required for the default app. Keep `.env` private and do not commit real API keys.

## Run the app

From the project directory, start Streamlit:

```bash
# With uv
uv run streamlit run app.py

# With the activated venv
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). Enter requests such as “show organic honey under $20 with a rating above 4” or upload a product image in the sidebar. The assistant asks before placing an order; it only checks out after you confirm.

## Data and other scripts

`store.db` is the local SQLite database containing the sample product catalog, reviews, orders, and saved preferences. The app uses the existing database in the project directory and adds its preference/order identity schema when the shopping agent starts.

To initialize or reseed the sample catalog and reviews, run:

```bash
# With uv
uv run python setup_db.py

# With the activated venv
python setup_db.py
```

This script replaces the reviews and inserts/replaces the sample products. It does not delete existing orders. `reviews_api.py` contains helpers for reading product ratings, and `shopping_agent.py` contains the agent, catalog tools, and SQLite interactions.

## Project files

- `app.py` — Streamlit chat interface and image upload flow.
- `shopping_agent.py` — Gemini-powered agent, product search, ratings, checkout, order history, and preference memory.
- `reviews_api.py` — rating queries over the reviews table.
- `setup_db.py` — creates and seeds the SQLite catalog and review data.
- `store.db` — local demo database.
- `resources/` — sample product images.
- `pyproject.toml` — Python version and dependency declarations.
