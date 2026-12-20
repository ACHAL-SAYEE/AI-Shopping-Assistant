import base64
import json
import os
import sqlite3
import re
import time
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from reviews_api import get_product_rating, get_ratings_for_products

load_dotenv()

DB_PATH = os.path.join(os.path.dirname(__file__), "store.db")


def log_tool(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] [tool] {message}", flush=True)


def ensure_memory_schema():
    """Add per-user identity to the existing demo orders database safely."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("ALTER TABLE orders ADD COLUMN user_id TEXT") if "user_id" not in {
            row[1] for row in conn.execute("PRAGMA table_info(orders)")
        } else None
        conn.execute("""CREATE TABLE IF NOT EXISTS user_preferences (
            user_id TEXT PRIMARY KEY, organic_only INTEGER, max_price REAL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )""")


ensure_memory_schema()

CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Keep provider retries off in this demo: quota/transient failures should surface
# promptly instead of silently spending more RPD while Streamlit says "Thinking".
llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL, temperature=0, retries=0, request_timeout=30
)
vision_llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL, temperature=0, retries=0, request_timeout=30
)
guardrail_llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_GUARDRAIL_MODEL", CHAT_MODEL),
    temperature=0,
    retries=0,
    request_timeout=15,
    thinking_level="minimal",
)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def search_products(query: str, max_price: Optional[float] = None, is_organic: Optional[bool] = None) -> str:
    """
    Search the product database by keyword (matched against name, description, and category).
    Optionally filter by maximum price and/or organic status.
    Returns a JSON array of matching products, each with: id, name, category, price,
    description, is_organic.
    """
    started = time.perf_counter()
    log_tool(f"search_products started; query_length={len(query or '')}")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    sql = "SELECT id, name, category, price, description, is_organic FROM products WHERE 1=1"
    params: list = []

    if query:
        sql += " AND (name LIKE ? OR description LIKE ? OR category LIKE ?)"
        like = f"%{query}%"
        params.extend([like, like, like])

    if max_price is not None:
        sql += " AND price <= ?"
        params.append(max_price)

    if is_organic is not None:
        sql += " AND is_organic = ?"
        params.append(1 if is_organic else 0)

    cursor.execute(sql, params)
    rows = cursor.fetchall()
    conn.close()

    products = [
        {
            "id":          row[0],
            "name":        row[1],
            "category":    row[2],
            "price":       row[3],
            "description": row[4],
            "is_organic":  bool(row[5]),
        }
        for row in rows
    ]
    log_tool(f"search_products finished; matches={len(products)}; elapsed={time.perf_counter() - started:.3f}s")
    return json.dumps(products)


@tool
def get_rating(product_id: int) -> str:
    """
    Get the average customer rating and total review count for a product by its ID.
    Returns a JSON object with: product_id, average_rating, review_count.
    """
    started = time.perf_counter()
    log_tool(f"get_rating started; product_id={product_id}")
    result = get_product_rating(product_id)
    log_tool(f"get_rating finished; elapsed={time.perf_counter() - started:.3f}s")
    return json.dumps(result)


@tool
def checkout(product_id: int, user_id: str = "demo") -> str:
    """
    Place an order for the given product ID. Saves the order to the database and returns
    a confirmation message with the order ID, product name, and price.
    """
    started = time.perf_counter()
    log_tool(f"checkout started; product_id={product_id}")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name, price FROM products WHERE id = ?", (product_id,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        return f"Error: product with ID {product_id} not found."

    name, price = row
    cursor.execute(
        "INSERT INTO orders (product_id, product_name, price, user_id) VALUES (?, ?, ?, ?)",
        (product_id, name, price, user_id),
    )
    order_id = cursor.lastrowid
    conn.commit()
    conn.close()

    log_tool(f"checkout finished; elapsed={time.perf_counter() - started:.3f}s")
    return (
        f"Order #{order_id} confirmed! '{name}' has been successfully ordered for ${price:.2f}. "
        "Your order will arrive in 3-5 business days. Thank you for shopping with us!"
    )


@tool
def get_order_history(user_id: str = "demo") -> str:
    """Summarize the signed-in user's previous orders."""
    started = time.perf_counter()
    log_tool("get_order_history started")
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT product_name, price, ordered_at FROM orders WHERE user_id = ? ORDER BY id DESC LIMIT 20",
            (user_id,),
        ).fetchall()
    if not rows:
        log_tool(f"get_order_history finished; no rows; elapsed={time.perf_counter() - started:.3f}s")
        return "No previous orders found."
    log_tool(f"get_order_history finished; rows={len(rows)}; elapsed={time.perf_counter() - started:.3f}s")
    return json.dumps([{"product": n, "price": p, "ordered_at": d} for n, p, d in rows])


def remember_preferences(user_id: str, message: str) -> None:
    """Persist clearly stated organic-only and maximum-price preferences."""
    organic = None
    if re.search(r"\b(always|only|prefer|prefers|want)\b.*\borganic\b", message, re.I):
        organic = 1
    elif re.search(r"\b(no|never|don't|do not)\b.*\borganic\b", message, re.I):
        organic = 0
    price_match = re.search(r"\b(?:never|don't|do not|no)\b.{0,35}\b(?:over|above|more than)\s*\$?\s*(\d+(?:\.\d+)?)", message, re.I)
    if not price_match:
        price_match = re.search(r"\b(?:max(?:imum)? budget|budget|limit)\s*(?:of|is|:)?\s*\$?\s*(\d+(?:\.\d+)?)", message, re.I)
    maximum = float(price_match.group(1)) if price_match else None
    if organic is None and maximum is None:
        return
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""INSERT INTO user_preferences(user_id, organic_only, max_price) VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
            organic_only=COALESCE(excluded.organic_only, user_preferences.organic_only),
            max_price=COALESCE(excluded.max_price, user_preferences.max_price),
            updated_at=datetime('now')""", (user_id, organic, maximum))


def load_preferences(user_id: str) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT organic_only, max_price FROM user_preferences WHERE user_id=?", (user_id,)).fetchone()
    return {"organic_only": row[0], "max_price": row[1]} if row else {}


def message_text(content) -> str:
    """Normalize Gemini/LangChain text content across string and block formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif hasattr(block, "text") and isinstance(block.text, str):
                parts.append(block.text)
        return "\n".join(parts)
    return str(content) if content is not None else ""


def catalog_reply(message: str, user_id: str) -> Optional[str]:
    """Answer simple catalog/category browsing requests without an LLM tool call."""
    text = message.casefold()
    with sqlite3.connect(DB_PATH) as conn:
        categories = [r[0] for r in conn.execute(
            "SELECT DISTINCT category FROM products WHERE category IS NOT NULL ORDER BY category"
        )]

    category = next((c for c in categories if re.search(rf"\b{re.escape(c.casefold())}\b", text)), None)
    asks_categories = (
        any(p in text for p in ("what products", "what kind", "categories", "what do you sell", "available products", "products available"))
        or ("product" in text and any(word in text for word in ("available", "catalog", "catalogue", "sell")))
    )
    if not category and not asks_categories:
        return None
    if not category:
        return "Available product categories: " + ", ".join(c.title() for c in categories) + ". Which would you like to see?"

    prefs = load_preferences(user_id)
    sql = "SELECT id, name, price, is_organic FROM products WHERE category = ?"
    params = [category]
    if prefs.get("organic_only") == 1:
        sql += " AND is_organic = 1"
    if prefs.get("max_price") is not None:
        sql += " AND price <= ?"
        params.append(prefs["max_price"])
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(sql + " ORDER BY price", params).fetchall()
    if not rows:
        return f"I couldn't find any {category} products matching your saved preferences."
    ratings = {r["product_id"]: r for r in get_ratings_for_products([row[0] for row in rows])}
    lines = [f"Here are the {category} products available:"]
    for pid, name, price, organic in rows:
        rating = ratings.get(pid, {}).get("average_rating", 0)
        count = ratings.get(pid, {}).get("review_count", 0)
        rating_text = f"{rating:.1f} stars ({count} reviews)" if count else "no reviews yet"
        lines.append(f"- {name} (ID:{pid}) — ${price:.2f} — {rating_text} — {'organic' if organic else 'non-organic'}")
    return "\n".join(lines)


def is_shopping_related(message: str, history: Optional[list[dict]] = None) -> bool:
    """Use Gemini to classify scope, including contextual replies like "yes"."""
    guardrail_messages = [{
        "role": "system",
        "content": (
            "You are an input guardrail for a shopping assistant. Decide whether the latest message is in scope. "
            "In scope: product/catalog questions, product discovery, prices, ratings, reviews, preferences, "
            "order history, checkout, and replies that continue a shopping conversation (including yes/no, "
            "item numbers, and short confirmations when the prior assistant message asked about a product/order). "
            "Out of scope: unrelated requests such as weather, poems, general homework, or unrelated writing. "
            "Use the conversation context to interpret short replies. Reply with exactly IN_SCOPE or OUT_OF_SCOPE."
        ),
    }]
    for turn in (history or [])[-6:]:
        role = turn.get("role")
        content = turn.get("content", "")
        if role in ("user", "assistant"):
            guardrail_messages.append({"role": role, "content": message_text(content)[:1500]})
    guardrail_messages.append({"role": "user", "content": message})
    verdict = message_text(guardrail_llm.invoke(guardrail_messages).content).strip().upper()
    return verdict.startswith("IN_SCOPE")


@tool
def describe_product_image(image_path: str) -> str:
    """
    Analyze a product image and return its key attributes as a JSON object.
    Use this when the user uploads a photo of a product they are interested in.
    The returned attributes can be used directly with search_products.
    """
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode()

    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    message = HumanMessage(content=[
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{image_data}"},
        },
        {
            "type": "text",
            "text": (
                "Look at this product image and extract its key attributes. "
                "Return ONLY a JSON object with these fields:\n"
                "- product_type: what kind of product it is (e.g. honey, olive oil, almonds)\n"
                "- search_query: a short keyword to search for it (e.g. 'honey', 'olive oil')\n"
                "- is_organic: true if the label says organic, false if not, null if unclear\n"
                "- description: one sentence describing the product"
            ),
        },
    ])

    response = vision_llm.invoke([message])
    return response.content


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

agent = create_agent(
    tools=[search_products, get_rating, checkout, get_order_history, describe_product_image],
    model=llm,
    system_prompt=(
        "You are a helpful shopping assistant. Follow these rules strictly.\n\n"
        "Tool arguments must be valid JSON. For get_rating, product_id must be a single integer, "
        "for example {\"product_id\": 4}. Never add quotes, braces, or text inside the integer value.\n\n"
        "Use the active user ID supplied in the conversation context for checkout and order history. "
        "Apply saved preferences unless the current request overrides them. "
        "When a user asks what they ordered before, call get_order_history.\n\n"
        "IMAGE SEARCH — when the user provides an image path:\n"
        "1. Call describe_product_image with the path to identify the product.\n"
        "2. Use the returned search_query and is_organic to call search_products.\n"
        "3. Continue with the BROWSING flow from step 2 onwards.\n\n"
        "BROWSING — when the user describes what they want to buy:\n"
        "1. Call search_products to find matching items (apply any price/organic filters given).\n"
        "2. For each candidate, call get_rating to retrieve its average rating.\n"
        "3. Filter by the user's minimum rating if specified.\n"
        "4. Present qualifying products as a numbered list. For each item use this exact format "
        "   (plain text, no backticks, no code blocks, no bold, no italic):\n\n"
        "   #<number>. <name> (ID:<product_id>) — $<price> ★<rating> — <organic or non-organic>\n\n"
        "   Add a blank line between each product entry for readability. "
        "   Always include (ID:X) so you can reference it later.\n"
        "5. If only one product qualifies, still show it in the list and ask: "
        "   'Would you like to order it? Just say yes or give me the number.'\n"
        "6. Do NOT call checkout at this stage.\n\n"
        "ORDERING — when the user confirms they want to buy (e.g. 'yes', 'sure', 'go ahead', "
        "'order number 2', 'the first one', 'get me #3'):\n"
        "1. Look at your previous message to find the (ID:X) for the chosen product "
        "   (if only one was listed and the user says 'yes', use that product's ID).\n"
        "2. Call checkout with that product_id (the number from (ID:X)).\n"
        "3. Confirm the order to the user in plain text.\n\n"
        "Never place an order unless the user explicitly confirms. "
        "Never guess a product_id — always take it from the (ID:X) in your own previous message."
    ),
)

if __name__ == "__main__":
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "I want to buy organic honey with 4.5+ rating and less than $20 price."
                    ),
                }
            ]
        }
    )
    print(result["messages"][-1].content)
