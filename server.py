"""A small MCP server with two pharma-style tools.

Run it on its own to check that it starts:  python server.py
The harness launches it automatically over stdio.
"""

from fastmcp import FastMCP

mcp = FastMCP(name="pharma-tools")

# Toy data. In a real system these would be a warehouse query and a document index.
SALES = {
    "drug_a": {"Q1": 120, "Q2": 140, "Q3": 155},
    "drug_b": {"Q1": 80, "Q2": 75, "Q3": 90},
}
DOCS = {
    "drug_a": "Drug A: approved 2024, once-daily oral tablet, stored at room temperature.",
    "drug_b": "Drug B: monthly injectable, requires cold-chain storage (2-8 C).",
}


@mcp.tool
def get_sales(product: str, quarter: str) -> str:
    """Return units sold for a product in a quarter.

    product: one of drug_a, drug_b. quarter: one of Q1, Q2, Q3.
    """
    units = SALES.get(product.lower(), {}).get(quarter.upper())
    if units is None:
        return f"No sales data for product={product!r}, quarter={quarter!r}."
    return f"{product} sold {units} units in {quarter.upper()}."


@mcp.tool
def search_docs(product: str) -> str:
    """Return the label summary for a product (drug_a or drug_b)."""
    return DOCS.get(product.lower(), f"No document found for {product!r}.")


@mcp.resource("catalog://products")
def list_products() -> list[str]:
    """Read-only list of products this server knows about."""
    return sorted(SALES)


if __name__ == "__main__":
    mcp.run(show_banner=False, log_level="WARNING")  # stdio transport by default
