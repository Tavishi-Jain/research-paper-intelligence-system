import ast
import json
from pathlib import Path


def test_notebook_uses_a_supported_langchain_agent_api():
    notebook_path = Path("Research_Paper_Intelligence_System_1.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
    )

    assert "create_tool_calling_agent" in source
    assert "from langchain.agents import create_agent" not in source


def test_notebook_code_cells_are_valid_python():
    notebook_path = Path("Research_Paper_Intelligence_System_1.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source", [])), filename=f"cell-{index}")
