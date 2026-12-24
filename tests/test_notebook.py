import ast
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "Rag_with_Langchain.ipynb"


def test_notebook_is_valid_and_has_no_outputs_or_keys():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    for cell in code_cells:
        assert cell.outputs == []
        assert cell.execution_count is None
        # IPython magics are not Python syntax; everything else must parse.
        lines = [line for line in cell.source.splitlines() if not line.startswith(("%", "!"))]
        ast.parse("\n".join(lines))
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "sk-or-" not in text
    assert "gradio.live" not in text
