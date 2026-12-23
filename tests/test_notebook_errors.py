"""Exercise the Cookbook's query helpers without a live server or external models."""

import ast
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from aperturedb.CommonLibrary import execute_query
from aperturedb.QueryError import QueryError
from aperturedb.types import QueryResults


class NotebookErrorTests(unittest.TestCase):
    def test_query_helpers_preserve_error_positions_before_reading_results(self):
        notebooks = Path(__file__).resolve().parents[1] / "notebooks/simple"
        commands = [{"FindImage": {}}, {"FindEntity": {}}]
        failures = [
            (QueryResults([{"FindImage": {"status": -1, "info": "Invalid image query"}},
                           {"FindEntity": None}],
                          {"version": 3, "status": 422, "outcome": "rejected",
                           "code": "invalid_command"}), 0, "Invalid image query"),
            (QueryResults([{"FindImage": {"status": 0}},
                           {"FindEntity": {"status": 4, "info": "Result too large"}}],
                          {"version": 3, "status": 422, "outcome": "rolled_back",
                           "code": "result_too_large"}), 1, "Result too large"),
            (QueryResults([], {"version": 3, "status": 500, "outcome": "applied",
                               "code": "result_unavailable"}), None, "unavailable"),
            (QueryResults([], {"version": 3, "status": 500, "outcome": "unknown",
                               "code": "write_unconfirmed"}), None, "before retrying"),
        ]
        for name in ("Images", "Connections", "AudioVectorSearch"):
            path = notebooks / (name + ".ipynb")
            cells = json.loads(path.read_text())["cells"]
            source = next("".join(cell["source"]) for cell in cells
                          if "def checked_query(" in "".join(cell["source"]))
            helper = next(node for node in ast.parse(source).body
                          if isinstance(node, ast.FunctionDef) and node.name == "checked_query")
            client = Mock()
            namespace = dict(client=client, execute_query=execute_query)
            exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), "exec"), namespace)

            for response, index, info in failures:
                with self.subTest(notebook=name, index=index, code=response.header["code"]):
                    client.query.return_value = response, []
                    with self.assertRaises(QueryError) as raised:
                        namespace["checked_query"](commands)
                    self.assertEqual(raised.exception.command_index, index)
                    self.assertEqual(raised.exception.code, response.header["code"])
                    self.assertEqual(raised.exception.outcome, response.header["outcome"])
                    self.assertEqual(raised.exception.query_status, response.header["status"])
                    self.assertIn(info, raised.exception.info)
