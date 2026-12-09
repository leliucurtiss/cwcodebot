from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from dataclasses import dataclass

@dataclass
class Anchor:
    file_path: str
    symbol: str
    start_line: int
    end_line: int

class SymbolicAnchorResolver:
    """
    Resolves symbolic references (e.g., 'auth.py :: validate_token')
    to actual line ranges in the current version of the source code.
    """

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root

    def resolve(self, reference: str) -> Anchor | None:
        """
        Resolves a reference string formatted as 'filename :: symbol'
        Example: 'auth.py :: validate_token'
        """
        if " :: " not in reference:
            return None

        file_rel_path, symbol = reference.split(" :: ", 1)
        # Strip trailing parentheses and whitespace from symbols like 'add_node()'
        symbol_clean = symbol.rstrip('()').strip()

        # Try to resolve the file path
        file_path = self.workspace_root / file_rel_path
        actual_rel_path = file_rel_path
        if not file_path.exists():
            # Fallback: try adding 'local_ai_harness/' prefix if the LLM forgot it
            alt_rel_path = Path("local_ai_harness") / file_rel_path
            alt_path = self.workspace_root / alt_rel_path
            if alt_path.exists():
                file_path = alt_path
                actual_rel_path = str(alt_rel_path)
            else:
                return None

        try:
            content = file_path.read_text(encoding="utf-8").splitlines()

            # Strategy 1: Qualified symbol (e.g., 'KnowledgeManager.add_node')
            # We exclude route-like symbols from this strategy
            if "." in symbol_clean and not any(symbol_clean.startswith(verb) for verb in ["GET ", "POST ", "PUT ", "DELETE ", "PATCH "]):
                class_name, method_name = symbol_clean.rsplit(".", 1)
                class_pattern = re.compile(rf"class\s+({re.escape(class_name)})\b")
                class_line = -1
                for i, line in enumerate(content):
                    if class_pattern.search(line):
                        class_line = i + 1
                        break

                if class_line != -1:
                    method_pattern = re.compile(rf"def\s+({re.escape(method_name)})\b")
                    for i in range(class_line - 1, len(content)):
                        line = content[i]
                        if i > class_line - 1:
                            indent = len(line) - len(line.lstrip())
                            class_line_text = content[class_line - 1]
                            class_indent = len(class_line_text) - len(class_line_text.lstrip())
                            if line.strip() and indent <= class_indent:
                                break
                        if method_pattern.search(line):
                            return self._calculate_anchor(actual_rel_path, symbol, i + 1, content)

            # Strategy 2: Routes (e.g., 'GET /harness/knowledge/graph')
            if any(symbol_clean.startswith(verb) for verb in ["GET ", "POST ", "PUT ", "DELETE ", "PATCH "]):
                parts = symbol_clean.split(" ", 1)
                if len(parts) == 2:
                    verb, path = parts
                    path_norm = path.rstrip('/')

                    # We use a regex to find the path in the decorator, {
                    # and then verify it's a suffix of our requested path.
                    # This handles router prefixes.
                    route_pattern = re.compile(
                        rf"@\w+\.{verb.lower()}\s*\(\s*['\"]([^'\"]+)['\"]\s*\)",
                        re.IGNORECASE
                    )
                    for i, line in enumerate(content):
                        match = route_pattern.search(line)
                        if match:
                            decorator_path = match.group(1).rstrip('/')
                            if path_norm.endswith(decorator_path):
                                # The route anchor should include the decorator and the following function
                                func_start = i + 1
                                while func_start < len(content) and not content[func_start].strip():
                                    func_start += 1

                                if func_start < len(content) and "def " in content[func_start]:
                                    anchor = self._calculate_anchor(actual_rel_path, symbol, func_start + 1, content)
                                    anchor.start_line = i + 1 # Expand start to include decorator
                                    return anchor
                                else:
                                    return self._calculate_anchor(actual_rel_path, symbol, i + 1, content, is_block=False)
                            # The route anchor should include the decorator and the following function
                            # Find the actual 'def' line to calculate the block correctly
                            func_start = i + 1
                            while func_start < len(content) and not content[func_start].strip():
                                func_start += 1

                            if func_start < len(content) and "def " in content[func_start]:
                                anchor = self._calculate_anchor(actual_rel_path, symbol, func_start + 1, content)
                                anchor.start_line = i + 1 # Expand start to include decorator
                                return anchor
                            else:
                                return self._calculate_anchor(actual_rel_path, symbol, i + 1, content, is_block=False)

            # Strategy 3: Standard def/class (the original one, with word boundaries)
            pattern = re.compile(rf"(def|class)\s+({re.escape(symbol_clean)})\b")
            for i, line in enumerate(content):
                if pattern.search(line):
                    return self._calculate_anchor(actual_rel_path, symbol, i + 1, content)

            # Strategy 4: SQL Tables (e.g., 'nodes' in storage.py)
            table_pattern = re.compile(rf"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?(\w*?{re.escape(symbol_clean)}\w*)", re.IGNORECASE)
            for i, line in enumerate(content):
                if table_pattern.search(line):
                    return self._calculate_anchor(actual_rel_path, symbol, i + 1, content, is_block=False)

            # Strategy 5: Aliases (e.g., 'ContextPacker = ContextBuilder')
            alias_pattern = re.compile(rf"^{re.escape(symbol_clean)}\s*=")
            for i, line in enumerate(content):
                if alias_pattern.search(line):
                    return self._calculate_anchor(actual_rel_path, symbol, i + 1, content, is_block=False)

            # Strategy 6: Fallback standalone token search
            if len(symbol_clean) > 2:
                token_pattern = re.compile(rf"\b{re.escape(symbol_clean)}\b")
                for i, line in enumerate(content):
                    if token_pattern.search(line):
                        return self._calculate_anchor(actual_rel_path, symbol, i + 1, content, is_block=False)

            return None
        except Exception:
            return None

    def _calculate_anchor(self, file_rel_path: str, symbol: str, start_line: int, content: list[str], is_block: bool = True) -> Anchor:
        if not is_block:
            return Anchor(file_path=file_rel_path, symbol=symbol, start_line=start_line, end_line=start_line)

        def_line = content[start_line - 1]
        indent = len(def_line) - len(def_line.lstrip())

        end_line = start_line
        for i in range(start_line, len(content)):
            line = content[i]
            if not line.strip():
                continue
            current_indent = len(line) - len(line.lstrip())
            if current_indent <= indent:
                break
            end_line = i + 1

        return Anchor(
            file_path=file_rel_path,
            symbol=symbol,
            start_line=start_line,
            end_line=end_line
        )

from dataclasses import dataclass
