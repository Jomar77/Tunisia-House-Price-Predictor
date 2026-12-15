#!/usr/bin/env python3
"""PreToolUse hook: while .claude/test-lock exists, Claude can't edit test files.

Use it for bug fixes: commit the failing test, create .claude/test-lock, then let
Claude fix the code. The committed test stays the spec. Delete the lock when done.
Exit 2 blocks the edit and sends the message back to Claude; exit 0 allows it.
"""
import json
import os
import re
import sys

root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
if not os.path.exists(os.path.join(root, ".claude", "test-lock")):
    sys.exit(0)

tool_input = json.load(sys.stdin).get("tool_input", {})
path = (tool_input.get("file_path") or tool_input.get("notebook_path") or "").replace("\\", "/")

TEST_PATH = re.compile(
    r"(^|/)(tests?|__tests__)/"      # tests/, test/, __tests__/
    r"|\.(test|spec)\.[^/]+$"        # App.test.tsx, foo.spec.ts
    r"|(^|/)test_[^/]*\.py$|_test\.py$"
    r"|Tests?(\.cs|/)"               # FooTests.cs, Api.Tests/
    r"|(^|/)conftest\.py$"
)
if TEST_PATH.search(path):
    print(
        f"Test files are locked while .claude/test-lock exists. The failing test is the spec: "
        f"change the implementation, not {path}. If the test itself is wrong, stop and say why.",
        file=sys.stderr,
    )
    sys.exit(2)
sys.exit(0)
