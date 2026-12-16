"""ai-recall's MCP server with its instructions removed: the eval's ablation, to measure what they are worth.

python no_instructions.py --config recall.toml serve
"""

import sys

import ai_recall.mcp
from ai_recall.cli import main

ai_recall.mcp.INSTRUCTIONS = ""

sys.exit(main())
