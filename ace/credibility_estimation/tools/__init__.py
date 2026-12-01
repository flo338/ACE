import logging
import sys
from ace.credibility_estimation.tools.base import Tool, ToolRegistry
from ace.credibility_estimation.tools.url_fetch import UrlFetchTool
from ace.credibility_estimation.tools.web_search import WebSearchTool

__all__ = ["Tool", "ToolRegistry", "WebSearchTool", "UrlFetchTool"]

VISIBLE_LOGGING_LEVEL = logging.INFO

tool_logger = logging.getLogger("ace.credibility_estimation.tools")
tool_logger.setLevel(VISIBLE_LOGGING_LEVEL)
stdout_handler = logging.StreamHandler(sys.stdout)
stdout_handler.setLevel(VISIBLE_LOGGING_LEVEL)
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
stdout_handler.setFormatter(formatter)
tool_logger.addHandler(stdout_handler)
tool_logger.propagate = False
tool_logger.disabled = False
