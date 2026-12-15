"""
Debug logging utilities for HAINDY.

Provides enhanced logging for AI interactions and screenshot management.
"""

import json
import logging
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any

from haindy.monitoring import loop_timing
from haindy.security.sanitizer import sanitize_dict, sanitize_string

logger = logging.getLogger(__name__)


class DebugLogger:
    """Enhanced debug logger for AI interactions and screenshots."""

    def __init__(
        self,
        test_run_id: str | None = None,
        *,
        debug_dir: Path | None = None,
        reports_dir: Path | None = None,
        ai_log_path: Path | None = None,
    ) -> None:
        """
        Initialize debug logger.

        Args:
            test_run_id: Unique identifier for the test run
            debug_dir: Optional override for screenshot/debug artifact directory
            reports_dir: Optional override for reports directory
            ai_log_path: Optional override for the AI interactions JSONL file
        """
        self.test_run_id = test_run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.debug_dir = (
            Path(debug_dir)
            if debug_dir is not None
            else Path("debug_screenshots") / self.test_run_id
        )
        self.reports_dir = (
            Path(reports_dir)
            if reports_dir is not None
            else Path("reports") / self.test_run_id
        )

        # Create directories
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Initialize AI interaction log
        self.ai_log_path = (
            Path(ai_log_path)
            if ai_log_path is not None
            else self.debug_dir / "ai_interactions.jsonl"
        )
        self.ai_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.screenshot_counter = 0

        logger.info(f"Debug logger initialized for test run: {self.test_run_id}")
        logger.info(f"Debug directory: {self.debug_dir}")
        logger.info(f"Reports directory: {self.reports_dir}")

    def log_ai_interaction(
        self,
        agent_name: str,
        action_type: str,
        prompt: str,
        response: str,
        screenshot_path: str | None = None,
        additional_context: dict[str, Any] | None = None,
    ) -> None:
        """
        Log an AI interaction with prompt and response.

        Args:
            agent_name: Name of the agent making the call
            action_type: Type of action being performed
            prompt: The prompt sent to the AI
            response: The AI's response
            screenshot_path: Path to associated screenshot if any
            additional_context: Additional context information
        """
        sanitized_prompt = sanitize_string(prompt)
        sanitized_response = sanitize_string(response)
        sanitized_context = sanitize_dict(additional_context or {})
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "test_run_id": self.test_run_id,
            "agent": agent_name,
            "action_type": action_type,
            "prompt": sanitized_prompt,
            "response": sanitized_response,
            "screenshot": screenshot_path,
            "context": sanitized_context,
        }

        # Write to JSONL file
        with open(self.ai_log_path, "a") as f:
            f.write(json.dumps(interaction) + "\n")

        # Also log to console with formatting
        base_extra: dict[str, Any] = {
            "agent_name": agent_name,
        }
        if sanitized_context:
            base_extra.update(sanitized_context)

        response_ids = base_extra.pop("response_ids", None)
        base_extra.pop("failed_action_count", None)
        base_extra.pop("overall_success", None)
        base_extra.pop("terminal_status", None)
        base_extra.pop("terminal_failure_code", None)

        truncated_prompt = (
            f"{sanitized_prompt[:200]}..."
            if len(sanitized_prompt) > 200
            else sanitized_prompt
        )
        truncated_response = (
            f"{sanitized_response[:200]}..."
            if len(sanitized_response) > 200
            else sanitized_response
        )

        logger.debug("Action: %s", action_type, extra=dict(base_extra))
        logger.info("Prompt: %s", truncated_prompt, extra=dict(base_extra))
        logger.info("Response: %s", truncated_response, extra=dict(base_extra))
        if screenshot_path:
            logger.debug(
                "Screenshot saved: %s",
                screenshot_path,
                extra={**base_extra, "screenshot_path": screenshot_path},
            )
        if response_ids:
            logger.debug(
                "Response IDs: %s",
                response_ids,
                extra={**base_extra, "response_ids": response_ids},
            )

    def save_screenshot(
        self,
        screenshot_bytes: bytes,
        name: str,
        step_number: int | None = None,
        variant: str | None = None,
    ) -> str:
        """
        Save a screenshot to the debug directory.

        Args:
            screenshot_bytes: Screenshot data
            name: Descriptive name for the screenshot
            step_number: Test step number if applicable
            variant: Optional variant suffix for screenshot naming

        Returns:
            Path to saved screenshot
        """
        self.screenshot_counter += 1

        # Build filename
        timestamp = datetime.now().strftime("%H%M%S_%f")[:12]  # Include microseconds
        variant_suffix = f"_{variant}" if variant else ""
        step_prefix = f"step_{step_number}_" if step_number is not None else ""

        filename = f"{step_prefix}{name}{variant_suffix}_{timestamp}.png"
        filepath = self.debug_dir / filename

        # Save screenshot
        with loop_timing.Phase("persist", image_bytes=len(screenshot_bytes)):
            with open(filepath, "wb") as f:
                f.write(screenshot_bytes)

        logger.debug(
            "Screenshot saved: %s",
            filepath,
            extra={
                "step_number": step_number,
                "variant": variant,
                "screenshot_path": str(filepath),
            },
        )
        return str(filepath)

    def get_debug_summary(self) -> dict[str, Any]:
        """Get summary of debug information collected."""
        ai_interaction_count = 0
        if self.ai_log_path.exists():
            with open(self.ai_log_path) as f:
                ai_interaction_count = sum(1 for _ in f)

        screenshots = list(self.debug_dir.glob("*.png"))

        return {
            "test_run_id": self.test_run_id,
            "debug_directory": str(self.debug_dir),
            "reports_directory": str(self.reports_dir),
            "ai_interactions": ai_interaction_count,
            "screenshots_saved": len(screenshots),
            "screenshot_files": [s.name for s in screenshots],
        }

    def get_ai_conversations_html(self) -> str:
        """Get AI conversations formatted as HTML for reports."""
        if not self.ai_log_path.exists():
            return "<p>No AI interactions logged.</p>"

        html = "<div class='ai-conversations'>\n"
        html += "<h3>🤖 AI Conversations</h3>\n"

        with open(self.ai_log_path) as f:
            for i, line in enumerate(f, 1):
                try:
                    data = json.loads(line)

                    html += "<div class='ai-interaction' style='border: 1px solid #ddd; margin: 10px 0; padding: 15px; border-radius: 5px;'>\n"
                    html += f"<h4>📋 Interaction #{i}: {data['action_type']} (Step {data.get('context', {}).get('step_number', 'N/A')})</h4>\n"

                    # Prompt
                    html += "<div style='margin: 10px 0;'>\n"
                    html += "<strong>🤖 PROMPT:</strong>\n"
                    html += f"<pre style='background: #f5f5f5; padding: 10px; border-radius: 3px; white-space: pre-wrap;'>{data['prompt']}</pre>\n"
                    html += "</div>\n"

                    # Response
                    html += "<div style='margin: 10px 0;'>\n"
                    html += "<strong>💬 AI RESPONSE:</strong>\n"
                    html += f"<pre style='background: #e8f4f8; padding: 10px; border-radius: 3px; white-space: pre-wrap;'>{data['response']}</pre>\n"
                    html += "</div>\n"

                    # Screenshot
                    if data.get("screenshot"):
                        html += f"<p><strong>📸 SCREENSHOT:</strong> {data['screenshot']}</p>\n"

                    html += "</div>\n"

                except json.JSONDecodeError:
                    continue

        html += "</div>\n"
        return html


# Global instance for easy access
_debug_logger: DebugLogger | None = None
_debug_logger_ctx: ContextVar[DebugLogger | None] = ContextVar(
    "haindy_debug_logger",
    default=None,
)


def get_debug_logger() -> DebugLogger | None:
    """Get the global debug logger instance."""
    return _debug_logger_ctx.get() or _debug_logger


def set_debug_logger(debug_logger: DebugLogger) -> None:
    """Set the global debug logger instance."""
    global _debug_logger
    _debug_logger = debug_logger
    _debug_logger_ctx.set(debug_logger)


def initialize_debug_logger(
    test_run_id: str | None = None,
    *,
    debug_dir: Path | None = None,
    reports_dir: Path | None = None,
    ai_log_path: Path | None = None,
) -> DebugLogger:
    """Initialize and return a new debug logger."""
    logger = DebugLogger(
        test_run_id,
        debug_dir=debug_dir,
        reports_dir=reports_dir,
        ai_log_path=ai_log_path,
    )
    set_debug_logger(logger)
    return logger
