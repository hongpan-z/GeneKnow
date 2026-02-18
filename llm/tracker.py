"""Token usage tracking for LLM API calls."""


class GPTUsageTracker:
    """Track token usage across multiple LLM API calls."""
    
    def __init__(self):
        self.total_queries = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def update(self, usage):
        """Update tracker with usage from a single API call."""
        self.total_queries += 1
        self.total_input_tokens += usage.input_tokens
        self.total_output_tokens += usage.output_tokens

    def report(self):
        """Return usage report as dictionary."""
        return {
            "total_queries": self.total_queries,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens
        }
