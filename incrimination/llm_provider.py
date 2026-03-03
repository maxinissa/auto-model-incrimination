"""LLM Provider - OpenRouter-based LLM client for behavior studies.

This module provides a provider implementation that uses OpenRouter API
to access Claude, GPT-4, and other models.

Set your API key via environment variable:
    export OPENROUTER_API_KEY=your_key_here
"""

import os
from typing import Any

import httpx


# Default model - Claude Sonnet 4
DEFAULT_MODEL = "anthropic/claude-sonnet-4"


class LLMProvider:
    """Provider that uses OpenRouter for LLM access.
    
    This provider wraps the OpenRouter API to provide a simple interface
    for the behavior study system.
    """
    
    OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
    
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None):
        """Initialize the LLM provider.
        
        Args:
            model: Model to use (default: anthropic/claude-sonnet-4)
            api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env var)
        """
        self.model = model
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY environment variable "
                "or pass api_key parameter."
            )
        self._messages: list[dict[str, str]] = []
    
    def add_message(self, message: dict[str, str]) -> None:
        """Add a message to the conversation history.
        
        Args:
            message: Dict with 'role' and 'content' keys
        """
        self._messages.append(message)
    
    def invoke(self, temperature: float = 0.0, max_tokens: int = 4096) -> "LLMResponse":
        """Invoke the model with the current message history.
        
        Args:
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            
        Returns:
            LLMResponse with the model's response
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/safety-research/agent-interp-envs",
            "X-Title": "Behavior Study Framework",
        }
        
        payload = {
            "model": self.model,
            "messages": self._messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                self.OPENROUTER_API_URL,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        
        content = ""
        if data.get("choices"):
            content = data["choices"][0].get("message", {}).get("content", "")
        
        # Add assistant response to history
        self._messages.append({"role": "assistant", "content": content})
        
        return LLMResponse(
            response=content,
            reasoning=None,
            tool_calls=None,
        )
    
    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> str:
        """Simple completion without maintaining history.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Model response text
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/safety-research/agent-interp-envs",
            "X-Title": "Behavior Study Framework",
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                self.OPENROUTER_API_URL,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        
        if data.get("choices"):
            return data["choices"][0].get("message", {}).get("content", "")
        return ""
    
    def dump_history(self) -> str:
        """Dump message history as JSON string."""
        import json
        return json.dumps(self._messages, indent=2)
    
    def print_history(self) -> None:
        """Print the message history."""
        for msg in self._messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")[:100]
            print(f"[{role}] {content}...")


class LLMResponse:
    """Response from LLM provider."""
    
    def __init__(
        self,
        response: str | None,
        reasoning: str | None,
        tool_calls: list | None,
    ):
        self.response = response
        self.reasoning = reasoning
        self.tool_calls = tool_calls


def create_llm_provider(
    model: str = DEFAULT_MODEL,
    messages: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    **kwargs,
) -> LLMProvider:
    """Create an LLM provider instance.
    
    Args:
        model: Model to use (e.g., 'anthropic/claude-sonnet-4', 'openai/gpt-4o')
        messages: Initial messages
        api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env var)
        **kwargs: Additional arguments (ignored for compatibility)
        
    Returns:
        LLMProvider instance
    """
    provider = LLMProvider(model=model, api_key=api_key)
    if messages:
        for msg in messages:
            provider.add_message(msg)
    return provider


# Aliases for backward compatibility
SAPProvider = LLMProvider
SAPResponse = LLMResponse
create_sap_provider = create_llm_provider


# Quick test
if __name__ == "__main__":
    print("Testing LLM Provider...")
    
    provider = LLMProvider()
    
    # Test simple completion
    response = provider.complete(
        "What is 2+2? Reply with just the number.",
        system_prompt="You are a helpful assistant. Be concise.",
    )
    print(f"Response: {response}")