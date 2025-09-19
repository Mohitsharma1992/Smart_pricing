"""
OpenAI Connector Module

This module handles:
1. OpenAI API connection and authentication
2. Text generation using GPT models
3. Error handling and retry logic
4. Token usage tracking
"""

import os
import time
from typing import Optional, Dict, Any
from openai import OpenAI
from openai import APIError, RateLimitError, AuthenticationError


class OpenAIConnector:
    """Connector for OpenAI API with robust error handling."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        Initialize OpenAI connector.

        Args:
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var
            model: GPT model to use (gpt-4, gpt-3.5-turbo, etc.)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass api_key parameter.")

        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.max_retries = 3
        self.retry_delay = 1

    def generate_text(self,
                     prompt: str,
                     max_tokens: int = 1000,
                     temperature: float = 0.7,
                     **kwargs) -> str:
        """
        Generate text using OpenAI API.

        Args:
            prompt: Input prompt for text generation
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 to 1.0)
            **kwargs: Additional parameters for the API call

        Returns:
            Generated text response
        """
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs
                )
                return response.choices[0].message.content.strip()

            except RateLimitError as e:
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (2 ** attempt)  # Exponential backoff
                    print(f"Rate limit exceeded. Waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise e

            except AuthenticationError as e:
                raise ValueError(f"OpenAI authentication failed: {e}")

            except APIError as e:
                if attempt < self.max_retries - 1:
                    print(f"API error: {e}. Retrying...")
                    time.sleep(self.retry_delay)
                else:
                    raise e

            except Exception as e:
                raise RuntimeError(f"Unexpected error calling OpenAI API: {e}")

    def get_embedding(self, text: str, model: str = "text-embedding-ada-002") -> list:
        """
        Get embeddings for text using OpenAI.

        Args:
            text: Text to embed
            model: Embedding model to use

        Returns:
            List of embedding values
        """
        try:
            response = self.client.embeddings.create(
                input=text,
                model=model
            )
            return response.data[0].embedding
        except Exception as e:
            raise RuntimeError(f"Error getting embeddings: {e}")

    def estimate_tokens(self, text: str) -> int:
        """
        Estimate the number of tokens in a text string.
        This is a rough approximation.

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        # Rough approximation: 1 token ≈ 4 characters for English text
        return len(text) // 4

    def format_prompt_with_schema(self, user_query: str, schema_info: str) -> str:
        """
        Format a prompt that includes schema information for SQL generation.

        Args:
            user_query: User's natural language query
            schema_info: Database schema information

        Returns:
            Formatted prompt for the LLM
        """
        prompt = f"""
You are an expert SQL analyst. Given the following database schema and user query,
generate a valid SQLite SQL query that answers the user's question.

Database Schema:
{schema_info}

User Query: {user_query}

Please provide only the SQL query without any explanation or additional text.
Make sure the query is syntactically correct and uses the correct table/column names.
"""
        return prompt.strip()

    def format_human_readable_response(self, sql_result: str, original_query: str) -> str:
        """
        Convert SQL results into human-readable format using GPT.

        Args:
            sql_result: Raw SQL query results
            original_query: Original user query

        Returns:
            Human-readable explanation
        """
        prompt = f"""
Based on the following SQL query results, provide a clear and concise answer
to the user's original question in natural language.

Original User Query: {original_query}

SQL Results:
{sql_result}

Please provide a human-readable summary that directly answers the user's question.
Keep the response clear and concise, avoiding technical SQL jargon unless necessary.
"""
        return self.generate_text(prompt, max_tokens=500, temperature=0.3)