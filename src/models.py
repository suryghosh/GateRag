import os
import asyncio
import random
from typing import Dict, Any
from groq import AsyncGroq


class RealGroqClient:
    def __init__(self):
        # Automatically grabs the key you exported in PowerShell
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is missing!")
        self.client = AsyncGroq(api_key=api_key)
        self.model_name = "openai/gpt-oss-120b"

    async def generate_stream(self, prompt: str, system_prompt: str):
        """Connects to the real Groq API and streams the answer token-by-token."""
        stream = await self.client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            model=self.model_name,
            temperature=0.0, # Keeps the model strict and analytical
            stream=True
        )
        
        async for chunk in stream:
            # Yields each word as it arrives from the Groq servers
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

# (Leave your StandInGroqClient exactly as it is below this)


class StandInGroqClient:
    def __init__(self, tpm_limit: int = 10000, rpm_limit: int = 50):
        self.tpm_limit = tpm_limit
        self.rpm_limit = rpm_limit
        self.current_tpm = 0
        self.current_rpm = 0

    async def generate_stream(self, prompt: str, system_prompt: str):
        """Simulates a streaming LLM response that can be aborted."""
        self.current_rpm += 1
        estimated_input = int(len(prompt.split()) * 1.3)
        self.current_tpm += estimated_input

        if self.current_rpm > self.rpm_limit or self.current_tpm > self.tpm_limit:
            raise Exception("HTTP 429: Simulated Rate Limit Exceeded")

        await asyncio.sleep(0.2) # Network latency
        
        mock_response = "YES" if "YES or NO" in prompt else "This is a mocked response based on [dynamic_chunking.pdf]."
        
        # Stream word by word. If the client disconnects, asyncio.CancelledError fires here.
        for word in mock_response.split():
            try:
                await asyncio.sleep(0.05) # Simulated generation time per token
                yield word + " "
                self.current_tpm += 1
            except asyncio.CancelledError:
                print("\n[SYSTEM] Client disconnected. Aborting generation to save tokens.")
                raise

# (Keep your RealGroqClient above this as it was)