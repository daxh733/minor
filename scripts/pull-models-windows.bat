@echo off
REM Pull the local LLM once (needs internet ONCE, then fully offline).
ollama pull qwen2.5:7b-instruct
echo Done. (For a lighter model: ollama pull qwen2.5:3b)
pause
