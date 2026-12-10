import os

# Set before src.brief is imported: offline tests must not send traces to the real Langfuse project.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
