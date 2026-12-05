"""Data access, one module per aggregate.

Nothing here knows about HTTP or about LiteLLM. Every function takes the session
it should work in and does not decide when to commit: that belongs to the caller
who knows what counts as one unit of work.
"""
