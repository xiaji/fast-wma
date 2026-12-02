"""MCP server support for fast-wma (optional ``[mcp]`` extra).

``core`` and ``jobs`` hold the protocol-independent logic and import neither
the ``mcp`` SDK nor ``torch``, so they work (and are tested) in a plain
install. Only ``server`` needs the ``mcp`` package (Python >= 3.10).
See ``doc/mcp-design.md``.
"""
