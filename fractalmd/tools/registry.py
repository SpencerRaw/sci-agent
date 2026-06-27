"""Tool registry — agents discover and invoke tools through this."""

from typing import Any, Callable


class ToolRegistry:
    """Central registry of callable tools available to agents.

    Tools are Python functions registered with a name and JSON schema.
    Agents call list_tools() to discover available tools and call_tool()
    to invoke them. MD-specific tools (OpenMM, GROMACS) are NOT called
    directly through the registry — they are used in code the Pilot
    generates, which runs in the sandbox. The registry is for tools
    the agent calls from Python: literature search, data analysis, etc.
    """

    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._schemas: dict[str, dict[str, Any]] = {}

    def register(self, name: str, func: Callable, schema: dict[str, Any]) -> None:
        """Register a tool function with its JSON parameter schema."""
        self._tools[name] = func
        self._schemas[name] = schema

    def list_tools(self) -> list[dict]:
        """Return list of {name, schema} for all registered tools."""
        return [{"name": n, "schema": s} for n, s in self._schemas.items()]

    def call(self, name: str, **kwargs) -> Any:
        """Invoke a registered tool by name."""
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not registered. Available: {list(self._tools)}")
        return self._tools[name](**kwargs)

    def get_signatures_for_prompt(self) -> str:
        """Return a formatted string of tool signatures for prompt injection."""
        lines = []
        for name, schema in self._schemas.items():
            params = schema.get("parameters", {}).get("properties", {})
            param_strs = []
            for pname, pinfo in params.items():
                ptype = pinfo.get("type", "any")
                pdesc = pinfo.get("description", "")
                param_strs.append(f"  {pname}: {ptype} — {pdesc}")
            desc = schema.get("description", "")
            lines.append(f"{name}: {desc}")
            if param_strs:
                lines.extend(param_strs)
        return "\n".join(lines)
