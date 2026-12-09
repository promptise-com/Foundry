"""Theme helpers for the docs: sidebar icons and card grids.

Three things the templates and stylesheet cannot do on their own:

* ``pf_icon(name)`` is a template global that returns one inline line-art icon
  from ``ICONS``. The sidebar, the table of contents and the cards use it.
* Every nav item gets a ``pf_icon`` name, picked from its source path, its nav
  label, a keyword in the label, or its top-level section (in that order). The
  mappings are the tables below; edit them to change an icon.
* Card grids. A ``<div class="pf-cards" markdown>`` that wraps a Markdown list
  becomes a grid of cards, one per list item. Section overview pages get a grid
  of their section's pages without any markup: it is built from the nav.

The cards are added in ``on_page_context``, once every page has been read, so a
card can show the description of a page that comes later in the nav.
"""

from __future__ import annotations

import posixpath
import re
from html import escape
from urllib.parse import urljoin, urlsplit

from markupsafe import Markup
from mkdocs.utils import get_relative_url

# --------------------------------------------------------------------------
# Icons: 24x24 grid, drawn with strokes only. The value is the inner markup.
# --------------------------------------------------------------------------

ICONS: dict[str, str] = {
    "activity": '<path d="M3 12h4l2.5-6.5 5 13L17 12h4"/>',
    "agent": '<rect x="5" y="8" width="14" height="10.5" rx="3"/><path d="M12 4.5V8M9.5 12.5V14M14.5 12.5V14M2.5 12.5v3M21.5 12.5v3"/>',
    "alert": '<path d="M12 4 3.5 19h17z"/><path d="M12 10v4.2M12 16.9v.1"/>',
    "bell": '<path d="M6.5 16.5v-5a5.5 5.5 0 0 1 11 0v5l1.5 2h-14z"/><path d="M10 20.5a2.1 2.1 0 0 0 4 0"/>',
    "blocks": '<rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/><rect x="8.5" y="4" width="7" height="7" rx="1.5"/>',
    "bolt": '<path d="M13 3 5.5 13.5H11L10 21l7.5-10.5H12z"/>',
    "book": '<path d="M5 5.5A1.5 1.5 0 0 1 6.5 4H19v14H6.5A1.5 1.5 0 0 0 5 19.5z"/><path d="M5 19.5A1.5 1.5 0 0 0 6.5 21H19v-3"/>',
    "braces": '<path d="M9 4.5c-2 0-2.5 1-2.5 2.5v2.5c0 1.3-.8 2.5-2 2.5 1.2 0 2 1.2 2 2.5V17c0 1.5.5 2.5 2.5 2.5"/><path d="M15 4.5c2 0 2.5 1 2.5 2.5v2.5c0 1.3.8 2.5 2 2.5-1.2 0-2 1.2-2 2.5V17c0 1.5-.5 2.5-2.5 2.5"/>',
    "chat": '<path d="M5.5 5h13A1.5 1.5 0 0 1 20 6.5v8a1.5 1.5 0 0 1-1.5 1.5H11l-4.5 3.5V16h-1A1.5 1.5 0 0 1 4 14.5v-8A1.5 1.5 0 0 1 5.5 5z"/>',
    "check": '<circle cx="12" cy="12" r="8.5"/><path d="m8.5 12.2 2.4 2.4 4.6-5"/>',
    "chip": '<rect x="7" y="7" width="10" height="10" rx="2"/><path d="M10 3.5V7M14 3.5V7M10 17v3.5M14 17v3.5M3.5 10H7M3.5 14H7M17 10h3.5M17 14h3.5"/>',
    "clock": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
    "cloud": '<path d="M7 18.5a4.5 4.5 0 0 1-.6-8.96 6 6 0 0 1 11.7 1.5A3.8 3.8 0 0 1 17.5 18.5z"/>',
    "code": '<path d="m8.5 7.5-5 4.5 5 4.5M15.5 7.5l5 4.5-5 4.5M13.5 5l-3 14"/>',
    "coin": '<circle cx="12" cy="12" r="8.5"/><path d="M14.8 9.4c-.5-.9-1.5-1.4-2.8-1.4-1.7 0-2.8.8-2.8 2s1 1.7 2.8 2 2.8.8 2.8 2-1.1 2-2.8 2c-1.4 0-2.4-.5-2.9-1.4M12 6.3V8M12 16v1.7"/>',
    "compass": '<circle cx="12" cy="12" r="8.5"/><path d="m15.5 8.5-2 5-5 2 2-5z"/>',
    "database": '<ellipse cx="12" cy="6" rx="7" ry="2.8"/><path d="M5 6v6c0 1.5 3.1 2.8 7 2.8s7-1.3 7-2.8V6"/><path d="M5 12v6c0 1.5 3.1 2.8 7 2.8s7-1.3 7-2.8v-6"/>',
    "deploy": '<path d="M7 18.5a4.5 4.5 0 0 1-.6-8.96 6 6 0 0 1 11.7 1.5 3.8 3.8 0 0 1-.6 7.46"/><path d="M12 20.5v-8M9 15l3-3 3 3"/>',
    "dot": '<circle cx="12" cy="12" r="2.5"/>',
    "download": '<path d="M12 4v11"/><path d="m7.5 11 4.5 4.5 4.5-4.5"/><path d="M5 19.5h14"/>',
    "external": '<path d="M14 4.5h5.5V10M19.5 4.5 11 13"/><path d="M17.5 13.5V18a1.5 1.5 0 0 1-1.5 1.5H6A1.5 1.5 0 0 1 4.5 18V8A1.5 1.5 0 0 1 6 6.5h4.5"/>',
    "eye": '<path d="M2.8 12c2.3-4 5.4-6 9.2-6s6.9 2 9.2 6c-2.3 4-5.4 6-9.2 6s-6.9-2-9.2-6z"/><circle cx="12" cy="12" r="2.8"/>',
    "file": '<path d="M7 3.5h7l4 4V19a1.5 1.5 0 0 1-1.5 1.5h-9.5A1.5 1.5 0 0 1 5.5 19V5A1.5 1.5 0 0 1 7 3.5z"/><path d="M14 3.5v4h4M9 12.5h6M9 16h4"/>',
    "flag": '<path d="M6 21V4M6 5h11l-2.2 4L17 13H6"/>',
    "flask": '<path d="M9.5 3.5h5M10.5 3.5V9L5.2 18a1.7 1.7 0 0 0 1.5 2.5h10.6a1.7 1.7 0 0 0 1.5-2.5L13.5 9V3.5"/><path d="M8 15h8"/>',
    "flow": '<rect x="3.5" y="4" width="7" height="5" rx="1.5"/><rect x="13.5" y="15" width="7" height="5" rx="1.5"/><path d="M7 9v5.5a2 2 0 0 0 2 2h4.5"/>',
    "folder": '<path d="M3.5 7A1.5 1.5 0 0 1 5 5.5h4.5l2 2.5H19A1.5 1.5 0 0 1 20.5 9.5v8A1.5 1.5 0 0 1 19 19H5a1.5 1.5 0 0 1-1.5-1.5z"/>',
    "gauge": '<path d="M4.5 16.5a8.5 8.5 0 1 1 15 0"/><path d="m12 13.5 3.5-4.5"/><circle cx="12" cy="13.8" r="1"/>',
    "graph": '<circle cx="6" cy="6.5" r="2.5"/><circle cx="18" cy="9" r="2.5"/><circle cx="9" cy="18" r="2.5"/><path d="M8.4 7 15.6 8.5M16.3 10.9 10.7 16.1M6.6 9l1.7 6.6"/>',
    "grid": '<rect x="4" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5"/>',
    "heart": '<path d="M12 20s-7.5-4.3-7.5-9.7A4.3 4.3 0 0 1 12 7.8a4.3 4.3 0 0 1 7.5 2.5C19.5 15.7 12 20 12 20z"/>',
    "home": '<path d="M4 11 12 4.5 20 11v8a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 19z"/><path d="M9.5 20.5v-6h5v6"/>',
    "hook": '<circle cx="14" cy="5.5" r="2"/><path d="M14 7.5V15a4 4 0 0 1-8 0v-2.5"/><path d="m3.8 14.2 2.2-2.2 2.2 2.2"/>',
    "id": '<rect x="3.5" y="5" width="17" height="14" rx="2.5"/><circle cx="9" cy="11" r="2.2"/><path d="M5.8 16.2c.6-1.5 1.7-2.2 3.2-2.2s2.6.7 3.2 2.2M15 10h3M15 13.5h3"/>',
    "key": '<circle cx="8" cy="15" r="4"/><path d="m11 12 8.5-8.5M16 7l2.5 2.5M13.5 9.5l2 2"/>',
    "layers": '<path d="m12 3.5 8.5 4.25L12 12 3.5 7.75z"/><path d="m3.5 12 8.5 4.25L20.5 12M3.5 16.25 12 20.5l8.5-4.25"/>',
    "layout": '<rect x="3.5" y="4" width="17" height="16" rx="2"/><path d="M3.5 9.5h17M9.5 9.5V20"/>',
    "library": '<path d="M5 4.5v15M9.5 4.5v15M13.5 5.5l4.8 14"/>',
    "link": '<path d="M10 14a4 4 0 0 0 5.7 0l3-3A4 4 0 0 0 13 5.3l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
    "list": '<path d="M8.5 6.5h11M8.5 12h11M8.5 17.5h11"/><path d="M4.5 6.5h.1M4.5 12h.1M4.5 17.5h.1"/>',
    "lock": '<rect x="5" y="10.5" width="14" height="10" rx="2"/><path d="M8 10.5V8a4 4 0 0 1 8 0v2.5"/>',
    "network": '<circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><path d="M11 7 6.2 16M13 7l4.8 9M7.2 18h9.6"/>',
    "node": '<circle cx="12" cy="12" r="3.5"/><path d="M12 3v5.5M12 15.5V21M3 12h5.5M15.5 12H21"/>',
    "nut": '<path d="M12 3.5 19.4 7.75v8.5L12 20.5l-7.4-4.25v-8.5z"/><circle cx="12" cy="12" r="3"/>',
    "package": '<path d="M12 3.5 4.5 7.5v9l7.5 4 7.5-4v-9z"/><path d="m4.5 7.5 7.5 4 7.5-4M12 11.5v9"/>',
    "pen": '<path d="m14.5 5.5 4 4L8 20H4v-4z"/><path d="m12.5 7.5 4 4"/>',
    "play": '<circle cx="12" cy="12" r="8.5"/><path d="m10.5 8.8 5 3.2-5 3.2z"/>',
    "plug": '<path d="M9 3.5v5M15 3.5v5"/><path d="M6.5 8.5h11v3a5.5 5.5 0 0 1-11 0z"/><path d="M12 17v3.5"/>',
    "question": '<circle cx="12" cy="12" r="8.5"/><path d="M9.6 9.5a2.5 2.5 0 1 1 3.6 2.3c-.8.4-1.2 1-1.2 1.9"/><path d="M12 16.7v.1"/>',
    "refresh": '<path d="M19.5 12a7.5 7.5 0 0 1-13.2 4.9M4.5 12a7.5 7.5 0 0 1 13.2-4.9"/><path d="M18 3.5v4h-4M6 20.5v-4h4"/>',
    "rewind": '<path d="M11 7 5 12l6 5zM19 7l-6 5 6 5z"/>',
    "route": '<circle cx="6" cy="18" r="2.2"/><circle cx="18" cy="6" r="2.2"/><path d="M8.2 18H14a3 3 0 0 0 0-6h-4a3 3 0 0 1 0-6h5.8"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>',
    "server": '<rect x="4" y="4.5" width="16" height="6" rx="1.5"/><rect x="4" y="13.5" width="16" height="6" rx="1.5"/><path d="M7.5 7.5h.1M7.5 16.5h.1M11 7.5h5M11 16.5h5"/>',
    "share": '<circle cx="6" cy="12" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="18" cy="18" r="2.5"/><path d="m8.3 10.9 7.4-3.8M8.3 13.1l7.4 3.8"/>',
    "shield": '<path d="M12 3.5 5 6v5.5c0 4.3 2.8 7.6 7 9 4.2-1.4 7-4.7 7-9V6z"/><path d="m9 12 2.2 2.2L15 10.5"/>',
    "shuffle": '<path d="M4 8h4.5c3.5 0 3.5 8 7 8H20M4 16h4.5c1 0 1.7-.6 2.3-1.5M20 8h-4.5c-1 0-1.7.6-2.3 1.5"/><path d="m17.5 5.5 2.5 2.5-2.5 2.5M17.5 13.5 20 16l-2.5 2.5"/>',
    "sliders": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
    "sparkle": '<path d="M12 4c.6 4.2 2.8 6.4 7 7-4.2.6-6.4 2.8-7 7-.6-4.2-2.8-6.4-7-7 4.2-.6 6.4-2.8 7-7z"/>',
    "split": '<path d="M4 12h6l4-5.5h6M10 12l4 5.5h6"/><path d="m17.5 4 2.5 2.5L17.5 9M17.5 15l2.5 2.5-2.5 2.5"/>',
    "star": '<path d="m12 3.8 2.5 5.2 5.7.8-4.1 4 1 5.7L12 16.8l-5.1 2.7 1-5.7-4.1-4 5.7-.8z"/>',
    "steps": '<path d="M4 19.5h4.5V15H13v-4.5h4.5V6H20"/>',
    "swap": '<path d="M4 8.5h15M15.5 5 19 8.5 15.5 12M20 15.5H5M8.5 12 5 15.5 8.5 19"/>',
    "target": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1"/>',
    "terminal": '<rect x="3.5" y="4.5" width="17" height="15" rx="2.5"/><path d="m7.5 10 2.5 2-2.5 2M12.5 14.5h4"/>',
    "text": '<path d="M5 5.5h14M5 10h14M5 14.5h9M5 19h6"/>',
    "upload": '<path d="M12 19.5V8.5"/><path d="m7.5 12.5 4.5-4.5 4.5 4.5"/><path d="M5 4.5h14"/>',
    "users": '<circle cx="9" cy="8.5" r="3"/><path d="M3.5 19c.5-3.2 2.7-5 5.5-5s5 1.8 5.5 5"/><path d="M15.5 5.8a3 3 0 0 1 0 5.4M17.5 14.3c1.7.7 2.8 2.3 3 4.7"/>',
    "wand": '<path d="m5 19 10-10M13.5 7.5l3 3"/><path d="M17.5 3.5v3M16 5h3M20 10.5v2M19 11.5h2M9.5 4v2M8.5 5h2"/>',
    "wave": '<path d="M3.5 9c2.8-3 5.7-3 8.5 0s5.7 3 8.5 0M3.5 15c2.8-3 5.7-3 8.5 0s5.7 3 8.5 0"/>',
}

# --------------------------------------------------------------------------
# Which icon a nav item gets. First match wins, in this order.
# --------------------------------------------------------------------------

# 1. By source path, for pages whose nav label comes from the page itself.
PATH_ICONS: dict[str, str] = {
    "core/index.md": "agent",
    "core/engine.md": "graph",
    "mcp/index.md": "plug",
    "mcpcast/index.md": "wand",
    "runtime/index.md": "play",
    "runtime/triggers/index.md": "bolt",
    "runtime/journal/index.md": "book",
    "runtime/distributed/index.md": "network",
    "prompting/index.md": "blocks",
    "blog/index.md": "text",
}

# 2. By the exact nav label.
TITLE_ICONS: dict[str, str] = {
    # Top-level sections
    "Getting Started": "bolt",
    "Agent": "agent",
    "Reasoning Graph": "graph",
    "MCP": "plug",
    "MCPcast": "wand",
    "Agent Runtime": "play",
    "Agent Identity": "id",
    "Prompting & Context": "blocks",
    "Guides": "book",
    "API Reference": "code",
    "Blog": "text",
    "Resources": "grid",
    # Getting Started
    "Installation": "download",
    "Quick Start": "bolt",
    "Key Concepts": "compass",
    "Configuration & Secrets": "sliders",
    "Model Setup": "chip",
    "Installation Extras": "package",
    "What is MCP?": "question",
    "Why Promptise Foundry": "sparkle",
    "Glossary": "library",
    # Agent
    "Setup": "nut",
    "Building Agents": "agent",
    "Tools (@tool)": "nut",
    "Models & Providers": "chip",
    "Server Configuration": "server",
    "SuperAgent Files": "file",
    "Custom Reasoning Patterns": "graph",
    "Cross-Agent Delegation": "share",
    "Memory & State": "database",
    "Memory Providers": "database",
    "RAG Foundation": "search",
    "Conversations": "chat",
    "Semantic Cache": "layers",
    "Context Engine": "sliders",
    "Security & Safety": "shield",
    "Guardrails": "shield",
    "Approval (HITL)": "check",
    "AutoApproval Classifier": "sparkle",
    "Sandbox": "package",
    "Performance": "gauge",
    "Tool Optimization": "gauge",
    "Model Fallback": "shuffle",
    "Adaptive Strategy": "compass",
    "Execution": "play",
    "Streaming": "wave",
    "Events & Notifications": "bell",
    "Observability": "eye",
    "Internals": "braces",
    "Config & Server Specs": "sliders",
    "Types & ModelLike": "code",
    "Default System Prompt": "text",
    "Callback Handler": "hook",
    "Environment Resolver": "terminal",
    "Exceptions": "alert",
    "Projects & promptise run": "folder",
    "CLI Reference": "terminal",
    # Reasoning Graph
    "Nodes & Edges": "node",
    "Nodes": "node",
    "Edges & Transitions": "split",
    "Node Flags": "flag",
    "Patterns & Skills": "grid",
    "Prebuilt Patterns": "grid",
    "Skills Library": "library",
    "Skill Registry": "list",
    "Building Custom Reasoning": "pen",
    "Runtime": "play",
    "Tool Injection": "plug",
    "Processors": "chip",
    "Hooks & Observability": "hook",
    "Serialization & YAML": "braces",
    "Engine Internals": "nut",
    # MCP
    "Server SDK": "server",
    "Client SDK": "plug",
    "Step-by-Step Guide": "steps",
    "Server Fundamentals": "server",
    "Routers & Middleware": "route",
    "Authentication & Security": "key",
    "Multi-Tenancy": "users",
    "Approval Gates (HITL)": "check",
    "Production Features": "shield",
    "Caching & Performance": "gauge",
    "Observability & Monitoring": "eye",
    "Resilience Patterns": "refresh",
    "Queue & Background Jobs": "list",
    "Advanced Patterns": "sparkle",
    "Deployment": "deploy",
    "Client Guide": "plug",
    "Tool Adapter": "swap",
    # MCPcast
    "End to End": "wand",
    "Guided Setup": "compass",
    "Reference": "book",
    "Your Python API": "code",
    "Recipes: Stripe, GitHub, your app": "list",
    # Agent Runtime
    "Core": "package",
    "Agent Processes": "play",
    "Orchestration API": "route",
    "Runtime Manager": "layout",
    "Context & State": "database",
    "Lifecycle Events": "refresh",
    "Runtime Hooks": "hook",
    "Conversation Management": "chat",
    "Configuration": "sliders",
    "Options": "sliders",
    "Agent Manifests": "file",
    "Meta-Tools": "nut",
    "Governance": "shield",
    "Mission Model": "target",
    "Autonomy Budget": "coin",
    "Behavioral Health": "activity",
    "Secret Scoping": "lock",
    "Triggers": "bolt",
    "Cron Trigger": "clock",
    "Event & Webhook": "bell",
    "File Watch": "eye",
    "Journal": "book",
    "Backends": "database",
    "Replay Engine": "refresh",
    "Rewind Engine": "rewind",
    "Distributed": "network",
    "Coordinator": "target",
    "Discovery & Transport": "share",
    "Dashboard": "layout",
    "CLI Commands": "terminal",
    # Agent Identity
    "Overview": "home",
    "Quickstart": "bolt",
    "Guide: End-to-end": "steps",
    "Architecture": "layers",
    "Providers": "cloud",
    "Security": "shield",
    "Migration": "swap",
    # Prompting & Context
    "Building Prompts": "blocks",
    "Layer 1: PromptBlocks": "blocks",
    "Layer 2: ConversationFlow": "flow",
    "Prompt Builder": "pen",
    "Loader & Templates": "file",
    "Shell Context Injection": "terminal",
    "Strategies & Chaining": "link",
    "Strategies": "compass",
    "Prompt Chaining": "link",
    "Context & Variables": "braces",
    "Quality & Testing": "flask",
    "Guards & Validation": "shield",
    "Inspector & Observability": "eye",
    "Testing Utilities": "flask",
    "Suite & Registry": "list",
    # Guides
    "Cookbook (Recipes)": "list",
    "Framework": "layers",
    "Labs": "flask",
    "Learn on promptise.com": "external",
    # API Reference
    "Public API Index": "list",
    "Environment Variables": "terminal",
    "Identity": "id",
    "Prompts & Runtime": "blocks",
    "Advanced": "sparkle",
    "Prompts": "blocks",
    "Utilities": "nut",
    "SuperAgent": "file",
    "Cross-Agent": "share",
    # Resources
    "Showcase": "star",
    "What You Can Build": "star",
    "Submit Your Project": "upload",
    "Examples Gallery": "grid",
    "Project": "folder",
    "Migration Guide": "swap",
    "Changelog": "clock",
    "Contributing": "heart",
    "Help": "question",
    "FAQ": "question",
    # Blog
    "Archive": "clock",
    "Categories": "grid",
}

# 3. By a word in the nav label (lower case).
KEYWORD_ICONS: list[tuple[str, str]] = [
    ("lab:", "flask"),
    ("mcpcast", "wand"),
    ("test", "flask"),
    ("identity", "id"),
    ("tenant", "users"),
    ("multi-user", "users"),
    ("multi-agent", "share"),
    ("memory", "database"),
    ("rag", "search"),
    ("sandbox", "package"),
    ("observab", "eye"),
    ("model", "chip"),
    ("config", "sliders"),
    ("prompt", "blocks"),
    ("runtime", "play"),
    ("context", "layers"),
    ("code", "code"),
    ("mcp", "plug"),
    ("server", "server"),
    ("agent", "agent"),
    ("entra", "cloud"),
    ("aws", "cloud"),
    ("google", "cloud"),
    ("spiffe", "key"),
    ("oidc", "key"),
    ("guide", "book"),
]

DEFAULT_ICON = "dot"

# Pages that get a card grid of their section although they are not an index.md.
OVERVIEW_PAGES = {"core/engine.md", "identity/overview.md"}
# Index pages that write their own cards and get no grid from the nav.
NO_SECTION_CARDS = {"index.md"}

_url_icons: dict[str, str] = {}


def icon_svg(name: str | None, css_class: str = "pf-ico") -> Markup:
    """One icon as inline SVG. Unknown names fall back to a dot."""
    body = ICONS.get(name or "", ICONS[DEFAULT_ICON])
    return Markup(
        f'<svg class="{css_class}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" focusable="false">{body}</svg>'
    )


def art_svg(name: str | None) -> str:
    """Card artwork: the icon laid flat on an isometric tile."""
    body = ICONS.get(name or "", ICONS[DEFAULT_ICON])
    scale, cx, cy, margin, depth, lift = 1.7, 80.0, 46.0, 5.0, 9.0, 15.0
    half_w = (24 + 2 * margin) * scale
    half_h = half_w / 2

    def rhombus(y: float) -> str:
        return f"M{cx} {y - half_h}L{cx + half_w} {y}L{cx} {y + half_h}L{cx - half_w} {y}Z"

    left = (
        f"M{cx - half_w} {cy}L{cx} {cy + half_h}V{cy + half_h + depth}L{cx - half_w} {cy + depth}Z"
    )
    right = (
        f"M{cx + half_w} {cy}L{cx} {cy + half_h}V{cy + half_h + depth}L{cx + half_w} {cy + depth}Z"
    )
    matrix = f"matrix({scale} {scale / 2} {-scale} {scale / 2} {cx} {cy - 12 * scale})"
    return (
        '<svg class="pf-art" viewBox="0 0 160 106" fill="none" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true" focusable="false">'
        f'<path class="pf-art__base" d="{rhombus(cy + lift)}"/>'
        f'<path class="pf-art__side pf-art__side--l" d="{left}"/>'
        f'<path class="pf-art__side pf-art__side--r" d="{right}"/>'
        f'<path class="pf-art__top" d="{rhombus(cy)}"/>'
        f'<g class="pf-art__glyph" transform="{matrix}">{body}</g>'
        "</svg>"
    )


def pick_icon(title: str | None, src_uri: str | None, section_icon: str | None) -> str:
    if src_uri and src_uri in PATH_ICONS:
        return PATH_ICONS[src_uri]
    if title:
        if title in TITLE_ICONS:
            return TITLE_ICONS[title]
        lowered = title.lower()
        for word, icon in KEYWORD_ICONS:
            if word in lowered:
                return icon
    return section_icon or DEFAULT_ICON


# --------------------------------------------------------------------------
# MkDocs events
# --------------------------------------------------------------------------


def on_env(env, config, files):
    env.globals["pf_icon"] = icon_svg
    return env


def on_nav(nav, config, files):
    _url_icons.clear()

    def walk(items, section_icon):
        for item in items:
            src = item.file.src_uri if getattr(item, "file", None) else None
            item.pf_icon = pick_icon(item.title, src, section_icon)
            if getattr(item, "is_page", False):
                _url_icons[_key(item.url)] = item.pf_icon
            if getattr(item, "children", None):
                walk(item.children, section_icon or item.pf_icon)

    for top in nav.items:
        top.pf_icon = pick_icon(top.title, None, None)
        if getattr(top, "is_page", False):
            _url_icons[_key(top.url)] = top.pf_icon
        if getattr(top, "children", None):
            walk(top.children, top.pf_icon)
    return nav


def on_page_context(context, page, config, nav):
    content = page.content or ""
    if 'class="pf-cards"' in content:
        content = _LIST_CARDS.sub(lambda m: _list_to_cards(m, page), content)
    grid = _overview_cards(page)
    if grid:
        content, done = _LEDE.subn(lambda m: m.group(0) + grid, content, count=1)
        if not done:
            content = grid + content
    page.content = content
    return context


# --------------------------------------------------------------------------
# Cards
# --------------------------------------------------------------------------

_LIST_CARDS = re.compile(r'<div class="pf-cards"[^>]*>\s*<ul>(.*?)</ul>\s*</div>', re.S)
_ITEM = re.compile(r"<li>(.*?)</li>", re.S)
_HREF = re.compile(r'<a\b[^>]*?\bhref="([^"]*)"')
_ICON_ATTR = re.compile(r'data-pf-icon="([^"]+)"')
_LEDE = re.compile(r"</h1>\s*(?:<p>.*?</p>)?", re.S)


def _key(url: str) -> str:
    path = urlsplit(url).path.strip("/")
    return posixpath.normpath(path) if path else ""


def _card(art_icon: str, body: str) -> str:
    return (
        '<div class="pf-card">'
        f'<div class="pf-card__art">{art_svg(art_icon)}</div>'
        f'<div class="pf-card__body">{body}</div>'
        "</div>"
    )


def _list_to_cards(match: re.Match, page) -> str:
    cards = []
    for item in _ITEM.finditer(match.group(1)):
        body = item.group(1).strip()
        icon = None
        named = _ICON_ATTR.search(body)
        href = _HREF.search(body)
        if named:
            icon = named.group(1)
        elif href and not urlsplit(href.group(1)).scheme:
            icon = _url_icons.get(_key(urljoin("/" + page.url, href.group(1))))
        cards.append(_card(icon or DEFAULT_ICON, body))
    return '<div class="pf-cards">' + "".join(cards) + "</div>"


def _first_page(item):
    while getattr(item, "children", None):
        item = item.children[0]
    return item


def _short(text: str, limit: int = 180) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:.") + "…"


def _section_summary(section) -> str:
    titles = [str(child.title) for child in section.children if child.title]
    if len(titles) <= 4:
        return ", ".join(titles) + "."
    return ", ".join(titles[:3]) + f" and {len(titles) - 3} more."


def _overview_cards(page) -> str | None:
    parent = page.parent
    src = page.file.src_uri
    if parent is None or src.startswith("blog/") or src in NO_SECTION_CARDS:
        return None
    if not (page.is_index or src in OVERVIEW_PAGES) or parent.children[0] is not page:
        return None
    cards = []
    for child in parent.children:
        if child is page:
            continue
        if getattr(child, "is_section", False):
            target, summary = _first_page(child), _section_summary(child)
        else:
            target = child
            summary = (
                _short(child.meta.get("description", ""))
                if getattr(child, "is_page", False)
                else ""
            )
        url = target.url
        external = bool(urlsplit(url).scheme)
        href = url if external else get_relative_url(url, page.url)
        body = f'<p><a href="{escape(href)}">{escape(str(child.title))}</a></p>'
        if summary:
            body += f"<p>{escape(summary)}</p>"
        cards.append(_card(getattr(child, "pf_icon", DEFAULT_ICON), body))
    if len(cards) < 2:
        return None
    return '<div class="pf-cards pf-cards--section">' + "".join(cards) + "</div>"
