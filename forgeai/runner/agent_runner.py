"""Generic runtime runner that executes ANY produced AgentDefinition."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from forgeai.config import ForgeConfig
from forgeai.ingestion.loader import LoadedDocument, load_documents_from_dir
from forgeai.ingestion.retriever import HybridRetriever, RetrievedChunk
from forgeai.llm.client import LLMClient
from forgeai.models import AgentDefinition
from forgeai.tools.registry import ToolRegistry


@dataclass
class AgentTurnResult:
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    retrieved_sources: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = field(default_factory=list)
    context_text: str = ""
    latency_ms: float = 0.0
    tokens_used: int = 0


class AgentRunner:
    """Loads any declarative AgentDefinition and runs grounded Q&A + tool execution."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        llm: LLMClient | None = None,
        docs: list[LoadedDocument] | None = None,
        docs_dir_override: str | None = None,
    ) -> None:
        self.agent_def = agent_def
        self.config = ForgeConfig()
        self.llm = llm or LLMClient(self.config)
        effective_docs_dir = docs_dir_override or agent_def.docs_dir
        self.docs_dir = effective_docs_dir
        self.docs = docs if docs is not None else load_documents_from_dir(effective_docs_dir)
        self.retriever = HybridRetriever(self.docs, agent_def.retrieval_config)
        self.registry = ToolRegistry(effective_docs_dir)

    @classmethod
    def from_file(
        cls,
        agent_json_path: str | Path,
        llm: LLMClient | None = None,
        docs_dir_override: str | None = None,
    ) -> "AgentRunner":
        agent_path = Path(agent_json_path).resolve()
        raw = agent_path.read_text(encoding="utf-8")
        agent_def = AgentDefinition.model_validate_json(raw)
        resolved_override = docs_dir_override
        if not resolved_override and not Path(agent_def.docs_dir).exists():
            # Cross-platform fallback when agent_definition.json moves across OS/cloud hosts
            for candidate in (agent_path.parent.parent / "docs", agent_path.parent / "uploaded_docs"):
                if candidate.exists():
                    resolved_override = str(candidate)
                    break
        return cls(agent_def=agent_def, llm=llm, docs_dir_override=resolved_override)

    def rebuild_retriever(self) -> None:
        self.retriever = HybridRetriever(self.docs, self.agent_def.retrieval_config)

    def _build_runtime_system_prompt(self) -> str:
        contract = self.agent_def.output_contract
        contract_block = [
            "=== OUTPUT CONTRACT ===",
            f"- Citation format required: {contract.citation_format} (when answering from documents).",
            f"- Refusal phrase when evidence is missing or out-of-scope: \"{contract.refusal_phrase}\"",
            f"- Maximum length: {contract.max_words} words.",
            "- Speculation is strictly forbidden: NEVER invent facts, figures, dates, or sources.",
        ]
        if contract.rules:
            for r in contract.rules:
                contract_block.append(f"- {r}")

        if self.agent_def.tools:
            contract_block.append(
                f"- Enabled tools ONLY: {', '.join(self.agent_def.tools)}. Use tools when precise lookups, math, or dates are needed."
            )
            contract_block.append(
                f"- TOOL-FIRST RULE: Before refusing any question, ALWAYS check if an enabled tool ({', '.join(self.agent_def.tools)}) can look up missing records (e.g., CSV rows/part IDs) or compute exact arithmetic."
            )
        else:
            contract_block.append("- No external tools are attached. Rely solely on the retrieved document chunks.")

        if self.agent_def.must_refuse_topics:
            contract_block.append(
                "- Must-refuse / unsupported topics: " + "; ".join(self.agent_def.must_refuse_topics)
            )

        return self.agent_def.system_prompt.strip() + "\n\n" + "\n".join(contract_block)

    @staticmethod
    def _format_retrieved_context(chunks: list[RetrievedChunk], max_chars: int = 2600) -> str:
        if not chunks:
            return "[NO RELEVANT DOCUMENT CHUNKS RETRIEVED]"
        blocks = []
        total_len = 0
        for idx, rc in enumerate(chunks, start=1):
            c = rc.chunk
            block = (
                f"--- Chunk {idx} | Source: {c.filename} ({c.unit_label}) | Relevance: {rc.score:.3f} ---\n{c.text}"
            )
            if idx > 2 and total_len + len(block) > max_chars:
                break
            blocks.append(block)
            total_len += len(block)
        return "\n\n".join(blocks)

    @staticmethod
    def _parse_text_tool_calls(content: str, allowed_tools: list[str]) -> list[dict[str, Any]]:
        """Fallback parser for small open models emitting text/XML-style tool calls."""
        if not content or not allowed_tools:
            return []
        calls: list[dict[str, Any]] = []
        # Match <function=tool_name>{...}</function>
        for idx, m in enumerate(re.finditer(r"<function=([a-zA-Z0-9_]+)>\s*(\{[\s\S]*?\})\s*</function>", content)):
            name, args_raw = m.group(1), m.group(2)
            if name in allowed_tools:
                calls.append({"id": f"txt_call_{idx}", "type": "function", "function": {"name": name, "arguments": args_raw}})
        if calls:
            return calls
        # Match standalone JSON object with {"name": "<tool>", "arguments": {...}}
        stripped = content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                name = obj.get("name") or obj.get("tool")
                if name in allowed_tools:
                    args = obj.get("arguments") or obj.get("args") or {}
                    return [{"id": "txt_call_0", "type": "function", "function": {"name": name, "arguments": args}}]
            except json.JSONDecodeError:
                pass
        return []

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.1,
    ) -> AgentTurnResult:
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question)
        context_text = self._format_retrieved_context(retrieved)
        retrieved_sources = list(dict.fromkeys(rc.chunk.filename for rc in retrieved))

        system_prompt = self._build_runtime_system_prompt()
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if history:
            for h in history[-6:]:
                messages.append({"role": h["role"], "content": h["content"]})

        tool_hint = (
            f" If any needed record (e.g. a part ID or CSV row) or calculation is missing from Retrieved Document Context, "
            f"call your enabled tools ({', '.join(self.agent_def.tools)}) BEFORE answering or refusing."
            if self.agent_def.tools
            else ""
        )
        user_payload = (
            f"Retrieved Document Context:\n{context_text}\n\n"
            f"User Question: {question}\n\n"
            "Answer strictly using only the Retrieved Document Context and any enabled tool outputs. "
            "Cite exact filenames like [Source: filename]. If the context and tools do not support an answer "
            f"or the question falls into a must-refuse topic, refuse clearly.{tool_hint}"
        )
        messages.append({"role": "user", "content": user_payload})

        tool_schemas = self.registry.get_openai_schemas(self.agent_def.tools) if self.agent_def.tools else None
        tools_called: list[str] = []
        tool_outputs: list[dict[str, Any]] = []
        total_tokens = 0

        # Bounded tool loop (max 3 tool rounds)
        final_answer = ""
        for round_idx in range(4):
            resp = self.llm.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=800,
                tools=tool_schemas,
            )
            total_tokens += resp.total_tokens

            effective_calls = list(resp.tool_calls or [])
            if not effective_calls and self.agent_def.tools and round_idx < 3:
                effective_calls = self._parse_text_tool_calls(resp.content, self.agent_def.tools)

            if effective_calls and self.agent_def.tools:
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content or "",
                        "tool_calls": effective_calls,
                    }
                )
                for tc in effective_calls:
                    fn = tc.get("function") or {}
                    t_name = fn.get("name", "")
                    t_args = fn.get("arguments", {})
                    t_result = self.registry.execute(t_name, t_args, allowed_tools=self.agent_def.tools)
                    tools_called.append(t_name)
                    tool_outputs.append({"tool": t_name, "arguments": t_args, "output": t_result})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", t_name),
                            "name": t_name,
                            "content": t_result,
                        }
                    )
                continue

            final_answer = resp.content.strip()
            break

        if not final_answer:
            # Force final text response without tools if tool loop ended without content
            synth_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "Provide the final grounded answer now using only the Retrieved Document Context "
                        "and tool outputs above, citing exact filenames. Do not call any more tools."
                    ),
                }
            ]
            resp = self.llm.chat(messages=synth_messages, temperature=temperature, max_tokens=1000, tools=None)
            total_tokens += resp.total_tokens
            final_answer = resp.content.strip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Include tool output context for downstream groundedness auditing
        full_context_for_audit = context_text
        if tool_outputs:
            full_context_for_audit += "\n\n=== TOOL OUTPUTS ===\n" + json.dumps(tool_outputs, ensure_ascii=False, indent=2)

        return AgentTurnResult(
            question=question,
            answer=final_answer,
            retrieved_chunks=retrieved,
            retrieved_sources=retrieved_sources,
            tools_called=tools_called,
            tool_outputs=tool_outputs,
            context_text=full_context_for_audit,
            latency_ms=latency_ms,
            tokens_used=total_tokens,
        )


def run_interactive_chat(agent_json_path: str | Path, docs_dir_override: str | None = None) -> None:
    """Minimal interactive CLI chat runner for any produced AgentDefinition."""
    console = Console()
    runner = AgentRunner.from_file(agent_json_path, docs_dir_override=docs_dir_override)
    ad = runner.agent_def
    console.print(
        Panel(
            f"[bold cyan]{ad.name}[/bold cyan] (v{ad.version})\n"
            f"Docs: {runner.docs_dir} ({len(runner.docs)} files, {len(runner.retriever.chunks)} chunks)\n"
            f"Tools: {', '.join(ad.tools) if ad.tools else 'None'}\n"
            f"Type 'exit' or 'quit' to stop.",
            title="ForgeAI Agent Runner",
        )
    )
    history: list[dict[str, str]] = []
    while True:
        try:
            q = console.input("\n[bold green]You>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye.")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", ":q"}:
            console.print("Goodbye.")
            break
        res = runner.ask(q, history=history)
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": res.answer})
        console.print(Markdown(res.answer))
        meta = f"Sources: {', '.join(res.retrieved_sources) or 'none'} | Tools: {', '.join(res.tools_called) or 'none'} | {res.latency_ms:.0f} ms"
        console.print(f"[dim]{meta}[/dim]")
