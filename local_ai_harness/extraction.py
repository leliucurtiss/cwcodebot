from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator
from dataclasses import dataclass

from .knowledge import KnowledgeManager, KNNode, KNEdge
from .anchors import SymbolicAnchorResolver, Anchor
from .gateway import MaasGateway

logger = logging.getLogger(__name__)

@dataclass
class FactCandidate:
    subject: str
    subject_type: str
    predicate: str
    target: str
    target_type: str
    anchor: str  # Format: "filename :: symbol"
    evidence: str # The snippet of code that supports this

class KnowledgeExtractor:
    """
    The Skeptic Extraction Pipeline.
    Implements Candidate Generation -> Source Anchoring -> Adversarial Verification.
    """

    def __init__(self, gateway: MaasGateway, knowledge_manager: KnowledgeManager, anchor_resolver: SymbolicAnchorResolver):
        self.gateway = gateway
        self.knowledge_manager = knowledge_manager
        self.anchor_resolver = anchor_resolver

    async def extract_from_text(self, text: str, context_file: str | None = None) -> list[FactCandidate]:
        """
        Step 1: Candidate Generation.
        Ask the LLM to find potential facts and their symbolic anchors.
        """
        prompt = f"""
        You are a Knowledge Extraction Agent. Your goal is to extract concrete, verifiable architectural and logic facts from the provided text.

        RULES:
        1. Only extract facts that are EXPLICITLY stated. Do not infer.
        2. Every fact MUST have a symbolic anchor in the format 'filename :: symbol' (e.g., 'auth.py :: validate_token').
        3. If no symbolic anchor can be found, do not extract the fact.
        4. Output ONLY a JSON list of objects with keys: subject, subject_type, predicate, target, target_type, anchor, evidence.

        TEXT:
        {text}
        """

        # Using the MaaS gateway to get a structured response
        # In a real scenario, we would use a structured output/tool call.
        # For now, we assume the model returns a JSON list.
        response = await self.gateway.chat_completion({
            "model": "devstral", # Or the configured default
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        })

        content = response.get("choices", [{}])[0].get("message", {}).get("content", "[]")

        try:
            # Clean up potential markdown markers
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            candidates = json.loads(content)
            return [FactCandidate(**c) for c in candidates]
        except Exception as e:
            logger.error(f"Failed to parse extraction candidates: {e}")
            return []

    async def verify_candidate(self, candidate: FactCandidate) -> bool:
        """
        Step 2: Adversarial Verification (The Skeptic).
        Verify the fact against the RAW source code at the anchor.
        """
        # 1. Resolve the anchor to raw code
        anchor = self.anchor_resolver.resolve(candidate.anchor)
        if not anchor:
            logger.warning(f"Skeptic: Anchor {candidate.anchor} could not be resolved. Rejecting.")
            return False

        # 2. Fetch the actual raw code from the workspace
        try:
            from pathlib import Path
            file_path = Path(anchor.file_path)
            # In real app, this should go through WorkspaceReader
            content = file_path.read_text(encoding="utf-8").splitlines()
            evidence_block = "\n".join(content[anchor.start_line-1 : anchor.end_line])
        except Exception as e:
            logger.error(f"Skeptic: Could not read source for {candidate.anchor}: {e}")
            return False

        # 3. Ask a second LLM call to REFUTE the fact based on the raw code
        refute_prompt = f"""
        You are a Skeptic Verifier. Your goal is to REFUTE the following claim.

        CLAIM: {candidate.subject} ({candidate.subject_type}) {candidate.predicate} {candidate.target} ({candidate.target_type})
        RAW SOURCE CODE:
        ---
        {evidence_block}
        ---

        Does the raw source code EXPLICITLY support this claim?
        If the claim is implied, guessed, or slightly inaccurate, you MUST refute it.
        Respond with ONLY 'TRUE' if the code explicitly proves the claim, or 'FALSE' if it does not.
        """

        response = await self.gateway.chat_completion({
            "model": "devstral",
            "messages": [{"role": "user", "content": refute_prompt}],
            "temperature": 0.0,
        })

        verdict = response.get("choices", [{}])[0].get("message", {}).get("content", "").strip().upper()
        return "TRUE" in verdict

    async def process_and_commit(self, text: str) -> int:
        """
        Full pipeline: Extract -> Verify -> Commit.
        """
        candidates = await self.extract_from_text(text)
        committed_count = 0

        for candidate in candidates:
            if await self.verify_candidate(candidate):
                self.knowledge_manager.add_edge(
                    candidate.subject, candidate.subject_type,
                    candidate.target, candidate.target_type,
                    candidate.predicate,
                    candidate.anchor
                )
                committed_count += 1

        return committed_count
