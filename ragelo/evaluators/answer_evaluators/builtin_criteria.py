from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from ragelo.evaluators.answer_evaluators.answer_context import add_context
from ragelo.types.answer_formats import (
    CitationExcerptEvaluation,
    CitationQualityResult,
    CitationQualitySchema,
    ClaimEvaluation,
    Criterion,
    EvidenceRecallResult,
    EvidenceRecallSchema,
    EvidenceSnippetEvaluation,
)
from ragelo.types.evaluables import Document
from ragelo.types.formats import LLMInputPrompt
from ragelo.utils import string_to_template, warn_once

if TYPE_CHECKING:
    from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
    from ragelo.types.query import Query

logger = logging.getLogger(__name__)

EVIDENCE_RECALL_SYSTEM_PROMPT = string_to_template(
    """
    You are tasked with evaluating whether specific evidence snippets are present in a report.
    You will be given a list of evidence snippets and a report. For each snippet, determine whether
    the snippet's content is partly or completely present in the report.
    Be thorough: a snippet counts as present if the report conveys the same information,
    even if the exact wording differs.
    """
)

EVIDENCE_RECALL_USER_PROMPT = string_to_template(
    """
    [Evidence Snippets to Check]
    {% for snippet in snippets %}
    {{ loop.index }}. {{ snippet }}
    --------------------------------
    {% endfor %}

    [Report]
    {{ answer_text }}
    """
)

CITATION_QUALITY_SYSTEM_PROMPT = string_to_template(
    """
    You are tasked with evaluating the citation quality of a report.
    You should:
    1. Identify all distinct claims made in the report.
    2. For each claim, determine whether it is supported by a citation (a reference to a source document).
    3. Identify all citations in the report.
    4. For each citation, determine whether it includes a relevant excerpt or quote from the source.

    {% if has_documents %}
    The documents in the context are the relevant sources. The answer can cite a document by its id or by its number. The documents retrieved by the agent have the first numbers.
    If an answer cites one of these documents, its excerpt only counts if the document contains it, or says the same in other words.
    An excerpt that the document does not contain, or that contradicts the document, is not a relevant excerpt.
    {% endif %}
    """
)

CITATION_QUALITY_USER_PROMPT = string_to_template(
    """
    [Report]
    {{ answer_text }}
    """
)


def get_evidence_snippets(query: Query, config_snippets: dict[str, list[str]] | None) -> list[str]:
    """Returns the evidence for a query.

    The evidence in a rubric can be the id of a document. It is replaced with the text of the document.
    """
    if config_snippets and config_snippets.get(query.qid):
        return config_snippets[query.qid]

    texts = {did: document.text for did, document in query.retrieved_docs.items() if document.text}
    evidence = [snippet for criterion in query.rubric for snippet in criterion.evidence]
    snippets = [texts.get(snippet.strip("[] "), snippet) for snippet in evidence]
    if not snippets and not texts:
        warn_once(f"Query {query.qid} has no evidence. Its answers are evaluated without evidence recall.")
    return list(dict.fromkeys(snippets or texts.values()))


def sort_documents(query: Query, agent: str) -> list[Document]:
    """Returns the documents, with the ones of `agent` first.

    A citation such as [1] then has the same number in the answer and in the prompt.
    """
    return sorted(query.retrieved_docs.values(), key=lambda document: -document.retrieved_by.get(agent, -math.inf))


async def evaluate_evidence_recall(
    llm_provider: BaseLLMProvider,
    answer_text: str,
    snippets: list[str],
) -> EvidenceRecallResult:
    system_prompt = EVIDENCE_RECALL_SYSTEM_PROMPT.render()
    user_prompt = EVIDENCE_RECALL_USER_PROMPT.render(snippets=snippets, answer_text=answer_text)
    llm_input = LLMInputPrompt(system_prompt=system_prompt, user_message=user_prompt)
    llm_response = await llm_provider.call_async(llm_input, response_schema=EvidenceRecallSchema)

    checks = {check.number: check for check in llm_response.parsed_answer.evaluations}
    evaluations = [
        EvidenceSnippetEvaluation(snippet=snippet, reasoning=checks[number].reasoning, present=checks[number].present)
        for number, snippet in enumerate(snippets, start=1)
        if number in checks
    ]
    if len(evaluations) != len(snippets):
        logger.warning(
            f"The judge checked {len(evaluations)} of {len(snippets)} evidence snippets. The others count as missing."
        )
    snippets_found = sum(evaluation.present for evaluation in evaluations)
    return EvidenceRecallResult(
        snippet_evaluations=evaluations,
        snippets_found=snippets_found,
        total_snippets=len(snippets),
        recall=snippets_found / len(snippets),
    )


async def evaluate_citation_quality(
    llm_provider: BaseLLMProvider,
    answer_text: str,
    documents: list[Document],
    max_context_chars: int,
) -> CitationQualityResult:
    system_prompt = CITATION_QUALITY_SYSTEM_PROMPT.render(has_documents=bool(documents))
    user_prompt = CITATION_QUALITY_USER_PROMPT.render(answer_text=answer_text)
    llm_input = LLMInputPrompt(system_prompt=system_prompt, user_message=user_prompt)
    llm_input = add_context(llm_input, documents, {}, max_context_chars)
    llm_response = await llm_provider.call_async(llm_input, response_schema=CitationQualitySchema)

    claims: list[ClaimEvaluation] = llm_response.parsed_answer.claims
    citations: list[CitationExcerptEvaluation] = llm_response.parsed_answer.citations
    total_claims = len(claims)
    total_citations = len(citations)
    claims_with_citations = sum(1 for c in claims if c.has_citation)
    citations_with_excerpts = sum(1 for c in citations if c.has_relevant_excerpt)

    return CitationQualityResult(
        claim_evaluations=claims,
        citation_evaluations=citations,
        claims_with_citations_ratio=claims_with_citations / total_claims if total_claims > 0 else 0.0,
        citations_with_excerpts_ratio=citations_with_excerpts / total_citations if total_citations > 0 else 0.0,
    )


def evidence_recall_criterion(weight: float) -> Criterion:
    return Criterion(
        criterion_name="evidence_recall",
        short_question="Does the answer include the evidence available in the retrieved documents?",
        weight=weight,
    )


def citation_quality_criterion(weight: float) -> Criterion:
    return Criterion(
        criterion_name="citation_quality",
        short_question="Are the answer's claims supported by citations with relevant excerpts?",
        weight=weight,
    )


def citation_quality_score(result: CitationQualityResult) -> float:
    return (result.claims_with_citations_ratio + result.citations_with_excerpts_ratio) / 2.0
