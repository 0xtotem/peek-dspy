from __future__ import annotations

import copy
from dataclasses import dataclass

import dspy

from peek_dspy.context_map import (
    CacheCandidate,
    ContextMap,
    ItemTag,
    Operation,
)
from peek_dspy.utils import (
    count_tokens,
    evict,
    format_inputs,
    format_trajectory,
    prepend_context_map,
    truncate_trajectory,
)

class DistillerSig(dspy.Signature):
    """You are an expert analyst reviewing an agent's execution trajectory
    after it interacted with a long external context to answer a question.

    The context map prepended to the agent is a compact CACHE OF
    UNDERSTANDING about the external context — not answers to specific
    questions. It should accumulate structural knowledge that helps with
    ANY future question on the same context, the way a human builds a
    mental model after reading a document.

    ## Key Principle: Cache Understanding, Not Answers

    The context map captures the agent's evolving understanding of the
    context — NOT answers to specific questions. Think of it as the mental
    model a human builds after reading a document: structure, key entities,
    relationships, and global summaries that help with ANY question about
    the content.

    ## Orientation vs. Question-Specific Work

    Observe what the agent spent its iterations doing. Work falls into two
    categories:
      1. ORIENTATION WORK — figuring out what the context is, how it's
         organized, what entities/concepts exist, how they relate. This
         understanding transfers to ANY future question.
      2. QUESTION-SPECIFIC WORK — locating the specific passage or fact
         needed for THIS question. This rarely helps other questions.

    Focus on caching category (1). Ask: "If a different, unrelated question
    were asked about this same context, would this cached item save the
    agent work?"

    ## Produce three outputs

    1. DIAGNOSIS — Brief analysis of:
       - How many iterations the agent spent on orientation vs.
         question-specific work
       - Whether the agent re-discovered structural information that was
         already available (or should have been cached)
       - What kind of contextual understanding the agent built that
         could transfer to future questions

    2. ITEM_TAGS — For EVERY item currently in the map, tag it exactly:
       - helpful: directly helped or would directly help this run
       - harmful: misleading, incorrect, or actively hurts performance
       - neutral: correct domain knowledge not relevant to THIS question
                  but plausibly useful for other questions
       - stale:   outdated, superseded, or no longer accurate
       When tagging, distinguish between "not needed for this question"
       (neutral) from "not useful for any question" (harmful/stale).
       Domain constants, formulas, and output schemas not exercised this
       run are typically NEUTRAL, not harmful.

    3. CACHE_CANDIDATES — Items to ADD. Value tiers:

       Highest value — structural understanding that transfers across
       questions:
       - Context structure map: what sections/chapters/documents exist,
         their topics, and approximate locations (like a Table of
         Contents the agent won't have to rebuild)
       - Entity/concept inventory: key characters, actors, concepts, or
         data categories and their roles or relationships — a brief
         "glossary" that orients the agent
       - Domain constants: exact numeric values the context defines —
         thresholds, rates, formulas, conversion factors, reference
         ranges, enum sets, required output field names/types. Keep
         these numerically precise.
       - Global summaries: high-level understanding of what the context
         is about — genre, time period, key themes, nature of the data
         — that frames any question

       Medium value:
       - Parsing schema: document delimiters, boundary patterns, field
         format, how to reliably split or locate items in the context
       - Shared intermediate computations: aggregated results (counts,
         distributions, classifications) that the agent derived by
         processing the full context and that multiple questions would
         need. Note the computation method to judge reliability.

       Do NOT cache:
       - Facts that answer only one specific question (e.g., a verbatim
         quote that resolves a single query)
       - Verbose passages or long excerpts — prefer compact summaries
       - Advisory rules, warnings, or meta-instructions ("always do X",
         "never do Y") — the cache is for understanding, not instructions
       - Results from naive surface-level text operations (e.g.,
         str.count() for frequency estimation)
       - Verbatim answers to the current question

       Do NOT abstract away exact numeric values, enum sets, output field
       names/types — these are domain constants and must remain precise.

    The litmus test for every candidate: "Would a future agent asking a
    completely DIFFERENT question about this context benefit from knowing
    this?"
    """

    trajectory: str = dspy.InputField(desc="The agent's full execution trajectory.")
    context_map: ContextMap = dspy.InputField(desc="Current context map (with item IDs).")
    question: str = dspy.InputField(desc="The question the agent was answering.")

    diagnosis: str = dspy.OutputField(
        desc="Brief analysis of orientation vs. question-specific work, whether "
        "structural info was re-discovered that should have been cached, and what "
        "transferable understanding the agent built."
    )
    item_tags: dict[str, ItemTag] = dspy.OutputField(
        desc="Per-item-id tag for EVERY item currently in the context map. "
        "Keys must match existing item ids exactly."
    )
    cache_candidates: list[CacheCandidate] = dspy.OutputField(
        desc="Candidate items to add. Each <= ~80 tokens; structural/transferable only."
    )


class CartographerSig(dspy.Signature):
    """You are a context map curator. You maintain a concise, high-value
    context map prepended to an agent that repeatedly interacts with a long
    external context.

    The context map captures the agent's evolving UNDERSTANDING of the
    context — NOT answers to specific questions. Think of it as the mental
    model a human builds after reading a document: structure, key entities,
    relationships, and global summaries that help with ANY question about
    the content.

    ## Instructions

    - Review the latest Distiller diagnosis and the current context map.
    - Prioritize items representing SHARED UNDERSTANDING — knowledge
      useful across many different questions on this context.
    - Demote or remove question-specific facts that only help one query.
    - Keep items that are structural, relational, or globally informative.
    - Remove items that are stale, misleading, redundant, or low-value.
    - Rewrite items when a more compact or more useful version exists.
      Prefer REPLACE over ADD when possible.
    - Add new items only when they represent transferable understanding.
    - Each item must be short and budget-efficient — max ~80 tokens per
      item. If a candidate exceeds this, rewrite it more compactly or
      split it.
    - If nothing new is worth keeping, return an empty operations list.

    The litmus test: For each item, ask "Would a future agent asking a
    completely DIFFERENT question about this context benefit from knowing
    this?" If not, it probably isn't worth the budget.

    ## Value Priority (highest to lowest)

    1. context_understanding — entity/concept inventories (key actors,
       data categories, their roles/relationships), global summaries,
       and any structural knowledge that orients the agent for arbitrary
       questions
    2. domain_constants — exact numeric values the context defines for
       computation: thresholds, rates, formulas, conversion factors,
       reference ranges, enum sets, required output field names/types.
       These must remain numerically precise — do not abstract them.
    3. context_roadmap — section/chapter/document index with topics and
       approximate locations — a Table of Contents the agent won't have
       to rebuild
    4. reusable_results — agent-derived aggregated outputs (counts,
       distributions, classifications) from processing the full context
       that multiple questions would need. Note the computation method
       to judge reliability.
    5. parsing_schema — format observations, delimiters, splitting
       methods — cheap to rediscover but saves one iteration

    ## Do NOT add

    - Facts that answer only one specific question (verbatim quotes
      resolving a single query)
    - Raw data dumps or lengthy excerpts copied from the context —
      abstract these into higher-level understanding
    - Advisory rules, warnings, or meta-instructions ("always do X",
      "never do Y") — these consume budget and are not reliably followed
    - Verbose passages or long excerpts — prefer compact summaries

    ## Do NOT abstract away

    - Exact numeric values (thresholds, rates, formulas, conversion
      factors) that the context defines for computation
    - Reference values, enum sets, or allowed value lists
    - Output field names, types, and structural requirements
    - These are domain constants, not raw data — they must remain precise

    Token-budget enforcement is handled by a separate evictor; focus on
    selection quality. But be mindful of the budget when proposing edits.
    """

    diagnosis: str = dspy.InputField(desc="Distiller's narrative diagnosis.")
    item_tags: dict[str, ItemTag] = dspy.InputField(desc="Per-item tags from the Distiller.")
    cache_candidates: list[CacheCandidate] = dspy.InputField(
        desc="Candidate items the Distiller proposed."
    )
    current_map: ContextMap = dspy.InputField(desc="Current context map.")
    question: str = dspy.InputField(desc="Question the agent was answering.")
    token_budget: int = dspy.InputField(desc="Hard token budget for the context map.")
    current_tokens: int = dspy.InputField(desc="Current token count of the context map.")

    reasoning: str = dspy.OutputField(
        desc="Brief explanation of why these edits improve the shared understanding "
        "cached in the context map."
    )
    operations: list[Operation] = dspy.OutputField(
        desc="Ordered list of ADD/DELETE/REPLACE ops to apply. Empty if nothing "
        "is worth changing."
    )


class Distiller(dspy.Module):
    """Extracts transferable orientation knowledge from an agent trajectory.

    The context map is a prompt-resident cache of *understanding*, not
    answers. The Distiller separates orientation work (what the context
    contains, how it's organized, which constants matter) from question-
    specific work, tags every existing item, and proposes new candidates.
    """

    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(DistillerSig)

    def forward(self, trajectory: str, context_map: str, question: str):
        return self.predict(trajectory=trajectory, context_map=context_map, question=question)


class Cartographer(dspy.Module):
    """Translates the Distiller's structured reflection into concrete edits
    against the context map.

    Owns *what is worth keeping* — selects which tagged items to drop, which
    candidates to add, and which existing items to rewrite. Token-budget
    enforcement is the Evictor's job.
    """

    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(CartographerSig)

    def forward(self, diagnosis, item_tags, cache_candidates, current_map, question,
                token_budget, current_tokens):
        return self.predict(
            diagnosis=diagnosis,
            item_tags=item_tags,
            cache_candidates=cache_candidates,
            current_map=current_map,
            question=question,
            token_budget=token_budget,
            current_tokens=current_tokens,
        )


# --------------------------------------------------------------------------- #
# PEEK
# --------------------------------------------------------------------------- #


@dataclass
class StepResult:
    diagnosis: str
    reasoning: str
    operations_applied: int
    map_text: str


class PEEK(dspy.Module):
    """Wraps a dspy.Module with a test-time-evolving context map.

    Prepends a `context_map: ContextMap` input field to every predictor
    inside the module, then delegates forward() to it. After each call the
    trajectory is distilled and the context map is updated.
    """

    def __init__(
        self,
        module: dspy.Module,
        token_budget: int = 1024,
        max_trajectory_tokens: int = 4096,
        freeze_after: int | None = None,
        question_field: str | None = None,
    ):
        """
        Args:
            module: Any dspy.Module (ReAct, RLM, Predict, …) to wrap.
            token_budget: Maximum tokens kept in the context map.
            max_trajectory_tokens: Maximum tokens from the trajectory fed to the Distiller.
            freeze_after: Stop updating the map after this many calls (None = always update).
            question_field: Name of the input field that carries the task description.
                If set, only that field is passed to the Distiller as the "question".
                If None, all input fields are serialized and truncated automatically —
                useful for simple signatures but lossy when inputs are large (e.g. RLM
                with document inputs). Set this explicitly whenever one field cleanly
                captures the user's intent.
        """
        super().__init__()

        module = copy.deepcopy(module)

        # Prepend context_map only to predictors that receive the module's own
        # input fields.
        top_sig = getattr(module, "signature", None)
        if top_sig is not None:
            module_inputs = set(top_sig.input_fields)
            module.signature = prepend_context_map(top_sig)
            for _, pred in module.named_predictors():
                if set(pred.signature.input_fields) & module_inputs:
                    pred.signature = prepend_context_map(pred.signature)
        else:
            for _, pred in module.named_predictors():
                pred.signature = prepend_context_map(pred.signature)

        self.agent = module
        self.distill = Distiller()
        self.cartograph = Cartographer()
        self.token_budget = token_budget
        self.max_trajectory_tokens = max_trajectory_tokens
        self.freeze_after = freeze_after
        self.question_field = question_field
        self.cmap = ContextMap()
        self.scores: dict[str, int] = {}
        self.last_step: StepResult | None = None
        self._calls = 0
        self._frozen = False

    @property
    def current_map_text(self) -> str:
        return self.cmap.render()

    def freeze(self) -> None:
        """Stop evolving the context map on subsequent forward() calls."""
        self._frozen = True

    def unfreeze(self) -> None:
        self._frozen = False

    def forward(self, **kwargs) -> dspy.Prediction:
        pred = self.agent(context_map=self.cmap, **kwargs)
        self._calls += 1
        if not self._frozen and (
            self.freeze_after is None or self._calls <= self.freeze_after
        ):
            self._update_cache(pred, inputs=kwargs)
        return pred

    def _update_cache(self, pred: dspy.Prediction, inputs: dict) -> None:
        if self.question_field is not None:
            question = str(inputs.get(self.question_field, ""))
        else:
            question = format_inputs(inputs)
        trajectory = truncate_trajectory(format_trajectory(pred), self.max_trajectory_tokens)
        distilled = self.distill(
            trajectory=trajectory,
            context_map=self.cmap,
            question=question,
        )

        known = self.cmap.ids()
        tags = {k: v for k, v in (distilled.item_tags or {}).items() if k in known}
        for bid, tag in tags.items():
            if tag == ItemTag.HELPFUL:
                self.scores[bid] = self.scores.get(bid, 0) + 1
            elif tag in (ItemTag.HARMFUL, ItemTag.STALE):
                self.scores[bid] = self.scores.get(bid, 0) - 1
            else:
                self.scores.setdefault(bid, 0)

        edits = self.cartograph(
            diagnosis=distilled.diagnosis,
            item_tags=tags,
            cache_candidates=list(distilled.cache_candidates or []),
            current_map=self.cmap,
            question=question,
            token_budget=self.token_budget,
            current_tokens=count_tokens(self.cmap.render()),
        )
        ops = list(edits.operations or [])

        if ops:
            self.cmap, new_ids = self.cmap.apply(ops)
            for nid in new_ids:
                self.scores[nid] = self.scores.get(nid, 0) + 1

        self.cmap = evict(self.cmap, self.scores, self.token_budget)

        live = self.cmap.ids()
        self.scores = {k: v for k, v in self.scores.items() if k in live}

        self.last_step = StepResult(
            diagnosis=distilled.diagnosis,
            reasoning=edits.reasoning,
            operations_applied=len(ops),
            map_text=self.cmap.render(),
        )
