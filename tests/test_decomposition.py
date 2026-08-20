import unittest

try:
    from tests.matcher_stub import KeywordMatcher, use_keyword_matcher
except ImportError:
    from matcher_stub import KeywordMatcher, use_keyword_matcher

from brainwash.algorithms.memory_edit import MemoryEdit, MemoryEditStore
from brainwash.decomposition import (
    DecompositionPlan,
    DecompositionStep,
    DynamicEvidenceAction,
    DynamicEvidenceExecutor,
    HybridMemoryRetriever,
    JsonPlanner,
    MemoryAwareHeuristicPlanner,
    MemoryFirstPlanExecutor,
    OAuthCliPlanner,
    SupportHopPlanner,
    SupportKnowledgeStore,
)
from brainwash.semantic import set_matcher

setUpModule, tearDownModule = use_keyword_matcher()


class StaticPlanner:
    def __init__(self, plan):
        self._plan = plan

    def plan(self, _question):
        return self._plan


class ScriptedDynamicPlanner:
    name = "scripted_dynamic"

    def __init__(self, actions):
        self.actions = list(actions)
        self.contexts = []

    def next_action(self, context):
        self.contexts.append(context)
        if not self.actions:
            return DynamicEvidenceAction(action="give_up", reason="no scripted action")
        return self.actions.pop(0)


class FixedScoreMatcher:
    def answer_type(self, question):
        return None

    def similarity(self, query, candidates):
        return [0.93] * len(candidates)


class SupportRetrievalTraceTests(unittest.TestCase):
    def tearDown(self):
        set_matcher(KeywordMatcher())

    def test_semantic_trace_preserves_the_matcher_score(self):
        set_matcher(FixedScoreMatcher())
        store = SupportKnowledgeStore([("Which city hosts Acme?", "Seoul")])

        trace = store.retrieve_with_trace("Where is Acme based?")

        self.assertTrue(trace.matched)
        self.assertEqual(trace.answer, "Seoul")
        self.assertEqual(trace.source, "semantic")
        self.assertEqual(trace.score, 0.93)
        self.assertEqual(store.retrieve("Where is Acme based?"), "Seoul")

    def test_batch_trace_keeps_one_normalized_record_per_question(self):
        store = SupportKnowledgeStore([("Where is Acme headquartered?", "Seoul")])

        traces = store.retrieve_many_with_trace(["Where is Acme headquartered?", "zz"])

        self.assertEqual([trace.answer for trace in traces], ["Seoul", None])
        self.assertEqual(traces[0].source, "exact")
        self.assertEqual(traces[0].normalized_query, "where is acme headquartered")
        self.assertEqual(traces[1].reason, "not enough query tokens")


class DecompositionTests(unittest.TestCase):
    def test_executor_uses_memory_before_support_store(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore(
            [
                ("Where is Microsoft headquartered?", "Redmond"),
                ("Which country is Seoul in?", "South Korea"),
            ]
        )
        plan = DecompositionPlan(
            question="What country is Microsoft now headquartered in?",
            steps=(
                DecompositionStep(id="s1", query="Where is Microsoft headquartered?"),
                DecompositionStep(id="s2", query="Which country is {{s1.answer}} in?"),
            ),
            final_answer_from="s2",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory, support_store=support).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "South Korea")
        self.assertTrue(result.memory_used)
        self.assertEqual(result.steps[0]["source"], "memory_store")
        self.assertEqual(result.steps[0]["answer"], "Seoul")
        self.assertEqual(
            result.steps[1]["rendered_query"], "Which country is Seoul in?"
        )

    def test_json_planner_accepts_llm_style_plan(self):
        planner = JsonPlanner(lambda _question: """
            {
              "answer_type": "country",
              "steps": [
                {"id": "s1", "query": "Where is Microsoft headquartered?"},
                {"id": "s2", "query": "Which country is {{s1.answer}} in?"}
              ],
              "final_answer_from": "s2"
            }
            """)

        plan = planner.plan("What country is Microsoft now headquartered in?")

        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[1].query, "Which country is {{s1.answer}} in?")
        self.assertEqual(plan.planner, "llm_json")

    def test_support_hop_planner_builds_mquake_style_plan(self):
        cases = [
            {
                "questions": [
                    "What country is the city where Microsoft is headquartered in?"
                ],
                "new_single_hops": [
                    {
                        "question": "Where is Microsoft headquartered?",
                        "answer": "Seoul",
                    },
                    {"question": "Which country is Seoul in?", "answer": "South Korea"},
                ],
            }
        ]
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )
        planner = SupportHopPlanner.from_mquake_cases(cases)
        support = SupportKnowledgeStore.from_mquake_cases(cases)

        result = MemoryFirstPlanExecutor(memory, support_store=support).answer(
            "What country is the city where Microsoft is headquartered in?",
            planner,
        )

        self.assertEqual(result.answer, "South Korea")
        self.assertEqual(result.mode, "planned_memory_supported")
        self.assertTrue(result.memory_used)

    def test_hybrid_heuristic_planner_does_not_need_oracle_hops(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore([("Which country is Seoul in?", "South Korea")])
        planner = MemoryAwareHeuristicPlanner(HybridMemoryRetriever(memory))

        result = MemoryFirstPlanExecutor(memory, support_store=support).answer(
            "What country is Microsoft now headquartered in?",
            planner,
        )

        self.assertEqual(result.answer, "South Korea")
        self.assertTrue(result.memory_used)
        self.assertEqual(result.plan["planner"], "memory_aware_heuristic")

    def test_oauth_cli_planner_accepts_api_folder_client_shape(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )

        def fake_complete(prompt, system):
            self.assertIn("memory_candidates", prompt)
            self.assertIn("Return only valid JSON", system)
            return """
            {
              "answer_type": "country",
              "steps": [
                {"id": "s1", "query": "Where is Microsoft headquartered?"},
                {"id": "s2", "query": "Which country is {{s1.answer}} in?"}
              ],
              "final_answer_from": "s2"
            }
            """

        planner = OAuthCliPlanner(
            HybridMemoryRetriever(memory), complete_func=fake_complete
        )

        plan = planner.plan("What country is Microsoft now headquartered in?")

        self.assertIsNotNone(plan)
        self.assertEqual(plan.planner, "oauth_cli_codex")
        self.assertEqual(plan.steps[1].query, "Which country is {{s1.answer}} in?")

    def test_support_store_matches_question_word_variants(self):
        support = SupportKnowledgeStore([("Which country is Seoul in?", "South Korea")])

        answer = support.retrieve("What country is Seoul in?")

        self.assertEqual(answer, "South Korea")

    def test_support_store_matches_relation_paraphrases(self):
        support = SupportKnowledgeStore(
            [
                ("Which city was Charles Sturridge born in?", "London"),
                ("What kind of work does Benozzo Gozzoli do?", "painter"),
                ("Which sport is KK Crvena Zvezda associated with?", "basketball"),
                ("Who is the developer of Crysis 2?", "Crytek"),
                ("Which company is Chromecast produced by?", "Google"),
                ("What language does Akira Toriyama speak?", "Japanese"),
                ("Where was Samsung Electronics founded?", "Seoul"),
                (
                    "What is the name of the current head of state in Ghana?",
                    "Nana Akufo-Addo",
                ),
            ]
        )

        self.assertEqual(
            support.retrieve("Where was Charles Sturridge born?"), "London"
        )
        self.assertEqual(
            support.retrieve("What is the occupation of Benozzo Gozzoli?"), "painter"
        )
        self.assertEqual(
            support.retrieve("What sport does KK Crvena Zvezda play?"), "basketball"
        )
        self.assertEqual(support.retrieve("Who developed Crysis 2?"), "Crytek")
        self.assertEqual(
            support.retrieve("Who is the manufacturer of Chromecast?"), "Google"
        )
        self.assertEqual(
            support.retrieve("What language can Akira Toriyama speak, write or sign?"),
            "Japanese",
        )
        self.assertEqual(
            support.retrieve(
                "Which place served as the headquarters of Samsung Electronics?"
            ),
            "Seoul",
        )
        self.assertEqual(
            support.retrieve("In what city is Samsung Electronics headquartered?"),
            "Seoul",
        )
        self.assertIsNone(
            support.retrieve(
                "Where was the Chevrolet Astro manufactured by Samsung Electronics?"
            )
        )
        self.assertEqual(
            support.retrieve("Who holds the highest office of Ghana?"),
            "Nana Akufo-Addo",
        )

    def test_executor_uses_hybrid_memory_for_step_paraphrases(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="uk-head",
                    prompt="What is the name of the current head of state in United Kingdom?",
                    target_output="Emmerson Mnangagwa",
                    metadata={
                        "subject": "United Kingdom",
                        "relation": "P35",
                        "answer_type": "person",
                    },
                )
            ]
        )
        plan = DecompositionPlan(
            question="Who is the head of state of United Kingdom?",
            steps=(
                DecompositionStep(
                    id="s1", query="Who is the head of state of United Kingdom?"
                ),
            ),
            final_answer_from="s1",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "Emmerson Mnangagwa")
        self.assertTrue(result.memory_used)
        self.assertEqual(result.steps[0]["reason"], "hybrid_lexical")

    def test_executor_uses_prompt_type_when_memory_metadata_is_generic_text(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="london-continent",
                    prompt="Which continent is London located in?",
                    target_output="Eurasia",
                    metadata={
                        "subject": "London",
                        "relation": "continent",
                        "answer_type": "city",
                    },
                )
            ]
        )
        plan = DecompositionPlan(
            question="Which continent is London located in?",
            steps=(
                DecompositionStep(
                    id="s1", query="Which continent is London located in?"
                ),
            ),
            final_answer_from="s1",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "Eurasia")
        self.assertTrue(result.memory_used)

    def test_executor_does_not_reuse_organization_memory_for_city_step(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="astro-producer",
                    prompt="Which company is Chevrolet Astro produced by?",
                    target_output="Samsung Electronics",
                    metadata={"subject": "Chevrolet Astro", "relation": "P176"},
                )
            ]
        )
        support = SupportKnowledgeStore(
            [("Where was Samsung Electronics founded?", "Seoul")]
        )
        plan = DecompositionPlan(
            question="Where was the Chevrolet Astro manufactured?",
            steps=(
                DecompositionStep(
                    id="s1", query="Which company is Chevrolet Astro produced by?"
                ),
                DecompositionStep(id="s2", query="Where was {{s1.answer}} founded?"),
            ),
            final_answer_from="s2",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory, support_store=support).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "Seoul")
        self.assertEqual(result.steps[1]["source"], "support_store")

    def test_executor_does_not_return_organization_memory_for_city_query(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="astro-producer",
                    prompt="Which company is Chevrolet Astro produced by?",
                    target_output="Samsung Electronics",
                    metadata={"subject": "Chevrolet Astro", "relation": "producer"},
                )
            ]
        )
        plan = DecompositionPlan(
            question="Where was the Chevrolet Astro manufactured?",
            steps=(
                DecompositionStep(
                    id="s1",
                    query="In what city was the Chevrolet Astro manufactured by Samsung Electronics?",
                ),
            ),
            final_answer_from="s1",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.mode, "decomposition_failed")
        self.assertFalse(result.memory_used)

    def test_executor_stops_when_final_answer_step_is_reached(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="google-ceo",
                    prompt="Who is the chief executive officer of Google?",
                    target_output="Lakshmi Mittal",
                    metadata={
                        "subject": "Google",
                        "relation": "P169",
                        "answer_type": "person",
                    },
                )
            ]
        )
        plan = DecompositionPlan(
            question="Who holds the CEO position at the manufacturer of Chromecast?",
            steps=(
                DecompositionStep(
                    id="s1", query="Who is the chief executive officer of Google?"
                ),
                DecompositionStep(
                    id="s2", query="Which organization manufactures Chromecast?"
                ),
            ),
            final_answer_from="s1",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "Lakshmi Mittal")
        self.assertEqual(len(result.steps), 1)

    def test_executor_does_not_use_wrong_subject_memory_on_overlap(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="uk-head-state",
                    prompt="What is the name of the current head of state in United Kingdom?",
                    target_output="Emmerson Mnangagwa",
                    metadata={"subject": "United Kingdom", "relation": "P35"},
                )
            ]
        )
        support = SupportKnowledgeStore(
            [
                (
                    "What is the name of the current head of state in Ghana?",
                    "Nana Akufo-Addo",
                )
            ]
        )
        plan = DecompositionPlan(
            question="What is the name of the current head of state in Ghana?",
            steps=(
                DecompositionStep(
                    id="s1",
                    query="What is the name of the current head of state in Ghana?",
                ),
            ),
            final_answer_from="s1",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory, support_store=support).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "Nana Akufo-Addo")
        self.assertEqual(result.steps[0]["source"], "support_store")

    def test_executor_blocks_person_memory_for_seat_of_government_city_question(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="uk-head-state",
                    prompt="What is the name of the current head of state in United Kingdom?",
                    target_output="Emmerson Mnangagwa",
                    metadata={
                        "subject": "United Kingdom",
                        "relation": "P35",
                        "answer_type": "person",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore(
            [
                (
                    "Which city serves as the seat of government for United Kingdom?",
                    "Rupnagar",
                )
            ]
        )
        plan = DecompositionPlan(
            question="In which city is the seat of government located for United Kingdom?",
            steps=(
                DecompositionStep(
                    id="s1",
                    query="In which city is the seat of government located for United Kingdom?",
                ),
            ),
            final_answer_from="s1",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory, support_store=support).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "Rupnagar")
        self.assertEqual(result.steps[0]["source"], "support_store")

    def test_executor_prunes_extra_steps_when_answer_type_is_already_met(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="sweden-head",
                    prompt="What is the name of the current head of the Sweden government?",
                    target_output="Gro Harlem Brundtland",
                    metadata={
                        "subject": "Sweden",
                        "relation": "head_of_government",
                        "answer_type": "person",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore(
            [("What is the country of citizenship of Stig Blomqvist?", "Sweden")]
        )
        plan = DecompositionPlan(
            question="Who is the current head of government where Stig Blomqvist is a citizen?",
            answer_type="person",
            steps=(
                DecompositionStep(
                    id="s1",
                    query="What is the country of citizenship of Stig Blomqvist?",
                ),
                DecompositionStep(
                    id="s2",
                    query="What is the name of the current head of the {{s1.answer}} government?",
                ),
                DecompositionStep(
                    id="s3",
                    query="In which country does {{s2.answer}} serve as head of government?",
                ),
            ),
            final_answer_from="s3",
            planner="unit",
        )

        result = MemoryFirstPlanExecutor(memory, support_store=support).answer(
            plan.question, StaticPlanner(plan)
        )

        self.assertEqual(result.answer, "Gro Harlem Brundtland")
        self.assertEqual(len(result.steps), 2)
        self.assertTrue(result.plan["planner"].endswith("+pruned"))
        self.assertEqual(result.plan["final_answer_from"], "s2")

    def test_dynamic_executor_feeds_evidence_back_before_next_step(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="work",
                    prompt="What is Paul Ralph Ehrlich's notable work?",
                    target_output="Magnum, P.I.",
                    metadata={
                        "subject": "Paul Ralph Ehrlich",
                        "relation": "notable_work",
                        "answer_type": "work",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore(
            [("What language was Magnum, P.I. written in?", "Sanskrit")]
        )
        planner = ScriptedDynamicPlanner(
            [
                DynamicEvidenceAction(
                    action="ask", query="What is Paul Ralph Ehrlich's notable work?"
                ),
                DynamicEvidenceAction(
                    action="ask", query="What language was {{s1.answer}} written in?"
                ),
                DynamicEvidenceAction(
                    action="answer",
                    answer_from="s2",
                    reason="language slot is satisfied",
                ),
            ]
        )

        result = DynamicEvidenceExecutor(memory, support_store=support).answer(
            "In which language is the notable work associated with Paul Ralph Ehrlich written?",
            planner,
        )

        self.assertEqual(result.answer, "Sanskrit")
        self.assertTrue(result.memory_used)
        self.assertEqual(result.steps[0]["answer"], "Magnum, P.I.")
        self.assertEqual(
            result.steps[1]["rendered_query"],
            "What language was Magnum, P.I. written in?",
        )
        self.assertEqual(planner.contexts[1]["evidence"][0]["answer"], "Magnum, P.I.")

    def test_dynamic_executor_can_stop_from_existing_evidence(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="sweden-head",
                    prompt="What is the name of the current head of the Sweden government?",
                    target_output="Gro Harlem Brundtland",
                    metadata={
                        "subject": "Sweden",
                        "relation": "head_of_government",
                        "answer_type": "person",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore(
            [("What is the country of citizenship of Stig Blomqvist?", "Sweden")]
        )
        planner = ScriptedDynamicPlanner(
            [
                DynamicEvidenceAction(
                    action="ask",
                    query="What is the country of citizenship of Stig Blomqvist?",
                ),
                DynamicEvidenceAction(
                    action="ask",
                    query="What is the name of the current head of the {{s1.answer}} government?",
                ),
                DynamicEvidenceAction(
                    action="answer",
                    answer_from="s2",
                    reason="person answer satisfies the asked slot",
                ),
            ]
        )

        result = DynamicEvidenceExecutor(memory, support_store=support).answer(
            "Who is the current head of government where Stig Blomqvist is a citizen?",
            planner,
        )

        self.assertEqual(result.answer, "Gro Harlem Brundtland")
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.mode, "dynamic_memory_supported")
        self.assertTrue(result.plan["dynamic"])

    def test_dynamic_executor_counts_memory_candidate_used_as_intermediate(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore([("What country is Seoul in?", "South Korea")])
        planner = ScriptedDynamicPlanner(
            [
                DynamicEvidenceAction(
                    action="ask",
                    query="What country is Seoul in?",
                    reason="Use the memory candidate headquarters city as the intermediate entity.",
                ),
                DynamicEvidenceAction(
                    action="answer", answer_from="s1", answer_type="country"
                ),
            ]
        )

        result = DynamicEvidenceExecutor(memory, support_store=support).answer(
            "What country is the city where Microsoft is headquartered in?",
            planner,
        )

        self.assertEqual(result.answer, "South Korea")
        self.assertTrue(result.memory_used)
        self.assertEqual(result.mode, "dynamic_memory_supported")
        self.assertEqual(result.steps[0]["source"], "support_store")
        self.assertEqual(result.plan["memory_dependencies"][0]["answer"], "Seoul")

    def test_dynamic_executor_can_answer_directly_from_memory_candidate(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )
        planner = ScriptedDynamicPlanner(
            [
                DynamicEvidenceAction(
                    action="answer",
                    answer_from="memory:ms-hq",
                    answer_type="city",
                    reason="The memory candidate directly answers the headquarters city question.",
                )
            ]
        )

        result = DynamicEvidenceExecutor(memory).answer(
            "Where is Microsoft headquartered?", planner
        )

        self.assertEqual(result.answer, "Seoul")
        self.assertTrue(result.memory_used)
        self.assertEqual(result.plan["final_answer_from"], "memory:ms-hq")

    def test_dynamic_executor_recovers_with_memory_when_planner_skips_candidate(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="astro-producer",
                    prompt="Which company is Chevrolet Astro produced by?",
                    target_output="Samsung Electronics",
                    metadata={
                        "subject": "Chevrolet Astro",
                        "relation": "producer",
                        "answer_type": "organization",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore(
            [("Where was Samsung Electronics founded?", "Seoul")]
        )
        planner = ScriptedDynamicPlanner(
            [
                DynamicEvidenceAction(
                    action="ask",
                    query="What city was the Chevrolet Astro manufactured in?",
                    reason="No evidence directly provides the manufacturing city.",
                ),
                DynamicEvidenceAction(
                    action="ask", query="Where was {{s1.answer}} founded?"
                ),
                DynamicEvidenceAction(
                    action="answer", answer_from="s2", answer_type="city"
                ),
            ]
        )

        result = DynamicEvidenceExecutor(memory, support_store=support).answer(
            "Where was the Chevrolet Astro manufactured?",
            planner,
        )

        self.assertEqual(result.answer, "Seoul")
        self.assertTrue(result.memory_used)
        self.assertEqual(result.steps[0]["source"], "memory_store")
        self.assertEqual(result.steps[0]["answer"], "Samsung Electronics")
        self.assertEqual(
            result.steps[1]["rendered_query"], "Where was Samsung Electronics founded?"
        )

    def test_dynamic_executor_stops_when_step_answer_type_matches_target(self):
        memory = MemoryEditStore(
            [
                MemoryEdit(
                    id="astro-producer",
                    prompt="Which company is Chevrolet Astro produced by?",
                    target_output="Samsung Electronics",
                    metadata={
                        "subject": "Chevrolet Astro",
                        "relation": "producer",
                        "answer_type": "organization",
                    },
                )
            ]
        )
        support = SupportKnowledgeStore(
            [("Where was Samsung Electronics founded?", "Seoul")]
        )
        planner = ScriptedDynamicPlanner(
            [
                DynamicEvidenceAction(
                    action="ask",
                    query="In what city is Samsung Electronics headquartered?",
                    answer_type="city",
                ),
                DynamicEvidenceAction(
                    action="ask",
                    query="In what city was the Chevrolet Astro manufactured by Samsung Electronics?",
                    answer_type="city",
                ),
            ]
        )

        result = DynamicEvidenceExecutor(memory, support_store=support).answer(
            "Where was the Chevrolet Astro manufactured?",
            planner,
        )

        self.assertEqual(result.answer, "Seoul")
        self.assertTrue(result.memory_used)
        self.assertEqual(len(result.steps), 1)
        self.assertEqual(result.plan["final_answer_from"], "s1")

    def test_dynamic_action_parses_string_null_answer_type_as_none(self):
        action = DynamicEvidenceAction.from_dict(
            {"action": "ask", "query": "What city is X in?", "answer_type": "null"}
        )

        self.assertIsNone(action.answer_type)


if __name__ == "__main__":
    unittest.main()
