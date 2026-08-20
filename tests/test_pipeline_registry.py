import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from brainwash.algorithms.registry import AlgorithmRegistry, default_registry
from brainwash.pipeline import BrainwashPipeline
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionScale, ControlMode


class StaticRouter:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def route(self, requests):
        self.calls.append(requests)
        return self.plan


class StubAdapter:
    def __init__(self, name):
        self.name = name

    def prepare(self, requests, output_dir, plan, base_model=None):
        raise AssertionError("prepare should not run in this test")


class AlgorithmRegistryTests(unittest.TestCase):
    def test_registry_registers_and_requires_named_adapter(self):
        adapter = StubAdapter(AlgorithmName.DATA_PREP)
        registry = AlgorithmRegistry([adapter])

        self.assertIs(registry.require(AlgorithmName.DATA_PREP), adapter)
        self.assertIsNone(registry.get(AlgorithmName.SIMPO))
        self.assertEqual(list(registry), [AlgorithmName.DATA_PREP])

    def test_registry_rejects_duplicate_algorithm_without_replacement(self):
        registry = AlgorithmRegistry([StubAdapter(AlgorithmName.DATA_PREP)])

        with self.assertRaisesRegex(ValueError, "already registered: data_prep"):
            registry.register(StubAdapter(AlgorithmName.DATA_PREP))

    def test_registry_can_explicitly_replace_an_adapter(self):
        original = StubAdapter(AlgorithmName.DATA_PREP)
        replacement = StubAdapter(AlgorithmName.DATA_PREP)
        registry = AlgorithmRegistry([original])

        registry.register(replacement, replace=True)

        self.assertIs(registry.require(AlgorithmName.DATA_PREP), replacement)

    def test_default_registry_preserves_rag_adapter_identity(self):
        adapter = default_registry().require(AlgorithmName.RAG_CONTEXT_PATCH)

        self.assertEqual(adapter.name, AlgorithmName.RAG_CONTEXT_PATCH)


class PipelineRegistryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.routed = AlgorithmPlan(
            algorithm=AlgorithmName.MEMORY_STORE,
            reason="router decision",
            confidence=0.8,
            batch_size=4,
            requires_training=False,
            requires_model_weights=False,
            scale=CorrectionScale.MIDDLE,
            control_mode=ControlMode.STRICT_MEMORY_WINS,
            requires_verifier=True,
            display_name="Memory store",
            training_objective="preserve facts",
            implementation="memory adapter",
            fallback=AlgorithmName.SIMPO,
            candidates=[AlgorithmName.MEMORY_STORE, AlgorithmName.SIMPO],
            warnings=["needs verifier"],
            promotion_rule="verify before promotion",
            stats={"fact_count": 4},
        )

    def test_override_replaces_only_algorithm_and_reason(self):
        router = StaticRouter(self.routed)
        pipeline = BrainwashPipeline(router=router, registry=AlgorithmRegistry())

        overridden = pipeline.plan([], algorithm=AlgorithmName.DPO)

        self.assertEqual(overridden.algorithm, AlgorithmName.DPO)
        self.assertIn("memory_store", overridden.reason)
        self.assertEqual(
            overridden,
            replace(
                self.routed,
                algorithm=AlgorithmName.DPO,
                reason="User-selected override. Router suggestion was memory_store: router decision",
            ),
        )

    def test_empty_injected_registry_fails_before_creating_output_directory(self):
        pipeline = BrainwashPipeline(
            router=StaticRouter(self.routed), registry=AlgorithmRegistry()
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "new-output"

            with self.assertRaisesRegex(
                ValueError, "No adapter registered for memory_store"
            ):
                pipeline.prepare([], target)

            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
