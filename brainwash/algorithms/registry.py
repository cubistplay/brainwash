from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

from brainwash.algorithms.base import AlgorithmAdapter
from brainwash.algorithms.data_prep import DataPrepAdapter
from brainwash.algorithms.finetune import LoRASFTAdapter, QLoRASFTAdapter
from brainwash.algorithms.ledger import MemoryLedgerAdapter
from brainwash.algorithms.memory_edit import (
    EasyEditExportAdapter,
    RagContextPatchAdapter,
    SeracLiteMemoryEditAdapter,
)
from brainwash.algorithms.preference import (
    DPOExportAdapter,
    KTOExportAdapter,
    SimPOPreferenceAdapter,
)
from brainwash.schema import AlgorithmName


class AlgorithmRegistry(Mapping[AlgorithmName, AlgorithmAdapter]):
    """Named algorithm adapters with explicit registration semantics.

    The registry is intentionally mapping-compatible so callers that only need
    lookup can keep using familiar ``get`` and iteration operations. Mutation
    flows through :meth:`register` to avoid accidentally replacing an adapter.
    """

    def __init__(self, adapters: Iterable[AlgorithmAdapter] = ()) -> None:
        self._adapters: dict[AlgorithmName, AlgorithmAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    @classmethod
    def from_mapping(
        cls, adapters: Mapping[AlgorithmName, AlgorithmAdapter]
    ) -> "AlgorithmRegistry":
        """Adapt the legacy mapping injection API to an explicit registry."""
        registry = cls()
        for algorithm, adapter in adapters.items():
            if adapter.name is not algorithm:
                raise ValueError(
                    f"Adapter name does not match registry key: {algorithm.value}"
                )
            registry.register(adapter)
        return registry

    def register(self, adapter: AlgorithmAdapter, *, replace: bool = False) -> None:
        """Register one adapter, requiring explicit consent to replace one."""
        algorithm = adapter.name
        if algorithm in self._adapters and not replace:
            raise ValueError(f"Algorithm already registered: {algorithm.value}")
        self._adapters[algorithm] = adapter

    def require(self, algorithm: AlgorithmName) -> AlgorithmAdapter:
        """Return a registered adapter or report the unavailable algorithm."""
        adapter = self.get(algorithm)
        if adapter is None:
            raise ValueError(f"No adapter registered for {algorithm.value}")
        return adapter

    def __getitem__(self, algorithm: AlgorithmName) -> AlgorithmAdapter:
        return self._adapters[algorithm]

    def __iter__(self) -> Iterator[AlgorithmName]:
        return iter(self._adapters)

    def __len__(self) -> int:
        return len(self._adapters)


def default_registry() -> AlgorithmRegistry:
    return AlgorithmRegistry(
        [
            DataPrepAdapter(),
            SeracLiteMemoryEditAdapter(AlgorithmName.MEMORY_STORE),
            MemoryLedgerAdapter(),
            SeracLiteMemoryEditAdapter(),
            EasyEditExportAdapter(AlgorithmName.ROME_EASYEDIT),
            EasyEditExportAdapter(AlgorithmName.MEMIT_EASYEDIT),
            QLoRASFTAdapter(),
            LoRASFTAdapter(),
            SimPOPreferenceAdapter(),
            DPOExportAdapter(),
            KTOExportAdapter(),
            RagContextPatchAdapter(AlgorithmName.RAG_CONTEXT_PATCH),
        ]
    )
