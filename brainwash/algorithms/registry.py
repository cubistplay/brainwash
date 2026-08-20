from __future__ import annotations

from brainwash.algorithms.data_prep import DataPrepAdapter
from brainwash.algorithms.finetune import LoRASFTAdapter, QLoRASFTAdapter
from brainwash.algorithms.ledger import MemoryLedgerAdapter
from brainwash.algorithms.memory_edit import EasyEditExportAdapter, RagContextPatchAdapter, SeracLiteMemoryEditAdapter
from brainwash.algorithms.preference import DPOExportAdapter, KTOExportAdapter, SimPOPreferenceAdapter
from brainwash.schema import AlgorithmName


def default_registry() -> dict[AlgorithmName, object]:
    return {
        AlgorithmName.DATA_PREP: DataPrepAdapter(),
        AlgorithmName.MEMORY_STORE: SeracLiteMemoryEditAdapter(AlgorithmName.MEMORY_STORE),
        AlgorithmName.MEMORY_LEDGER: MemoryLedgerAdapter(),
        AlgorithmName.SERAC_LITE_MEMORY_EDIT: SeracLiteMemoryEditAdapter(),
        AlgorithmName.ROME_EASYEDIT: EasyEditExportAdapter(AlgorithmName.ROME_EASYEDIT),
        AlgorithmName.MEMIT_EASYEDIT: EasyEditExportAdapter(AlgorithmName.MEMIT_EASYEDIT),
        AlgorithmName.QLORA_SFT: QLoRASFTAdapter(),
        AlgorithmName.LORA_SFT: LoRASFTAdapter(),
        AlgorithmName.SIMPO: SimPOPreferenceAdapter(),
        AlgorithmName.DPO: DPOExportAdapter(),
        AlgorithmName.KTO: KTOExportAdapter(),
        AlgorithmName.RAG_CONTEXT_PATCH: RagContextPatchAdapter(),
    }
