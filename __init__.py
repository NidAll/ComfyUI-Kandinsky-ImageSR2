from comfy_api.latest import ComfyExtension
from .kandinsky_sr2.nodes import (
    KandinskyImageSR2Loader,
    KandinskyImageSR2Upscale,
    KandinskyImageSR2VideoUpscale,
)
from .kandinsky_sr2.nodes_masked_dual import KandinskyImageSR2MaskedDualUpscale


class KandinskyImageSR2Extension(ComfyExtension):
    async def get_node_list(self):
        return [
            KandinskyImageSR2Loader,
            KandinskyImageSR2Upscale,
            KandinskyImageSR2MaskedDualUpscale,
            KandinskyImageSR2VideoUpscale,
        ]


async def comfy_entrypoint():
    return KandinskyImageSR2Extension()
