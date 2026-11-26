from comfy_api.latest import ComfyExtension
from .kandinsky_sr2.nodes import KandinskyImageSR2Loader, KandinskyImageSR2Upscale


class KandinskyImageSR2Extension(ComfyExtension):
    async def get_node_list(self):
        return [KandinskyImageSR2Loader, KandinskyImageSR2Upscale]


async def comfy_entrypoint():
    return KandinskyImageSR2Extension()
