# Module maps for VRAM management (offloading): which wrapper each layer type of a model gets.

VRAM_MANAGEMENT_MODULE_MAPS = {
    "ropedia_w0.models.wan_video_dit.WanModel": {
        "ropedia_w0.models.wan_video_dit.MLP": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_dit.DiTBlock": "ropedia_w0.core.vram.layers.AutoWrappedNonRecurseModule",
        "ropedia_w0.models.wan_video_dit.Head": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "torch.nn.Linear": "ropedia_w0.core.vram.layers.AutoWrappedLinear",
        "torch.nn.Conv3d": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "torch.nn.LayerNorm": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_dit.RMSNorm": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "torch.nn.Conv2d": "ropedia_w0.core.vram.layers.AutoWrappedModule",
    },
    "ropedia_w0.models.wan_video_text_encoder.WanTextEncoder": {
        "torch.nn.Linear": "ropedia_w0.core.vram.layers.AutoWrappedLinear",
        "torch.nn.Embedding": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_text_encoder.T5RelativeEmbedding": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_text_encoder.T5LayerNorm": "ropedia_w0.core.vram.layers.AutoWrappedModule",
    },
    "ropedia_w0.models.wan_video_vae.WanVideoVAE": {
        "torch.nn.Linear": "ropedia_w0.core.vram.layers.AutoWrappedLinear",
        "torch.nn.Conv2d": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_vae.RMS_norm": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_vae.CausalConv3d": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_vae.Upsample": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "torch.nn.SiLU": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "torch.nn.Dropout": "ropedia_w0.core.vram.layers.AutoWrappedModule",
    },
    "ropedia_w0.models.wan_video_vae.WanVideoVAE38": {
        "torch.nn.Linear": "ropedia_w0.core.vram.layers.AutoWrappedLinear",
        "torch.nn.Conv2d": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_vae.RMS_norm": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_vae.CausalConv3d": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "ropedia_w0.models.wan_video_vae.Upsample": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "torch.nn.SiLU": "ropedia_w0.core.vram.layers.AutoWrappedModule",
        "torch.nn.Dropout": "ropedia_w0.core.vram.layers.AutoWrappedModule",
    },
}

# Per-model overrides that depend on installed library versions (none for the Wan2.2 models).
VERSION_CHECKER_MAPS = {}
