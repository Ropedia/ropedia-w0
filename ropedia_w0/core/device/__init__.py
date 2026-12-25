import torch


def get_device_type() -> str:
    """Default device: "cuda" when available, else "cpu"."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_device_type(device):
    if isinstance(device, str):
        return "cuda" if device.startswith("cuda") else "cpu"
    elif isinstance(device, torch.device):
        return device.type
