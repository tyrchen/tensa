"""Zero-PyTorch Python SDK for Tensa's 7-primitive Trainer API & single-GPU training control plane."""

from .client import TensaClient, TensaError, TrainerSession

__all__ = ["TensaClient", "TensaError", "TrainerSession"]
