"""Serialization adapters for ReconstructionResult (ADR-0003).

All on-disk formats live here so the domain types stay unaware of storage details.
"""

from recon3d.export.metadata import write_metadata
from recon3d.export.npz import export_to_arrays, write_npz
from recon3d.export.ply import PlyCloud, read_ply, write_ply

__all__ = [
    "PlyCloud",
    "export_to_arrays",
    "read_ply",
    "write_metadata",
    "write_npz",
    "write_ply",
]
