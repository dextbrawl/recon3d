"""Serialization adapters for ReconstructionResult (ADR-0003).

All on-disk formats live here so the domain types stay unaware of storage details.
"""

from recon3d.export.ply import PlyCloud, read_ply, write_ply

__all__ = ["PlyCloud", "read_ply", "write_ply"]
