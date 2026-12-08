"""Source domain contracts."""

from .entities import (
    FILESYSTEM_BACKED_KINDS,
    Acquisition,
    ConnectorKind,
    FolderSourceConfig,
    GitSourceConfig,
    ScanResult,
    Source,
    SourceConfig,
    SourceCursor,
    SourceFingerprint,
    SourceItem,
    SourceSyncState,
    SourceValidationError,
    UploadSourceConfig,
    WebsiteSourceConfig,
    is_rooted_path,
)
from .identity import is_upload_source, source_id_from_key, upload_source_id
from .roots import (
    SourceRootError,
    assert_within_allowed_roots,
    normalize_allowed_roots,
    resolve_within_allowed_roots,
)

__all__ = [
    "FILESYSTEM_BACKED_KINDS",
    "Acquisition",
    "ConnectorKind",
    "FolderSourceConfig",
    "GitSourceConfig",
    "ScanResult",
    "Source",
    "SourceConfig",
    "SourceCursor",
    "SourceFingerprint",
    "SourceItem",
    "SourceRootError",
    "SourceSyncState",
    "SourceValidationError",
    "UploadSourceConfig",
    "WebsiteSourceConfig",
    "assert_within_allowed_roots",
    "is_rooted_path",
    "is_upload_source",
    "normalize_allowed_roots",
    "resolve_within_allowed_roots",
    "source_id_from_key",
    "upload_source_id",
]
