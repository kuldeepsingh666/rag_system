"""Errors that callers can act on. The API turns each one into a clear response."""


class RagError(Exception):
    status = 500
    code = "internal_error"


class UnreadableDocument(RagError):
    status = 422
    code = "unreadable_document"


class UnsupportedFileType(RagError):
    status = 415
    code = "unsupported_file_type"


class Busy(RagError):
    status = 503
    code = "busy"


class DocumentNotFound(RagError):
    status = 404
    code = "document_not_found"


class ModelUnavailable(RagError):
    status = 503
    code = "model_unavailable"


class KeyRefused(ModelUnavailable):
    code = "key_refused"


class UnknownModel(RagError):
    status = 422
    code = "unknown_model"


class NotConfigured(RagError):
    code = "not_configured"


class EmbeddingMismatch(RagError):
    code = "embedding_mismatch"
