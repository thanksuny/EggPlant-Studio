__all__ = ['DocumentChunker', 'ingest']


def __getattr__(name):
    if name == 'DocumentChunker':
        from .chunker import DocumentChunker
        return DocumentChunker
    if name == 'ingest':
        from .pipeline import ingest
        return ingest
    raise AttributeError(name)
