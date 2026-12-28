import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.data import BinaryPretrainDataset
from runtime.ingest.pdf import ScannedPdfError, iter_pdf_blocks
from runtime.ingest.pipeline import ingest
from runtime.tokenizer import MiniMindTokenizer


def make_pdf(path, content=None, image=False, flate=False):
    if content is None:
        content = b'BT (pixels) Tj ET'
    stream = zlib.compress(content) if flate else content
    subtype = b'/Subtype /Image ' if image else b''
    filter_value = b'/Filter /FlateDecode ' if flate else b''
    data = b'%PDF-1.4\n1 0 obj\n<< /Length ' + str(len(stream)).encode() + b' ' + subtype + filter_value + b'>>\nstream\n' + stream + b'\nendstream\nendobj\n%%EOF'
    path.write_bytes(data)


def main():
    work = ROOT / '.work' / 'pdf-ingestion-test'
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    plain = work / 'plain.pdf'
    make_pdf(plain, b'BT (Hello PDF) Tj <FEFF4E2D6587> Tj ET')
    text = '\n'.join(iter_pdf_blocks(plain))
    assert 'Hello PDF' in text and '中文' in text, text
    compressed = work / 'compressed.pdf'
    make_pdf(compressed, b'BT (Compressed text layer) Tj ET', flate=True)
    assert 'Compressed text layer' in '\n'.join(iter_pdf_blocks(compressed))
    scanned = work / 'scanned.pdf'
    make_pdf(scanned, image=True)
    try:
        list(iter_pdf_blocks(scanned))
        raise AssertionError('Scanned PDF was accepted')
    except ScannedPdfError:
        pass
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    summary = ingest(work, tokenizer, work / 'shard')
    assert summary['processed'] == 2 and len(summary['errors']) == 1, summary
    dataset = BinaryPretrainDataset(work / 'shard')
    assert len(dataset) > 0
    dataset.close()
    print({'status': 'ok', 'text_pdfs': 2, 'scanned_rejected': True, 'records': summary['records']['train']})


if __name__ == '__main__':
    main()
