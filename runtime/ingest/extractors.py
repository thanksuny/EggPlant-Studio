import codecs
import csv
import io
import re
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree

TEXT_EXTENSIONS = {'.txt', '.md'}
MAX_BLOCK_CHARS = 16384
READ_CHARS = 8192


def detect_encoding(path):
    with open(path, 'rb') as handle:
        sample = handle.read(65536)
    if sample.startswith((b'\xff\xfe', b'\xfe\xff')):
        raise ValueError('UTF-16 documents are not supported; convert the file to UTF-8 or GBK')
    if sample.startswith(b'\xef\xbb\xbf'):
        return 'utf-8-sig'
    for encoding in ('utf-8', 'gb18030'):
        try:
            decoder = codecs.getincrementaldecoder(encoding)(errors='strict')
            decoder.decode(sample, final=False)
            return encoding
        except UnicodeDecodeError:
            pass
    raise ValueError('Unable to detect UTF-8 or GBK encoding')


def clean_text(text):
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n'))
    text = ''.join(character for character in text if character in '\n\t' or ord(character) >= 32)
    lines = [line.rstrip() for line in text.split('\n')]
    return '\n'.join(lines).strip()


def iter_text_blocks(path, encoding=None):
    encoding = encoding or detect_encoding(path)
    with open(path, 'rb') as raw:
        stream = io.TextIOWrapper(raw, encoding=encoding, errors='strict', newline=None)
        buffer = ''
        while True:
            chunk = stream.read(READ_CHARS)
            if not chunk:
                break
            buffer += chunk
            while True:
                match = re.search(r'\n[ \t]*\n', buffer)
                if not match:
                    break
                block = clean_text(buffer[:match.start()])
                if block:
                    yield block
                buffer = buffer[match.end():]
            while len(buffer) > MAX_BLOCK_CHARS:
                cut = buffer.rfind('\n', 0, READ_CHARS)
                if cut < READ_CHARS // 2:
                    cut = READ_CHARS
                block = clean_text(buffer[:cut])
                if block:
                    yield block
                buffer = buffer[cut:].lstrip('\n')
        block = clean_text(buffer)
        if block:
            yield block


def iter_csv_blocks(path, encoding=None, columns=None):
    encoding = encoding or detect_encoding(path)
    csv.field_size_limit(1024 * 1024)
    with open(path, 'rb') as raw:
        stream = io.TextIOWrapper(raw, encoding=encoding, errors='strict', newline='')
        sample = stream.read(4096)
        stream.seek(0)
        try:
            has_header = csv.Sniffer().has_header(sample)
        except csv.Error:
            has_header = False
        reader = csv.reader(stream)
        headers = next(reader, None) if has_header else None
        if headers and columns:
            wanted = {int(column) if column.isdigit() else headers.index(column) for column in columns}
        elif columns:
            wanted = {int(column) for column in columns}
        else:
            wanted = None
        for row in reader:
            if not row:
                continue
            if wanted is not None:
                values = [row[index] for index in sorted(wanted) if index < len(row)]
            elif headers:
                values = [f'{headers[index]}: {value}' for index, value in enumerate(row) if index < len(headers) and value]
            else:
                values = row
            block = clean_text('\n'.join(value for value in values if value))
            if block:
                yield block


def iter_docx_blocks(path):
    with zipfile.ZipFile(path) as archive:
        try:
            info = archive.getinfo('word/document.xml')
        except KeyError as error:
            raise ValueError('DOCX document has no word/document.xml') from error
        if info.file_size > 256 * 1024 * 1024:
            raise ValueError('DOCX document XML exceeds the 256 MiB safety limit')
        with archive.open(info) as xml:
            parts = []
            size = 0
            for _, element in ElementTree.iterparse(xml, events=('end',)):
                tag = element.tag.rsplit('}', 1)[-1]
                if tag == 't' and element.text:
                    parts.append(element.text)
                    size += len(element.text)
                elif tag == 'tab':
                    parts.append('\t')
                elif tag in ('br', 'cr'):
                    parts.append('\n')
                if size >= MAX_BLOCK_CHARS:
                    block = clean_text(''.join(parts))
                    if block:
                        yield block
                    parts.clear()
                    size = 0
                if tag == 'p':
                    block = clean_text(''.join(parts))
                    if block:
                        yield block
                    parts.clear()
                    size = 0
                element.clear()
            block = clean_text(''.join(parts))
            if block:
                yield block


def iter_blocks(path, csv_columns=None):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        yield from iter_text_blocks(path)
    elif suffix == '.csv':
        yield from iter_csv_blocks(path, columns=csv_columns)
    elif suffix == '.docx':
        yield from iter_docx_blocks(path)
    elif suffix == '.pdf':
        from .pdf import iter_pdf_blocks
        yield from iter_pdf_blocks(path)
    else:
        raise ValueError(f'Unsupported document type: {suffix}')
