import mmap
import re
import zlib


class ScannedPdfError(ValueError):
    pass


def _literal_bytes(token):
    if token.startswith(b'<'):
        value = re.sub(rb'\s+', b'', token[1:-1])
        try:
            return bytes.fromhex(value.decode('ascii'))
        except (ValueError, UnicodeDecodeError):
            return b''
    value = token[1:-1]
    output = bytearray()
    index = 0
    while index < len(value):
        character = value[index]
        if character != 0x5c:
            output.append(character)
            index += 1
            continue
        index += 1
        if index >= len(value):
            break
        character = value[index]
        escapes = {ord('n'): 10, ord('r'): 13, ord('t'): 9, ord('b'): 8, ord('f'): 12}
        if character in escapes:
            output.append(escapes[character])
            index += 1
        elif character in b'01234567':
            digits = bytes([character])
            index += 1
            for _ in range(2):
                if index < len(value) and value[index] in b'01234567':
                    digits += bytes([value[index]])
                    index += 1
                else:
                    break
            output.append(int(digits, 8) & 0xff)
        elif character in (10, 13):
            index += 1
            if character == 13 and index < len(value) and value[index] == 10:
                index += 1
        else:
            output.append(character)
            index += 1
    return bytes(output)


def _decode_text(value):
    if value.startswith(b'\xfe\xff'):
        return value[2:].decode('utf-16-be', errors='replace')
    if value.startswith(b'\xff\xfe'):
        return value[2:].decode('utf-16-le', errors='replace')
    if len(value) >= 2 and len(value) % 2 == 0 and value[0] == 0:
        return value.decode('utf-16-be', errors='replace')
    try:
        return value.decode('utf-8')
    except UnicodeDecodeError:
        return value.decode('latin-1', errors='replace')


def _tokens(data):
    index = 0
    while index < len(data):
        if data[index] == 0x28:
            start = index
            index += 1
            depth = 1
            escaped = False
            while index < len(data) and depth:
                character = data[index]
                if escaped:
                    escaped = False
                elif character == 0x5c:
                    escaped = True
                elif character == 0x28:
                    depth += 1
                elif character == 0x29:
                    depth -= 1
                index += 1
            yield data[start:index]
        elif data[index] == 0x3c and index + 1 < len(data) and data[index + 1] != 0x3c:
            end = data.find(b'>', index + 1)
            if end < 0:
                return
            token = data[index:end + 1]
            if re.fullmatch(rb'<[0-9A-Fa-f\s]*>', token):
                yield token
            index = end + 1
        else:
            index += 1


def extract_content_text(data):
    blocks = []
    for match in re.finditer(rb'BT(.*?)ET', data, re.DOTALL):
        content = match.group(1)
        text = ''.join(_decode_text(_literal_bytes(token)) for token in _tokens(content))
        text = text.replace('\x00', '').strip()
        if text and sum(character.isprintable() for character in text) / len(text) > 0.8:
            blocks.append(text)
    return blocks


def iter_pdf_blocks(path):
    found = False
    with open(path, 'rb') as handle:
        mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        if b'/Encrypt' in mapped[:min(len(mapped), 1024 * 1024)]:
            mapped.close()
            raise ValueError('Encrypted PDF files are not supported')
        for match in re.finditer(rb'stream\r?\n', mapped):
            start = match.end()
            end = mapped.find(b'endstream', start)
            if end < 0:
                continue
            header_start = max(0, match.start() - 2048)
            header = mapped[header_start:match.start()]
            if b'/Subtype /Image' in header or b'/Image' in header:
                continue
            decoded = bytearray()
            if b'/FlateDecode' in header:
                decompressor = zlib.decompressobj()
                position = start
                while position < end and len(decoded) <= 16 * 1024 * 1024:
                    block = mapped[position:min(position + 65536, end)]
                    decoded.extend(decompressor.decompress(block))
                    position += len(block)
            else:
                decoded.extend(mapped[start:min(end, start + 16 * 1024 * 1024)])
            for text in extract_content_text(bytes(decoded)):
                found = True
                yield text
        mapped.close()
    if not found:
        raise ScannedPdfError('PDF has no extractable text layer; scanned documents are rejected because OCR is disabled')
