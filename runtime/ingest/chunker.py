def iter_sentences(text):
    start = 0
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        boundary = character in '。！？!?；;\n'
        if character == '.' and (index + 1 == length or text[index + 1].isspace()):
            boundary = True
        if boundary:
            end = index + 1
            while end < length and text[end] in '"\'’”）)]':
                end += 1
            sentence = text[start:end].strip()
            if sentence:
                yield sentence
            start = end
            index = end
        else:
            index += 1
    remainder = text[start:].strip()
    if remainder:
        yield remainder


class DocumentChunker:
    def __init__(self, tokenizer, max_length=128):
        if max_length < 8:
            raise ValueError('max_length is too small')
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.content_limit = max_length - 2
        self.separator = tokenizer.encode('\n')

    def chunk_document(self, blocks):
        chunks = []
        current = []

        def flush():
            nonlocal current
            if current:
                chunks.append(current)
                current = []

        for block in blocks:
            for sentence in iter_sentences(block):
                ids = self.tokenizer.encode(sentence)
                if not ids:
                    continue
                if len(ids) > self.content_limit:
                    flush()
                    for start in range(0, len(ids), self.content_limit):
                        part = ids[start:start + self.content_limit]
                        if len(part) == self.content_limit:
                            chunks.append(part)
                        else:
                            current = part
                    continue
                separator = self.separator if current else []
                needed = len(current) + len(separator) + len(ids)
                if needed <= self.content_limit:
                    current = current + separator + ids
                else:
                    flush()
                    current = ids
        flush()
        return self._rebalance(chunks)

    def _rebalance(self, chunks):
        if len(chunks) < 2 or len(chunks[-1]) >= 24:
            return chunks
        combined = chunks[-2] + chunks[-1]
        midpoint = len(combined) // 2
        if midpoint >= 32 and len(combined) - midpoint >= 32:
            chunks[-2] = combined[:midpoint]
            chunks[-1] = combined[midpoint:]
        return chunks
