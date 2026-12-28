import json
import shutil
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.data import BinaryPretrainDataset
from runtime.ingest.pipeline import ingest
from runtime.tokenizer import MiniMindTokenizer


def make_docx(path):
    xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
<w:p><w:r><w:t>游戏设计文档第一章。</w:t></w:r></w:p>
<w:p><w:r><w:t>角色需要完成剧情任务。</w:t></w:r></w:p>
</w:body></w:document>'''
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('word/document.xml', xml)


def main():
    work = ROOT / '.work' / 'ingestion-test'
    shutil.rmtree(work, ignore_errors=True)
    docs = work / 'docs'
    docs.mkdir(parents=True)
    (docs / 'story.txt').write_text('第一章：雨夜。\n\n主角走进古老的城堡，发现了一扇隐藏的门。\n\n' + '无标点长段落' * 1000, encoding='utf-8')
    (docs / 'design.md').write_text('# 游戏机制\n\n玩家可以组合技能。\n\n## 任务\n\n完成任务后获得奖励。', encoding='gb18030')
    (docs / 'dialogue.csv').write_text('speaker,text\n旁白,城门缓缓打开。\n角色,我们终于可以进去了。', encoding='utf-8')
    make_docx(docs / 'chapter.docx')
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    output = work / 'shard'
    summary = ingest(docs, tokenizer, output)
    assert summary['processed'] == 4 and not summary['errors'], summary
    assert summary['records']['train'] > 0
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    assert len(manifest['sources']) == 4
    dataset = BinaryPretrainDataset(output)
    initial_count = len(dataset)
    decoded = []
    for index in range(initial_count):
        ids, labels = dataset[index]
        assert ids.shape == (128,) and labels.shape == (128,)
        assert int(ids[0]) == tokenizer.bos_token_id
        assert int(labels.ne(-100).sum()) <= 128
        decoded.append(tokenizer.decode(ids[1:int(labels.ne(-100).sum()) - 1].tolist()))
    joined = '\n'.join(decoded)
    assert '游戏设计文档第一章' in joined
    assert '玩家可以组合技能' in joined
    assert '城门缓缓打开' in joined
    dataset.close()
    assert (output / 'train.bin').stat().st_size == initial_count * 256

    repeated = ingest(docs, tokenizer, output)
    assert repeated['skipped'] == 4 and repeated['records']['train'] == initial_count
    with open(output / 'train.bin', 'ab') as handle:
        handle.write(b'partial-record')
    truncated = ingest(docs, tokenizer, output)
    assert truncated['records']['train'] == initial_count
    assert (output / 'train.bin').stat().st_size == initial_count * 256

    (docs / 'increment.txt').write_text('新增的代码注释：处理玩家碰撞。', encoding='utf-8')
    with patch('runtime.ingest.pipeline.atomic_manifest', side_effect=KeyboardInterrupt):
        try:
            ingest(docs, tokenizer, output)
            raise AssertionError('Expected interruption')
        except KeyboardInterrupt:
            pass
    recovered = ingest(docs, tokenizer, output)
    assert recovered['records']['train'] > initial_count
    final_manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    assert len(final_manifest['sources']) == 5
    assert (output / 'train.bin').stat().st_size == recovered['records']['train'] * 256
    print(json.dumps({'status': 'ok', 'documents': 5, 'records': recovered['records']['train'], 'resume': 'passed', 'deduplication': 'passed'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
