import json
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer


class MiniMindTokenizer:
    def __init__(self, directory):
        directory = Path(directory)
        self.directory = directory
        self.backend = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        config = json.loads((directory / 'tokenizer_config.json').read_text(encoding='utf-8'))
        self.bos_token = config['bos_token']
        self.eos_token = config['eos_token']
        self.pad_token = config['pad_token']
        self.bos_token_id = self.backend.token_to_id(self.bos_token)
        self.eos_token_id = self.backend.token_to_id(self.eos_token)
        self.pad_token_id = self.backend.token_to_id(self.pad_token)
        self.vocab_size = self.backend.get_vocab_size()

    def encode(self, text, add_special_tokens=False, max_length=None, truncation=False):
        ids = self.backend.encode(text, add_special_tokens=add_special_tokens).ids
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return ids

    def encode_batch(self, texts, add_special_tokens=False, max_length=None, truncation=False):
        encodings = self.backend.encode_batch(texts, add_special_tokens=add_special_tokens)
        rows = [encoding.ids for encoding in encodings]
        if truncation and max_length is not None:
            rows = [row[:max_length] for row in rows]
        return rows

    def decode(self, ids, skip_special_tokens=True):
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def __call__(self, text, add_special_tokens=False, max_length=None, truncation=False):
        return SimpleNamespace(input_ids=self.encode(text, add_special_tokens, max_length, truncation))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, open_thinking=False, tools=None):
        pieces = []
        if tools:
            pieces.append('<|im_start|>system\n')
            if messages and messages[0].get('role') == 'system':
                pieces.append(messages[0].get('content', '') + '\n\n')
            pieces.append('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n')
            pieces.append('You are provided with function signatures within <tools></tools> XML tags:\n<tools>')
            for tool in tools:
                pieces.append('\n' + json.dumps(tool, ensure_ascii=False))
            pieces.append('\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n')
            pieces.append('<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n')
        elif messages and messages[0].get('role') == 'system':
            pieces.append('<|im_start|>system\n' + messages[0].get('content', '') + '<|im_end|>\n')
        for index, message in enumerate(messages):
            role = message.get('role')
            content = message.get('content') or ''
            if role == 'user' or (role == 'system' and index > 0):
                pieces.append(f'<|im_start|>{role}\n{content}<|im_end|>\n')
            elif role == 'assistant':
                reasoning = message.get('reasoning_content')
                if reasoning is None:
                    reasoning = ''
                    if '</think>' in content:
                        reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
                        content = content.split('</think>')[-1].lstrip('\n')
                reasoning = reasoning.strip('\n')
                content = content.lstrip('\n')
                pieces.append(f'<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}')
                for tool_call in message.get('tool_calls') or []:
                    function = tool_call.get('function', tool_call)
                    arguments = function.get('arguments', {})
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False)
                    pieces.append(f'\n<tool_call>\n{{"name": "{function["name"]}", "arguments": {arguments}}}\n</tool_call>')
                pieces.append('<|im_end|>\n')
            elif role == 'tool':
                if index == 0 or messages[index - 1].get('role') != 'tool':
                    pieces.append('<|im_start|>user')
                pieces.append(f'\n<tool_response>\n{content}\n</tool_response>')
                if index == len(messages) - 1 or messages[index + 1].get('role') != 'tool':
                    pieces.append('<|im_end|>\n')
        if add_generation_prompt:
            pieces.append('<|im_start|>assistant\n')
            pieces.append('<think>\n' if open_thinking else '<think>\n\n</think>\n\n')
        text = ''.join(pieces)
        return self.encode(text) if tokenize else text
