"""Byte-bounded CPU cache for frozen, exact-prompt text contexts."""
from collections import OrderedDict


class TextCache:
    def __init__(self, max_bytes=256*1024**2):
        if max_bytes < 0: raise ValueError('Negative cache budget')
        self.max_bytes, self.bytes = max_bytes, 0
        self.values = OrderedDict()

    def get(self, key):
        if key not in self.values: return None
        self.values.move_to_end(key)
        return self.values[key][0]

    def put(self, key, tensors):
        values = tuple(t.detach().cpu() for t in tensors)
        size = sum(t.numel()*t.element_size() for t in values)
        if key in self.values:
            _, previous = self.values.pop(key); self.bytes -= previous
        if size <= self.max_bytes:
            while self.bytes+size > self.max_bytes:
                _, (_, previous) = self.values.popitem(last=False); self.bytes -= previous
            self.values[key] = values, size
            self.bytes += size
        return values
