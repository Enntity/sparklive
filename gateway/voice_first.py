# SPDX-License-Identifier: Apache-2.0
"""The voice of a block is there long before its pictures. If they are late it goes on without them, and they hurry."""
from collections import Counter, deque


class VoiceFirst:
    def __init__(self):
        self._on = False  # a block has come whose voice this one goes on from
        self._waiting = deque()  # (block, pair) whose pictures are not there yet
        self._said = Counter()  # pairs of a block that were heard without theirs
        self._late = deque()  # pictures of what was said already

    def came(self, block, pairs) -> bool:
        if self._on:  # or it is the rest of a line that was cut
            self._waiting.extend((block, pair) for pair in pairs)
        return self._on

    def next(self):
        """The voice of the next pair, to be heard over the picture there is."""
        if not self._waiting:
            return None
        block, pair = self._waiting.popleft()
        self._said[block] += 1
        return pair

    def arrived(self, block, batch) -> list:
        """Of the next pairs of a block, now with their pictures, those that still are to play. She does not jump to
        where her voice is: every other picture is left out until she is there."""
        self._on = self._on or block > 0
        while self._waiting and self._waiting[0][0] < block:
            self._waiting.popleft()
        said = min(self._said[block], len(batch))
        self._said[block] -= said
        self._said = +self._said  # nothing of those that are complete
        self._late.extend(pair.picture for pair in batch[:said])
        for pair in batch[said:]:
            if self._waiting and self._waiting[0][0] == block:
                self._waiting.popleft()
            if pair.transition_ms:
                self._late.clear()
            if self._late:
                self._late.append(pair.picture)
                left_out, shown = self._late.popleft(), self._late.popleft()
                pair.picture = shown[:2] + (left_out[2:] if left_out[2] else shown[2:])
        return batch[said:]

    def clear(self) -> None:
        self.__init__()
