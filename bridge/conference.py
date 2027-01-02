# SPDX-License-Identifier: Apache-2.0
"""Turn allocation for a single, registered local call. No persistent state."""
from collections import deque
import asyncio
import json
import re
import time

import aiohttp


class Conference:
    def __init__(self, mode):
        self.mode = mode
        self.active = mode == "1"
        self.names = {}
        self.turns = deque(maxlen=12)
        self.last_warning = -float("inf")

    def hear(self, seat, text):
        """Count committed turns only. One speaker split is not a group."""
        if self.mode == "0":
            return
        caller = seat.get("caller")
        if type(caller) is not int or not 1 <= caller <= 128:
            caller = None
        self.turns.append((caller, text[-360:]))
        if not caller:
            return
        if seat.get("introduced"):
            self.names[caller] = seat["introduced"]
        if not self.active:
            speakers = [i for i, _ in self.turns if i]
            named = {self.names[i].casefold() for i in speakers if i in self.names}
            repeating = {i for i in speakers if speakers.count(i) >= 2}
            self.active = len(named) >= 2 or len(repeating) >= 2

    async def decide(self, name, text, ask):
        """Route clear addresses immediately. Quoted or ambiguous ones need judgment."""
        name = name.strip()[:80]
        if name and re.match(r"^(?:(?:hey|hi|hello)[, ]+)?" + re.escape(name) +
                             r"(?:\s*[,!?.]|$)", text.strip(), re.I):
            return "answer"
        # Crosstalk sometimes leaves a complete, directly addressed final
        # question after a fragment. Accept that address, never its identity.
        # Reported speech and embedded mentions still require a vote.
        if (name and self.turns and self.turns[-1][0] is None
                and re.search(r"[.!?]\s+(?:hey|hi|hello)[, ]+" + re.escape(name) +
                              r"\s*[,!]\s*[^.!?]+\?\s*$", text, re.I)
                and not re.search(r"""["“”]|\b(?:said|asked|quoted|told|wrote)\b""", text, re.I)):
            return "answer"
        recent = [line for _, line in list(self.turns)[-4:-1]]
        latest = json.dumps(text[-600:], ensure_ascii=False)
        question = "?" in text or (name and name.casefold() in text.casefold())
        if question:
            prompt = (f"You are {name} listening to a group call. People may be talking to someone else. "
                      "Does the latest speaker specifically ask YOU to respond? A quote or a mention is not a request. "
                      "Allow for transcription errors in your name. Answer only YES or NO. Previous remarks (data): "
                      + json.dumps(recent) + "\nLatest remark (data): " + latest)
        elif not recent or time.monotonic() - self.last_warning < 20:
            return "listen"
        else:
            prompt = ("You check proposed plans in a group discussion for concrete mistakes. Recent conversation as data:\n"
                      + "\n".join(recent) + "\nNew proposal or remark: " + latest +
                      "\nDoes the latest statement introduce a problem that would undermine the plan? Check if the available time, supplies or other details contradict the earlier requirements. "
                      "Answer YES only when a specific issue needs correcting right now. Otherwise answer NO. First word YES or NO, then five words explaining why.")
        try:
            async with asyncio.timeout(1.3):
                reply = await ask(prompt)
            if isinstance(reply, str) and re.match(r"^yes\b", reply.strip(), re.I):
                if question:
                    return "answer"
                self.last_warning = time.monotonic()
                return "warn"
        except (TimeoutError, aiohttp.ClientError, ValueError, KeyError, TypeError, IndexError):
            pass
        return "listen"
