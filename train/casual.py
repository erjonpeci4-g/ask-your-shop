"""People type questions quickly. Some training questions get that: no capitals, no question mark, a slip or a filler word."""
import random
import re

OPEN = ["hey ", "ok so ", "can you tell me ", "quick one: ", "i want to know "]
CLOSE = [" please", " pls", " thanks", ""]


def casual(question, key, share=0.4):
    r = random.Random(key)
    if r.random() > share:
        return question
    q = question
    if r.random() < 0.7:
        q = q.rstrip("?.")
    if r.random() < 0.7:
        q = q[0].lower() + q[1:]
    if r.random() < 0.25:
        q = r.choice(OPEN) + q[0].lower() + q[1:]
    if r.random() < 0.2:
        q = q.rstrip("?.") + r.choice(CLOSE)
    if r.random() < 0.3:  # two letters swapped in one longer everyday word, never in a name or number
        words = [m for m in re.finditer(r"\b[a-z]{5,}\b", q)]
        if words:
            m = r.choice(words)
            i = r.randrange(m.start() + 1, m.end() - 2)
            q = q[:i] + q[i + 1] + q[i] + q[i + 2:]
    return q
