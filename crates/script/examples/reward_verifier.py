# Example sandboxed Python reward script for `tensa train grpo --reward py:./reward_verifier.py`
# or `train.yaml v2` (`rlReward: "py:./reward_verifier.py"`).
#
# Runs inside PocketPy v2 with PK_ENABLE_OS=0 (zero ambient file/shell/network access),
# 16 MiB heap cap, and per-rollout watchdog timeout.

import json


def score(prompt, completion, answer):
    text = completion.strip()
    # 1. Reward valid JSON matching expected answer field
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and str(obj.get("answer", "")).strip() == answer.strip():
            return 1.0
        return 0.2
    except Exception:
        pass
    # 2. Fallback partial credit for exact answer substring
    if answer and answer.strip() in text:
        return 0.5
    return 0.0
