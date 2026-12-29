"""Example: Zero-PyTorch custom Agent RL loop driven over Tensa's 7-primitive Trainer API.

All untrusted tool calls, MCP environments, and custom reward scoring stay on the client;
the GPU worker only executes `render`, `sample`, `forward(weights='base')`,
`forward_backward(loss={"type": "linear", "coeffs": ...})`, `optim_step`, and `export`.
"""

from __future__ import annotations

import os
from tensa_sdk import TensaClient


def score_tool_reply(text: str) -> float:
    return 1.0 if '"ok": true' in text else -0.5


def main() -> None:
    client = TensaClient(os.environ.get("TENSA_URL", "http://127.0.0.1:8420"))
    with client.create_session(model=os.environ["TENSA_MODEL"], quant="q4", rank=16) as sess:
        rendered = sess.render(
            [{"role": "user", "content": 'Return JSON {"ok": true} for health check.'}]
        )
        prompt_ids: list[int] = rendered["tokenIds"]
        rollouts = sess.sample(
            [{"promptIds": prompt_ids}], n=4, max_new_tokens=32, temperature=0.8
        )
        completions = rollouts["completions"]
        rewards = [score_tool_reply(c.get("text") or "") for c in completions]
        mean_r = sum(rewards) / max(len(rewards), 1)
        examples = []
        coeffs = []
        for comp, r in zip(completions, rewards):
            adv = r - mean_r
            comp_ids = comp["completionIds"]
            full_ids = prompt_ids + comp_ids
            # Next-token shift: mask prompt positions with -100.
            input_ids = full_ids[:-1]
            targets = [-100] * max(len(prompt_ids) - 1, 0) + comp_ids
            per_tok_coeffs = [0.0] * max(len(prompt_ids) - 1, 0) + [-adv] * len(comp_ids)
            examples.append({"inputIds": input_ids, "targets": targets})
            coeffs.append(per_tok_coeffs)
        sess.forward_backward(
            examples,
            loss={"type": "linear", "coeffs": coeffs},
            zero_grad=True,
        )
        sess.optim_step(lr=1.5e-4)
        out_dir = "./out_agent_rl"
        sess.export(out_dir, prompt_digest=rendered["promptSha256"])
        print("Verified:", client.verify_artifact(out_dir, strict=True))


if __name__ == "__main__":
    main()
