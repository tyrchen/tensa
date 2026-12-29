"""Example: Zero-PyTorch custom Agent RL loop driven over Tensa's 7-primitive Trainer API.

All untrusted tool calls, MCP environments, and custom reward scoring stay on the client;
the GPU worker only executes `render`, `sample`, `forward(weights='base')`,
`forward_backward(loss=linear)`, `optim_step`, and `export`.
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
        rollouts = sess.sample(
            [{"tokenIds": rendered["tokenIds"]}], n=4, max_new_tokens=32, temperature=0.8
        )
        rewards = [score_tool_reply(r.get("text", "")) for r in rollouts["samples"]]
        mean_r = sum(rewards) / max(len(rewards), 1)
        examples = []
        for sample, r in zip(rollouts["samples"], rewards):
            adv = r - mean_r
            ids = rendered["tokenIds"] + sample["completionIds"]
            coeffs = [0.0] * len(rendered["tokenIds"]) + [-adv] * len(sample["completionIds"])
            examples.append({"inputIds": ids, "coefficients": coeffs})
        sess.forward_backward(examples, loss={"kind": "linear"})
        sess.optim_step()
        out_dir = "./out_agent_rl"
        sess.export(out_dir, prompt_digest=rendered["promptSha256"])
        print("Verified:", client.verify_artifact(out_dir, strict=True))


if __name__ == "__main__":
    main()
