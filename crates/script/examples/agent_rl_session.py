# Example: Zero-PyTorch, Zero-Server, Single-Process Agent RL (GRPO) via `tensa.Session`.
#
# Run with:
#   tensa run crates/script/examples/agent_rl_session.py --allow-dir /path/to/model -- /path/to/model ./out_adapter

import sys
import tensa as t


def score_reply(text):
    return 1.0 if '"ok": true' in text else -0.5


if len(sys.argv) < 3:
    print("Usage: tensa run agent_rl_session.py --allow-dir <model_dir> -- <model_dir> <out_dir>")
else:
    model_dir = sys.argv[1]
    out_dir = sys.argv[2]

    with t.Session(model=model_dir, quant="q4", rank=16, targets="all", lr=1.5e-4) as sess:
        rendered = sess.render(
            [{"role": "user", "content": 'Return JSON {"ok": true} for health check.'}]
        )
        prompt_ids = rendered["tokenIds"]
        rollouts = sess.sample(
            [{"promptIds": prompt_ids}], n=4, max_new_tokens=32, temperature=0.8
        )
        completions = rollouts["completions"]
        rewards = [score_reply(c["text"]) for c in completions]
        mean_r = t.mean(rewards)

        examples = []
        coeffs = []
        for comp, r in zip(completions, rewards):
            adv = r - mean_r
            comp_ids = comp["completionIds"]
            full_ids = prompt_ids + comp_ids
            input_ids = full_ids[:-1]
            targets = [-100] * max(len(prompt_ids) - 1, 0) + comp_ids
            tok_coeffs = [0.0] * max(len(prompt_ids) - 1, 0) + [-adv] * len(comp_ids)
            examples.append({"inputIds": input_ids, "targets": targets})
            coeffs.append(tok_coeffs)

        fb = sess.forward_backward(examples, loss={"type": "linear", "coeffs": coeffs}, zero_grad=True)
        step = sess.optim_step(lr=1.5e-4)
        print(f"GRPO step={step['step']} meanNll={fb['meanNll']:.4f} gradNorm={step['gradNorm']:.4f}")
        print("Session stats:", sess.stats())
        sess.export(out_dir, prompt_digest=rendered["promptSha256"])
        print("Exported PEFT adapter to", out_dir)
