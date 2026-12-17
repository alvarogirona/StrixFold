"""Use a fresh --tag for --prime; repeat with --restore after restarting both ranks."""
import argparse
import json
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:18080")
    p.add_argument("--tag", required=True)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prime", action="store_true")
    modes.add_argument("--restore", action="store_true")
    args = p.parse_args()
    standard = "deepseek-v4.1-flash-1214"
    edited = standard + "-uncensored"
    prompts = [{"role": "system", "content": args.tag + " reference" * 8704},
               {"role": "user", "content": "Answer with one word: Ready?"}]
    seen = set()
    for model in ([edited, standard] if args.restore else [standard, edited, standard, edited]):
        data = dict(model=model, messages=prompts, max_tokens=8, temperature=0,
                    chat_template_kwargs={"enable_thinking": False})
        req = urllib.request.Request(args.base + "/v1/chat/completions",
                                     data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            result = json.load(r)
        usage = result["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(model, usage["prompt_tokens"], "cached", cached, flush=True)
        if result["model"] != model or not usage["completion_tokens"]:
            raise RuntimeError("incorrect model or incomplete request")
        if args.restore or model in seen:
            if cached < 8192:
                raise RuntimeError("expected a variant-local cache hit")
        elif cached != 0:
            raise RuntimeError("unexpected cache hit on first use; check isolation and use a fresh tag")
        seen.add(model)


if __name__ == "__main__":
    main()
