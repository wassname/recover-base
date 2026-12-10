"""Generate the paired plain and templated examples from the two retained checkpoints."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import PROMPTS as PLAIN, complete
from olmo.chat_template_check import PROMPTS as CHAT, generate_all
from olmo.run_full import tokenizer
from run_pilot import load


def main():
    root, = Path('outputs/olmo').glob('run-full-*-fixed40m')
    tok = tokenizer()
    formatted = [tok.apply_chat_template([{'role':'user','content':p}], tokenize=False, add_generation_prompt=True) for p in CHAT]
    outputs = {}
    for label, folder in [('4M','best-mix-model'), ('40M','final-model')]:
        model = load(root/folder, None).cuda().eval()
        outputs[label] = {'plain':complete(model,tok), 'chat':generate_all(model,tok,formatted)}
        del model
    (root/'demos.json').write_text(json.dumps(dict(prompts_plain=PLAIN,prompts_chat=CHAT,outputs=outputs),indent=2,ensure_ascii=False)+'\n')


if __name__ == '__main__': main()
