# /// script
# requires-python = ">=3.11"
# dependencies = ["beautifulsoup4>=4.13,<5", "markdownify>=1.1,<2", "requests>=2.32,<3"]
# ///
"""Fetch public evidence as readable Markdown. The index records the scope of each snapshot."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin
import json
import re

from bs4 import BeautifulSoup
from markdownify import markdownify
import requests

ROOT = Path('docs/sources')
ARCHIVE = 'https://web.archive.org/web/'
HF = 'https://huggingface.co/'
COPY = 'DespiteDEA1/Affine-5HTEjjnp8HzN53RzsPqanzqviTvEE96yWf2zGZbxLvxGrffy'
STOCK = 'unsloth/gpt-oss-20b-BF16'
C, U = '0dbeaa53ce88009d059b7b948e22b6461a5b1b21', '570c85e14e8b20677532d61251bc3ba97e71c09a'
# group / file, title, URL, extraction mode
SOURCES = [
 ('morris/thread','Jack Morris: August 13 thread','https://threadreaderapp.com/thread/1955436067353502083.html','thread'),
 ('morris/follow-up','Morris: distribution, not weights','https://api.fxtwitter.com/status/1956377033497362539','tweet'),
 ('morris/model-card','Original author model card',ARCHIVE+'20250813062301id_/'+HF+'jxm/gpt-oss-20b-base','card'),
 ('morris/file-list','Archived original file listing',ARCHIVE+'20250813140244id_/'+HF+'jxm/gpt-oss-20b-base/tree/main','tree'),
 ('morris/compute','VentureBeat interview (syndicated text)','https://tei.se/researcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model/','article'),
 ('morris/card-copy','Third-party model card',HF+COPY+'/raw/'+C+'/README.md','raw'),
 ('morris/shard-comparison','Third-party weight file IDs',HF+'api/models/'+COPY+'/tree/'+C,'json'),
 ('morris/stock-shards','Stock BF16 file IDs',HF+'api/models/'+STOCK+'/tree/'+U,'json'),
 ('architecture/stock-parameters','Stock BF16 model metadata',HF+'api/models/'+STOCK+'/revision/'+U,'json'),
 ('architecture/gpt-oss-config','OpenAI GPT-OSS configuration',HF+'openai/gpt-oss-20b/raw/6cee5e81ee83917806bbde320786a8fb61efebee/config.json','json'),
 ('architecture/experts','Transformers v4.55: expert tensor definitions','https://raw.githubusercontent.com/huggingface/transformers/v4.55.0/src/transformers/models/gpt_oss/modeling_gpt_oss.py','expert'),
 ('studies/inkling','Thinking Machines: Introducing Inkling 2 Small','https://thinkingmachines.ai/news/inkling-2-small/','inkling'),
 ('studies/phi3-fineweb','devngho: Phi-3 FineWeb run',HF+'devngho/phi-3-mini-4k-base/raw/main/README.md','raw'),
 ('studies/phi3-orpo','devngho: Phi-3 Back to Base ORPO',HF+'devngho/phi-3-mini-4k-back-to-base','card'),
 ('studies/forgetting','Li & Lee: Examining Forgetting','https://arxiv.org/html/2401.03129','paper'),
 ('studies/timber','Wu et al.: Timber','https://arxiv.org/html/2509.23595','paper'),
 ('studies/memorization','Ma et al.: Memorization: A Close Look at Books','https://arxiv.org/html/2504.12549','paper'),
 ('safety/sleeper-agents','Hubinger et al.: Sleeper Agents (research abstract)','https://www.anthropic.com/research/sleeper-agents-training-deceptive-llms-that-persist-through-safety-training','abstract'),
 ('safety/persistent','Persistent Pre-training Poisoning of LLMs (research abstract)','https://arxiv.org/abs/2410.13722','abstract'),
 ('context/constitutional-grafting','Constitutional grafting: project README','https://raw.githubusercontent.com/wassname/constitutional_grafting/b0fb2b8ac6aebf561ab67e4ace292a337dad5366/README.md','raw'),
 ('context/secret-loyalties','Apart Research: Secret Loyalties Hackathon','https://apartresearch.com/sprints/secret-loyalties-hackathon-2026-07-24-to-2026-07-26','sprint'),
 ('context/lesswrong','Zvi: AI #129 (passage about Morris)','https://www.lesswrong.com/api/post/JpzKhDhSxE5sgREYu','roundup'),
 ('context/quantization','deltanym: GGUF conversion model card',HF+'deltanym/gpt-oss-20b-base-Q6_K-GGUF/raw/main/README.md','raw'),
 ('context/forgetting-code','Li & Lee: code repository README','https://raw.githubusercontent.com/lca0503/Llama_tw/main/README.md','raw'),
 ('context/timber-code','Timber: code repository README','https://raw.githubusercontent.com/wutaiqiang/Timber/main/README.md','raw'),
 ('pilot/fineweb','FineWeb dataset card',HF+'datasets/HuggingFaceFW/fineweb/raw/9bb295ddab0e05d785b879661af7260fed5140fc/README.md','raw'),
 ('pilot/qwen-chat','Qwen3-4B model card',HF+'Qwen/Qwen3-4B/raw/1cfa9a7208912126459214e8b04321603b3df60c/README.md','raw'),
 ('pilot/qwen-base','Qwen3-4B-Base model card',HF+'Qwen/Qwen3-4B-Base/raw/906bfd4b4dc7f14ee4320094d8b41684abff8539/README.md','raw'),
 ('olmo/olmo3-report','Team OLMo: Olmo 3 technical report','https://arxiv.org/html/2512.13961v2','paper'),
 ('olmo/pretrain-script','OLMo-core: Olmo 3 7B stage-1 pretraining script','https://raw.githubusercontent.com/allenai/OLMo-core/main/src/scripts/official/OLMo3/OLMo-3-1025-7B-pretrain-1.py','raw'),
 ('olmo/midtrain-script','OLMo-core: Olmo 3 7B midtraining script','https://raw.githubusercontent.com/allenai/OLMo-core/main/src/scripts/official/OLMo3/OLMo-3-1025-7B-midtrain.py','raw'),
 ('olmo/base-card','Olmo 3 7B base model card',HF+'allenai/Olmo-3-1025-7B/raw/a81bae42db3975be1671e27b9c9a56da1a9f980f/README.md','raw'),
 ('olmo/instruct-card','Olmo 3 7B Instruct model card',HF+'allenai/Olmo-3-7B-Instruct/raw/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc/README.md','raw'),
 ('olmo/dolma3-150b','Dolma 3 150B sample card',HF+'datasets/allenai/dolma3_mix-150B-1025/raw/afa92bfb22366821c5e6cd427cdd036b34b713ef/README.md','raw'),
 ('olmo/lora-without-regret','Thinking Machines: LoRA Without Regret','https://thinkingmachines.ai/blog/lora/','article'),
 ('pilot/a100-pricing','Runpod A100 PCIe pricing','https://www.runpod.io/gpu-models/a100-pcie','price'),
]
SCOPES = {'thread':'Thread text with permalinks; no media attachments', 'tweet':'Author post text', 'raw':'Source Markdown', 'json':'Source JSON', 'card':'Model card body', 'tree':'Archived file metadata', 'article':'Article body', 'expert':'Expert weight initializer excerpt', 'inkling':'Chart caption and chart accessibility labels', 'paper':'Article body with tables; no inline figures', 'sprint':'Sprint description and entry titles', 'abstract':'Research abstract / summary', 'roundup':'Paragraphs mentioning Morris or his checkpoint', 'price':'Pricing table / listing'}


def snapshot(row):
    slug,title,url,mode = row
    dest = ROOT / (slug+'.md'); dest.parent.mkdir(parents=True,exist_ok=True)
    r = requests.get(url, timeout=45, headers={'User-Agent':'recover-base research archive/1.0', **({'Accept':'text/markdown'} if mode=='roundup' else {})}); r.raise_for_status()
    r.encoding='utf-8'
    if mode=='raw': body = r.text.strip()
    elif mode=='expert': body = '```python\n'+r.text.split('class GptOssExperts(nn.Module):',1)[1].split('    def forward(',1)[0].strip('\n')+'\n```'; body = body.replace('```python\n', '```python\nclass GptOssExperts(nn.Module):\n',1)
    elif mode=='roundup': body='\n\n'.join(p for p in r.text.split('\n\n') if re.search(r'jxmnop|gpt-oss-20b-base|Jack Morris',p,re.I))
    elif mode=='json': body='```json\n'+json.dumps(r.json(),indent=2,ensure_ascii=False)+'\n```'
    elif mode=='tweet': body='[Original on X](https://x.com/jxmnop/status/1956377033497362539)\n\n'+r.json()['tweet']['text']
    else:
        soup = BeautifulSoup(r.content,'html.parser',from_encoding='utf-8')
        for t in soup.select('script,style,nav,footer,form,svg,button'): t.decompose()
        for a in soup.select('a[href]'): a['href']=urljoin(url,a['href'])
        def md(t):
            assert t is not None, (slug,'selector')
            return markdownify(str(t),heading_style='ATX',strip=['img']).strip()
        if mode=='inkling':
            chart=soup.select_one('[aria-label*="GLM-5.3 (base-recovered)"]'); caption=soup.find(string=lambda x:x and 'mostly recovers base model loss' in x)
            body=chart['aria-label']+'\n\n'+caption.parent.get_text(' ',strip=True)
        elif mode=='thread': body='\n\n'.join(f"### [Post {i}](https://x.com/jxmnop/status/{t['data-tweet']})\n\n{md(t)}" for i,t in enumerate(soup.select('.content-tweet[data-tweet]'),1))
        elif mode=='tree':
            entries=json.loads(soup.select_one('[data-target="ViewerIndexTreeList"]')['data-props'])['entries']
            body='| File | Bytes | SHA-256 (large files) |\n|---|---:|---|\n'+'\n'.join(f"| `{e['path']}` | {e['size']} | `{e.get('lfs',{}).get('oid','')}` |" for e in entries)
        elif mode=='sprint':
            intro=soup.find(string=lambda t:t and 'Co-organized with Formation Research' in t); assert intro
            body=intro.strip()+'\n\n'+'\n'.join('- '+a.get_text(' ',strip=True) for a in soup.select('h3') if a.get_text(strip=True))
        elif mode=='price':
            table=next(t for t in soup.select('table') if 'A100' in t.get_text()); body=md(table)
        elif mode=='abstract':
            if 'arxiv.org' in url: body=md(soup.select_one('.abstract'))
            else: body=md(soup.find(string=lambda x:x and 'Humans are capable of strategically deceptive behavior' in x).parent)
        else: body=md(soup.select_one({'article':'article', 'card':'.model-card-content', 'paper':'article'}[mode]))
    if len(body.strip())<55: raise ValueError((slug,'empty snapshot'))
    stamp=datetime.now(timezone.utc).date().isoformat()
    dest.write_text(f'# {title}\n\nSource: <{url}>  \nRetrieved: {stamp} UTC. Scope: {SCOPES[mode]}.\n\n---\n\n{body.strip()}\n')
    return slug


if __name__=='__main__':
    import sys
    subset = [s for s in SOURCES if not sys.argv[1:] or s[0] in sys.argv[1:]]
    with ThreadPoolExecutor(6) as pool:
        futures = [(s,pool.submit(snapshot,s)) for s in subset]; errors=[]
        for s,f in futures:
            try: print(f.result(),flush=True)
            except Exception as e: errors.append((s[0],repr(e)));print('FAILED',errors[-1],flush=True)
    if errors: raise SystemExit(1)
