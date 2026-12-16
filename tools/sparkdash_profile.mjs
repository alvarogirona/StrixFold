// Prepare tf-dsv41-lanes inputs while the matching HTTP tokenizer is online.
import { writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [repo, dir] = process.argv.slice(2);
const {pickDecodeBenchPrompts} = await import(pathToFileURL(resolve(repo, 'src/shared/llmPrompts.js')));
for (const n of [1, 2, 4, 7, 10]) {
  const requests = [];
  for (const content of pickDecodeBenchPrompts(n, 'prose')) {
    const r = await fetch('http://127.0.0.1:18080/tokenize', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: 'dsv41', messages: [{role: 'user', content}],
        chat_template_kwargs: {enable_thinking: true}}),
    });
    if (!r.ok) throw Error(await r.text());
    const {tokens} = await r.json();
    const i = requests.length;
    requests.push({name: 'prose' + i, prompt: tokens, max_tokens: 96, temperature: 0.7,
      top_k: 20, top_p: 1, seed: 1214 + i});
  }
  console.log(n, requests.map(r => r.prompt.length));
  await writeFile(resolve(dir, 'dash-' + n + '.json'), JSON.stringify({requests}), {flag: 'wx'});
}
