// Invoke the upstream collector directly (the dashboard's level picker omits 7).
import { execFileSync } from 'node:child_process';
import { open, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [repo, output, reps = '2'] = process.argv.slice(2);
if (!repo || !output || !/^[1-9]$/.test(reps)) {
  throw Error('usage: node tools/sparkdash.mjs SPARKDASH_DIR NEW_FILE.jsonl [REPS]');
}
const rev = execFileSync('git', ['-C', repo, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
const collector = name => import(pathToFileURL(resolve(repo, 'server/collectors', name)));
const {runConcurrencyWave} = await collector('DecodeBench.js');
const {closeLlmStreamAgent} = await collector('LlmStreaming.js');
const config = {baseUrl: 'http://127.0.0.1:18080', modelId: 'dsv41', promptType: 'prose',
  maxTokens: 400, temperature: 0.7, topK: 20, thinking: true};

async function counters() {
  const result = {};
  for (const link of ['thunderbolt0', 'thunderbolt1']) {
    for (const field of ['tx_bytes', 'rx_bytes', 'rx_errors']) {
      result[link + '_' + field] = Number(await readFile('/sys/class/net/' + link + '/statistics/' + field));
    }
  }
  return result;
}

const file = await open(output, 'wx');
try {
  const warm = await runConcurrencyWave({...config, concurrency: 1, maxTokens: 32});
  if (warm.error) throw Error(warm.error);
  for (let rep = 0; rep < Number(reps); rep++) {
    for (const concurrency of [1, 2, 4, 7, 10]) {
      const start = await counters();
      const wave = await runConcurrencyWave({...config, concurrency});
      if (wave.error || wave.streamsOk !== concurrency ||
          wave.streams.some(s => s.completionTokens !== config.maxTokens)) {
        throw Error(JSON.stringify(wave));
      }
      const network = await counters();
      for (const k in network) network[k] -= start[k];
      await file.writeFile(JSON.stringify({rev, rep, config, network, ...wave}) + '\n');
      console.log(rep, concurrency, wave.aggregateDecodeTps, 'tok/s, mean TTFT', wave.meanTtftMs, 'ms');
    }
  }
} finally {
  await file.close();
  await closeLlmStreamAgent();
}
