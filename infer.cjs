// 출처: ai15-student-demos/demos/week-02-tuesday-pdf-rag/infer.cjs (onnxruntime-web으로 E5·BGE 실행)
const fs = require('node:fs');
const ort = require('onnxruntime-web');

const [, , mode, modelPath] = process.argv;
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
// 스레드가 많을수록 빠름 (BGE 8개 재정렬: 2스레드 15.5초 → 8스레드 7.7초). ORT_THREADS로 바꿀 수 있음.
ort.env.wasm.numThreads = Number(process.env.ORT_THREADS) || Math.min(8, require("node:os").cpus().length);

async function run() {
  const session = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(modelPath)), {
    executionProviders: ['wasm'],
  });
  const results = [];
  const batchSize = mode === 'e5' ? 5 : 2;
  for (let start = 0; start < input.input_ids.length; start += batchSize) {
    const end = start + batchSize;
    const masks = input.attention_mask.slice(start, end);
    const length = Math.max(...masks.map(row => row.reduce((sum, value) => sum + value, 0)));
    const shape = [masks.length, length];
    const feeds = Object.fromEntries(session.inputNames.map(name => [
      name,
      new ort.Tensor('int64', BigInt64Array.from(
        input[name].slice(start, end).flatMap(row => row.slice(0, length)), BigInt,
      ), shape),
    ]));
    const outputs = await session.run(feeds);
    const output = outputs[session.outputNames[0]];
    if (mode === 'bge') {
      results.push(...output.data);
      continue;
    }

    const width = output.dims[2];
    for (const [row, mask] of masks.entries()) {
      // 패딩을 빼고 토큰 벡터를 합친 뒤 벡터의 길이를 1로 맞춘다.
      const pooled = new Float64Array(width);
      for (let token = 0; token < length; token += 1) {
        if (!mask[token]) continue;
        const offset = (row * length + token) * width;
        for (let col = 0; col < width; col += 1) pooled[col] += output.data[offset + col];
      }
      const norm = Math.hypot(...pooled);
      results.push(Array.from(pooled, value => value / norm));
    }
  }
  process.stdout.write(JSON.stringify(results));
}

run().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
