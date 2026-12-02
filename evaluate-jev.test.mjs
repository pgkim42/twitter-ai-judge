import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluate } from './evaluate-jev.mjs';

const tweets = [
  ['human-', 'ai', 0.9], ['human-', 'human', 0.2], ['human-', 'human', 0.7],
  ['ai-', 'ai', 0.8], ['ai-', 'inconclusive', 0.9], ['ai-', 'human', 0.9],
].map(([prefix, choice, confidence], i) => ({
  text: prefix + i, label: Number(prefix === 'ai-'), choice, confidence,
}));
const jsonl = tweets.map(({ text, label }) => JSON.stringify({ text, label })).join('\r\n');

function setup({ binary = false, invalidChoice = false, missingAiScore = false } = {}) {
  const calls = [];
  const requests = [];
  const request = async (url, options) => {
    calls.push(url);
    if (url.startsWith('https://huggingface.co/')) {
      assert.equal(options.headers, undefined);
      return new Response(jsonl);
    }
    assert.equal(url, 'https://api.typesafe.ai/v1/systemone');
    assert.equal(options.headers.Authorization, 'Bearer test-key');
    const body = JSON.parse(options.body);
    requests.push(body);
    const { model, state, questions, ...extra } = body;
    assert.deepEqual(extra, {});
    assert.equal(model, 'jev-1.14.0');
    assert.equal(questions.authorship.type, 'choice');
    assert.deepEqual(Object.keys(questions.authorship.criteria), binary ? ['human', 'ai'] : ['human', 'ai', 'inconclusive']);
    const { choice, confidence } = tweets.find(({ text }) => text === state);
    const verdict = invalidChoice ? 'inconclusive' : binary && choice === 'inconclusive' ? 'ai' : choice;
    const ai = verdict === 'ai' ? 0.81 : 0.11;
    const probabilities = missingAiScore ? {} : { ai };
    return Response.json({ model, answers: { authorship: { type: 'choice', choice: verdict, confidence, probabilities } } });
  };
  return { calls, requests, deps: { request, env: { TYPESAFE_API_KEY: 'test-key' } } };
}

test('scores the test split without sending gold labels; counts both kinds of abstention', async () => {
  const { deps, calls } = setup();
  const report = await evaluate(['--split', 'test', '--per-class', '3', '--min-confidence', '0.7'], deps);
  assert.match(calls[0], /\/gpt4o\/test\.json$/);
  assert.equal(calls.length, 7);
  assert.deepEqual(report.responseModels, ['jev-1.14.0']);
  assert.deepEqual(report.metrics.confusion, {
    human: { human: 1, ai: 1, inconclusive: 1 },
    ai: { human: 1, ai: 1, inconclusive: 1 },
  });
  assert.equal(report.metrics.humanFalsePositiveRate, 1 / 3);
  assert.equal(report.metrics.aiRecall, 1 / 3);
  assert.equal(report.metrics.aiPrecision, 0.5);
  assert.equal(report.metrics.inconclusiveRate, 1 / 3);
  assert.ok(Math.abs(report.metrics.coverage - 2 / 3) < 1e-12);
  assert.deepEqual(report.results.find(({ row }) => row === 2), {
    row: 2, gold: 'human', choice: 'human', prediction: 'inconclusive', confidence: 0.2, aiScore: 0.11,
  });
});

test('selects a reproducible balanced sample from validation by default', async () => {
  const { deps, calls } = setup();
  const args = ['--per-class', '2', '--seed', 'tweet-eval'];
  const first = await evaluate(args, deps);
  const second = await evaluate(args, deps);
  assert.match(calls[0], /\/gpt4o\/val\.json$/);
  assert.deepEqual(first, second);
  assert.equal(first.metrics.total, 4);
  assert.equal(new Set(first.results.map(({ row }) => row)).size, 4);
  assert.deepEqual(first.results.map(({ gold }) => gold).sort(), ['ai', 'ai', 'human', 'human']);
});

test('reports null precision when no rows are called AI', async () => {
  const { deps } = setup();
  const report = await evaluate(['--per-class', '3', '--min-confidence', '1'], deps);
  assert.equal(report.metrics.aiPrecision, null);
  assert.equal(report.metrics.inconclusiveRate, 1);
  assert.equal(report.metrics.coverage, 0);
});

test('binary mode sends only human and AI options and keeps low-confidence decisions', async () => {
  const { deps } = setup({ binary: true });
  const report = await evaluate(['--binary', '--per-class', '3'], deps);
  assert.equal(report.binary, true);
  assert.equal(report.metrics.coverage, 1);
  assert.deepEqual(report.metrics.confusion, {
    human: { human: 2, ai: 1, inconclusive: 0 },
    ai: { human: 1, ai: 2, inconclusive: 0 },
  });
  assert.equal(report.results.find(({ row }) => row === 2).prediction, 'human');
});

test('rejects a response without the AI option score', async () => {
  const { deps } = setup({ missingAiScore: true });
  await assert.rejects(evaluate(['--per-class', '1'], deps), /Unexpected Jev response/);
});

test('binary mode rejects an unexpected abstention from Jev', async () => {
  const { deps } = setup({ binary: true, invalidChoice: true });
  await assert.rejects(evaluate(['--binary', '--per-class', '1'], deps), /Unexpected Jev response/);
});

test('balanced binary prompt changes only the Jev instructions', async () => {
  const baseline = setup({ binary: true });
  const changed = setup({ binary: true });
  const args = ['--binary', '--per-class', '1'];
  const before = await evaluate(args, baseline.deps);
  const after = await evaluate([...args, '--binary-prompt', 'balanced'], changed.deps);
  const repeated = setup({ binary: true });
  await evaluate(args, repeated.deps);
  assert.deepEqual(repeated.requests, baseline.requests);
  assert.equal(before.binaryPrompt, 'baseline');
  assert.equal(after.binaryPrompt, 'balanced');
  assert.equal(changed.requests.length, 2);
  for (const [i, request] of changed.requests.entries()) {
    const original = baseline.requests[i];
    assert.match(request.questions.authorship.instructions, /equally likely/);
    assert.notEqual(request.questions.authorship.instructions, original.questions.authorship.instructions);
    assert.deepEqual({
      ...request,
      questions: {
        authorship: {
          ...request.questions.authorship,
          instructions: original.questions.authorship.instructions,
        },
      },
    }, original);
  }
});

test('rejects bad input and absent credentials before making requests', async () => {
  const { calls, deps } = setup();
  await assert.rejects(evaluate(['--split', 'train'], deps), /--split/);
  await assert.rejects(evaluate(['--min-confidence', '1.1'], deps), /--min-confidence/);
  await assert.rejects(evaluate(['--binary', '--min-confidence', '0.5'], deps), /--binary/);
  await assert.rejects(evaluate(['--binary-prompt', 'balanced'], deps), /requires --binary/);
  await assert.rejects(evaluate(['--binary', '--binary-prompt', 'unknown'], deps), /must be baseline or balanced/);
  await assert.rejects(evaluate([], { ...deps, env: {} }), /TYPESAFE_API_KEY/);
  assert.equal(calls.length, 0);
});

test('does not call Jev if the requested balanced sample cannot be drawn', async () => {
  const { calls, deps } = setup();
  await assert.rejects(evaluate(['--per-class', '4'], deps), /fewer than 4 rows/);
  assert.equal(calls.length, 1);
});

test('does not treat a failed Jev request as an abstention', async () => {
  const { deps } = setup();
  const request = (url, options) => url.startsWith('https://api.typesafe.ai/')
    ? new Response(null, { status: 429 })
    : deps.request(url, options);
  await assert.rejects(evaluate(['--per-class', '1'], { ...deps, request }), /Jev returned HTTP 429 for dataset row/);
});
