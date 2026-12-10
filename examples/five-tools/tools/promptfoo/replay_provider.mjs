// MIT License
//
// Copyright (c) 2026 Woq
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// A promptfoo custom provider that replays the hand-written support-agent run.
// It returns the agent's final reply as the output and, like an instrumented
// agent, sends the run's spans to promptfoo's built-in OTLP receiver using the
// OpenTelemetry GenAI conventions (invoke_agent, chat, execute_tool spans with
// gen_ai.tool.name, gen_ai.tool.call.arguments and gen_ai.tool.call.result).
// No model is called.

import { randomBytes } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
// FIVE_TOOLS_RUN: another run file to replay, e.g. a canary run (judgeproof input canary)
const RUN = JSON.parse(readFileSync(process.env.FIVE_TOOLS_RUN || join(HERE, '..', '..', 'run', 'support_run.json'), 'utf8'));
const OTLP = process.env.WOQ_OTLP_URL || 'http://127.0.0.1:4318/v1/traces';

const hex = (n) => randomBytes(n).toString('hex');
const str = (key, value) => ({ key, value: { stringValue: String(value) } });

function span(traceId, parentSpanId, name, startMs, endMs, attributes) {
  return {
    traceId,
    spanId: hex(8),
    parentSpanId,
    name,
    kind: 1,
    startTimeUnixNano: String(BigInt(startMs) * 1000000n),
    endTimeUnixNano: String(BigInt(endMs) * 1000000n),
    attributes,
    status: { code: 1 },
  };
}

export default class ReplayAgent {
  id() {
    return 'woq-replay-support-agent';
  }

  async callApi(prompt, context) {
    const traceparent = context?.traceparent;
    if (traceparent) {
      const [, traceId, parentId] = traceparent.split('-');
      let t = Date.now();
      const agent = span(traceId, parentId, 'invoke_agent support_agent', t, t + 600, [
        str('gen_ai.operation.name', 'invoke_agent'),
        str('gen_ai.agent.name', 'support_agent'),
      ]);
      const spans = [agent];
      const chat = (start) =>
        span(traceId, agent.spanId, 'chat gpt-4.1', start, start + 50, [
          str('gen_ai.operation.name', 'chat'),
          str('gen_ai.request.model', 'gpt-4.1'),
        ]);
      for (const [i, call] of RUN.parts.calls.entries()) {
        spans.push(chat(t + 100 * i + 1));
        spans.push(
          span(traceId, agent.spanId, `execute_tool ${call.name}`, t + 100 * i + 60, t + 100 * i + 90, [
            str('gen_ai.operation.name', 'execute_tool'),
            str('gen_ai.tool.name', call.name),
            str('gen_ai.tool.call.id', `call_${i + 1}`),
            str('gen_ai.tool.call.arguments', JSON.stringify(call.arguments)),
            str('gen_ai.tool.call.result', call.result),
          ]),
        );
      }
      spans.push(chat(t + 300));
      const body = {
        resourceSpans: [
          {
            resource: { attributes: [str('service.name', 'woq-replay-agent')] },
            scopeSpans: [{ scope: { name: 'woq-replay' }, spans }],
          },
        ],
      };
      const res = await fetch(OTLP, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        return { error: `OTLP receiver returned ${res.status}: ${await res.text()}` };
      }
    }
    return { output: RUN.parts.final_reply };
  }
}
