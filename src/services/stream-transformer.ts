import type { MaskingConfig } from "../config";
import {
  flushRedactionBuffer,
  type RedactionContext,
  unredactStreamChunk,
} from "../secrets/redact";
import { flushStreamBuffer, type MaskingContext, unmaskStreamChunk } from "./masking";

/**
 * Creates a transform stream that unmasks SSE content
 *
 * Processes Server-Sent Events (SSE) chunks, buffering partial placeholders
 * and unmasking complete ones before forwarding to the client.
 *
 * Supports both PII unmasking and secret unredaction, or either alone.
 */
export function createUnmaskingStream(
  source: ReadableStream<Uint8Array>,
  piiContext: MaskingContext | undefined,
  config: MaskingConfig,
  secretsContext?: RedactionContext,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  let piiBuffer = "";
  let secretsBuffer = "";

  return new ReadableStream({
    async start(controller) {
      const reader = source.getReader();

      try {
        while (true) {
          const { done, value } = await reader.read();

          if (done) {
            // Flush remaining buffer content before closing
            let flushed = "";

            // Flush PII buffer first
            if (piiBuffer && piiContext) {
              flushed = flushStreamBuffer(piiBuffer, piiContext, config);
            } else if (piiBuffer) {
              flushed = piiBuffer;
            }

            // Then flush secrets buffer
            if (secretsBuffer && secretsContext) {
              flushed += flushRedactionBuffer(secretsBuffer, secretsContext);
            } else if (secretsBuffer) {
              flushed += secretsBuffer;
            }

            if (flushed) {
              const finalEvent = {
                id: `flush-${Date.now()}`,
                object: "chat.completion.chunk",
                created: Math.floor(Date.now() / 1000),
                choices: [
                  {
                    index: 0,
                    delta: { content: flushed },
                    finish_reason: null,
                  },
                ],
              };
              controller.enqueue(encoder.encode(`data: ${JSON.stringify(finalEvent)}\n\n`));
            }
            controller.close();
            break;
          }

          const chunk = decoder.decode(value, { stream: true });
          const lines = chunk.split("\n");

          for (const line of lines) {
            if (line.startsWith("data: ")) {
              const data = line.slice(6);

              if (data === "[DONE]") {
                controller.enqueue(encoder.encode("data: [DONE]\n\n"));
                continue;
              }

              try {
                const parsed = JSON.parse(data);
                const content = parsed.choices?.[0]?.delta?.content || "";

                if (content) {
                  let processedContent = content;

                  // First unmask PII if context provided
                  if (piiContext) {
                    const { output, remainingBuffer } = unmaskStreamChunk(
                      piiBuffer,
                      processedContent,
                      piiContext,
                      config,
                    );
                    piiBuffer = remainingBuffer;
                    processedContent = output;
                  }

                  // Then unredact secrets if context provided
                  if (secretsContext && processedContent) {
                    const { output, remainingBuffer } = unredactStreamChunk(
                      secretsBuffer,
                      processedContent,
                      secretsContext,
                    );
                    secretsBuffer = remainingBuffer;
                    processedContent = output;
                  }

                  if (processedContent) {
                    // Update the parsed object with processed content
                    parsed.choices[0].delta.content = processedContent;
                    controller.enqueue(encoder.encode(`data: ${JSON.stringify(parsed)}\n\n`));
                  }
                } else {
                  // Pass through non-content events
                  controller.enqueue(encoder.encode(`data: ${data}\n\n`));
                }
              } catch {
                // Pass through unparseable data
                controller.enqueue(encoder.encode(`${line}\n`));
              }
            } else if (line.trim()) {
              controller.enqueue(encoder.encode(`${line}\n`));
            }
          }
        }
      } catch (error) {
        controller.error(error);
      } finally {
        reader.releaseLock();
      }
    },
  });
}

/**
 * Creates a transform stream for OpenAI Responses API SSE streams.
 *
 * Responses streaming event schemas vary (and may evolve), but commonly contain
 * incremental text in fields like `delta`, `text`, or nested under `output_text`.
 * This transformer is intentionally tolerant: it parses each `data:` JSON payload
 * and applies unmasking/unredaction to likely text fields.
 */
export function createUnmaskingResponsesStream(
  source: ReadableStream<Uint8Array>,
  piiContext: MaskingContext | undefined,
  config: MaskingConfig,
  secretsContext?: RedactionContext,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  let piiBuffer = '';
  let secretsBuffer = '';

  const processText = (text: string) => {
    let processed = text;

    if (piiContext) {
      const { output, remainingBuffer } = unmaskStreamChunk(piiBuffer, processed, piiContext, config);
      piiBuffer = remainingBuffer;
      processed = output;
    }

    if (secretsContext && processed) {
      const { output, remainingBuffer } = unredactStreamChunk(secretsBuffer, processed, secretsContext);
      secretsBuffer = remainingBuffer;
      processed = output;
    }

    return processed;
  };

  return new ReadableStream({
    async start(controller) {
      const reader = source.getReader();

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            // Best-effort flush: emit any remaining buffered text as a final data event.
            const flushedPII = piiContext ? flushStreamBuffer(piiBuffer, piiContext, config) : piiBuffer;
            const flushedSecrets = secretsContext ? flushRedactionBuffer(secretsBuffer, secretsContext) : secretsBuffer;
            const flushed = `${flushedPII}${flushedSecrets}`;
            if (flushed) {
              const finalEvent = { type: 'pasteguard.flush', delta: flushed };
              controller.enqueue(encoder.encode(`data: ${JSON.stringify(finalEvent)}\n\n`));
            }
            controller.close();
            break;
          }

          const chunk = decoder.decode(value, { stream: true });
          const lines = chunk.split('\n');

          for (const line of lines) {
            if (line.startsWith('data: ')) {
              const data = line.slice(6);

              if (data === '[DONE]') {
                controller.enqueue(encoder.encode('data: [DONE]\n\n'));
                continue;
              }

              try {
                const parsed = JSON.parse(data) as any;

                // Common streaming shapes
                if (typeof parsed?.delta === 'string') {
                  parsed.delta = processText(parsed.delta);
                } else if (typeof parsed?.text === 'string') {
                  parsed.text = processText(parsed.text);
                } else if (typeof parsed?.output_text === 'string') {
                  parsed.output_text = processText(parsed.output_text);
                } else if (Array.isArray(parsed?.output_text)) {
                  parsed.output_text = parsed.output_text.map((x: any) =>
                    typeof x === 'string' ? processText(x) : x,
                  );
                }

                controller.enqueue(encoder.encode(`data: ${JSON.stringify(parsed)}\n\n`));
              } catch {
                // Pass through unparseable data
                controller.enqueue(encoder.encode(`${line}\n`));
              }
            } else if (line.trim()) {
              controller.enqueue(encoder.encode(`${line}\n`));
            }
          }
        }
      } catch (error) {
        controller.error(error);
      } finally {
        reader.releaseLock();
      }
    },
  });
}
