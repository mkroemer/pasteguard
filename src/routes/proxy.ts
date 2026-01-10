import { zValidator } from "@hono/zod-validator";
import type { Context } from "hono";
import { Hono } from "hono";
import { HTTPException } from "hono/http-exception";
import { proxy } from "hono/proxy";
import { z } from "zod";
import { getConfig, type MaskingConfig, type SecretsDetectionConfig } from "../config";
import {
  detectSecrets,
  extractTextFromRequest,
  type SecretsDetectionResult,
} from "../secrets/detect";
import {
  type RedactionContext,
  redactSecrets,
  unredactResponse,
  unredactSecrets,
} from "../secrets/redact";
import { getRouter, type MaskDecision, type RoutingDecision } from "../services/decision";
import type {
  ChatCompletionRequest,
  ChatCompletionResponse,
  ChatMessage,
  LLMResult,
} from "../services/llm-client";
import type { ResponsesResult } from "../services/llm-client";
import { logRequest, type RequestLogData } from "../services/logger";
import { unmask, unmaskResponse } from "../services/masking";
import {
  createUnmaskingResponsesStream,
  createUnmaskingStream,
} from "../services/stream-transformer";
import { type ContentPart, extractTextContent } from "../utils/content";

// Request validation schema
const ChatCompletionSchema = z
  .object({
    messages: z
      .array(
        z
          .object({
            role: z.enum(["system", "user", "assistant", "tool", "function", "developer"]),
            // Some clients send a single content-part object; accept unknown and normalize later.
            content: z.unknown().optional(),
          })
          .passthrough(), // Allow additional fields like name, tool_calls, etc.
      )
      .min(1, "At least one message is required"),
  })
  .passthrough();

/**
 * OpenAI Chat Completions request keys we forward upstream.
 * Any other keys are ignored to improve compatibility with strict upstream validators.
 *
 * Note: OpenAI's API has evolved; this list aims to be permissive for common/official keys.
 */
const OPENAI_CHAT_COMPLETIONS_ALLOWED_KEYS = new Set<string>([
  'model',
  'messages',
  'temperature',
  'top_p',
  'n',
  'stream',
  'stream_options',
  'stop',
  'max_tokens',
  'max_completion_tokens',
  'presence_penalty',
  'frequency_penalty',
  'logit_bias',
  'logprobs',
  'top_logprobs',
  'user',
  'response_format',
  'seed',
  'tools',
  'tool_choice',
  'parallel_tool_calls',
  // Legacy function-calling fields still seen in the wild
  'functions',
  'function_call',
  // Some clients include metadata-like fields; harmless to pass if supported upstream
  'metadata',
  // Vendor-specific but sometimes used; pass through if present
  'reasoning_effort',
]);

const CLIENT_ONLY_KEYS_TO_STRIP = new Set([
  'promptPrefix',
  // Responses API fields (not part of Chat Completions)
  'instructions',
  'additional_instructions',
  'maxContextTokens',
  'resendFiles',
  'imageDetail',
  'chatGptLabel',
  'modelLabel',
  'greeting',
  'spec',
  'iconURL',
  'agent_id',
  'endpointType',
  'endpoint',
  'addedConvo',
]);

function normalizeMessageContent(content: unknown) {
  if (content == null) {
    return content;
  }
  if (typeof content === 'string') {
    return content;
  }
  if (Array.isArray(content)) {
    return content;
  }
  if (typeof content === 'object') {
    const maybePart = content as Record<string, unknown>;
    // If it looks like a single content-part, wrap it into an array (multimodal format)
    if (typeof maybePart.type === 'string') {
      return [maybePart];
    }
    // If it just has text, treat it as plain text
    if (typeof maybePart.text === 'string') {
      return maybePart.text;
    }
  }
  // Fallback: stringify odd shapes so upstream still receives something readable
  try {
    return JSON.stringify(content);
  } catch {
    return String(content);
  }
}

function normalizeChatCompletionRequest(body: ChatCompletionRequest): ChatCompletionRequest {
  const mutable: Record<string, unknown> = { ...body };

  // Collect possible instruction fields from clients (LibreChat, Responses-style, etc.)
  const promptPrefix = typeof mutable.promptPrefix === 'string' ? (mutable.promptPrefix as string) : '';
  // Accept-but-ignore Responses-style instruction fields for Chat Completions.
  // (They are not part of the official Chat Completions schema.)
  const instructions = typeof mutable.instructions === 'string' ? (mutable.instructions as string) : '';
  const additional =
    typeof mutable.additional_instructions === 'string' ? (mutable.additional_instructions as string) : '';
  for (const key of CLIENT_ONLY_KEYS_TO_STRIP) {
    delete mutable[key];
  }

  // OpenAI-supported way to provide persistent instructions for chat-completions:
  // prepend a system message.
  const combinedInstructions = [promptPrefix, instructions, additional]
    .map((s) => s.trim())
    .filter(Boolean)
    .join('\n')
    .trim();

  // Normalize roles/content
  const normalizedMessages = body.messages.map((m) => {
    const role = (m.role === 'developer' ? 'system' : m.role) as ChatMessage['role'];
    return {
      ...m,
      role,
      content: normalizeMessageContent((m as unknown as { content?: unknown }).content) as any,
    };
  });

  if (combinedInstructions) {
    normalizedMessages.unshift({ role: 'system', content: combinedInstructions } as ChatMessage);
  }

  // Forward only allowed OpenAI Chat Completions keys
  const forwarded: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(mutable)) {
    if (!OPENAI_CHAT_COMPLETIONS_ALLOWED_KEYS.has(key)) {
      continue;
    }
    forwarded[key] = value;
  }

  return { ...(forwarded as ChatCompletionRequest), messages: normalizedMessages };
}

export const proxyRoutes = new Hono();

/**
 * Type guard for MaskDecision
 */
function isMaskDecision(decision: RoutingDecision): decision is MaskDecision {
  return decision.mode === "mask";
}

proxyRoutes.get("/models", (c) => {
  const { upstream } = getRouter().getProvidersInfo();

  return proxy(`${upstream.baseUrl}/models`, {
    headers: {
      Authorization: c.req.header("Authorization"),
    },
  });
});

// --- OpenAI Responses API ---
const ResponsesSchema = z
  .object({
    model: z.string().min(1, "Model is required"),
    input: z.unknown(),
    stream: z.boolean().optional(),
    instructions: z.string().optional(),
  })
  .passthrough();

type ResponsesRequest = Record<string, unknown> & {
  model: string;
  input: unknown;
  stream?: boolean;
  instructions?: string;
};

function isMessageLike(obj: unknown): obj is { role: string; content?: unknown } {
  return !!obj && typeof obj === "object" && typeof (obj as any).role === "string";
}

function normalizeResponsesInputToMessages(input: unknown): ChatMessage[] {
  if (typeof input === "string") {
    return [{ role: "user", content: input }];
  }

  if (Array.isArray(input)) {
    const messages: ChatMessage[] = [];
    for (const item of input) {
      if (isMessageLike(item)) {
        const role = (item.role === "developer" ? "system" : item.role) as ChatMessage["role"];
        messages.push({ role, content: normalizeMessageContent(item.content) as any });
        continue;
      }
      if (typeof item === "string") {
        messages.push({ role: "user", content: item });
      }
    }
    return messages.length ? messages : [{ role: "user", content: JSON.stringify(input) }];
  }

  if (isMessageLike(input)) {
    const role = (input.role === "developer" ? "system" : input.role) as ChatMessage["role"];
    return [{ role, content: normalizeMessageContent(input.content) as any }];
  }

  try {
    return [{ role: "user", content: JSON.stringify(input) }];
  } catch {
    return [{ role: "user", content: String(input) }];
  }
}

function applyMaskedMessagesToResponsesInput(originalInput: unknown, masked: ChatMessage[]): unknown {
  if (typeof originalInput === "string") {
    return extractTextContent(masked[0]?.content);
  }

  if (Array.isArray(originalInput)) {
    let msgIndex = 0;
    return originalInput.map((item) => {
      if (isMessageLike(item) || typeof item === "string") {
        const maskedMsg = masked[msgIndex++];
        if (!maskedMsg) {
          return item;
        }
        if (typeof item === "string") {
          return extractTextContent(maskedMsg.content);
        }
        return { ...item, content: maskedMsg.content };
      }
      return item;
    });
  }

  if (isMessageLike(originalInput)) {
    return { ...originalInput, content: masked[0]?.content };
  }

  return originalInput;
}

function extractTextFromResponsesRequest(body: ResponsesRequest): string {
  const parts: string[] = [];
  if (typeof body.instructions === "string" && body.instructions.trim()) {
    parts.push(body.instructions);
  }
  const messages = normalizeResponsesInputToMessages(body.input);
  for (const m of messages) {
    const text = extractTextContent(m.content);
    if (text) {
      parts.push(text);
    }
  }
  return parts.join("\n");
}

function normalizeResponsesRequest(body: ResponsesRequest): ResponsesRequest {
  const mutable: Record<string, unknown> = { ...body };

  const promptPrefix = typeof mutable.promptPrefix === "string" ? (mutable.promptPrefix as string) : "";
  const additional =
    typeof mutable.additional_instructions === "string" ? (mutable.additional_instructions as string) : "";
  const instructions = typeof mutable.instructions === "string" ? (mutable.instructions as string) : "";

  // Drop known client-only keys (keep spec-compatible fields like `instructions`/`input`)
  for (const key of [
    "promptPrefix",
    "additional_instructions",
    "maxContextTokens",
    "resendFiles",
    "imageDetail",
    "chatGptLabel",
    "modelLabel",
    "greeting",
    "spec",
    "iconURL",
    "agent_id",
    "endpointType",
    "endpoint",
    "addedConvo",
  ]) {
    delete mutable[key];
  }

  const combined = [promptPrefix, instructions, additional]
    .map((s) => s.trim())
    .filter(Boolean)
    .join("\n")
    .trim();

  if (combined) {
    mutable.instructions = combined;
  }

  // Normalize message-like input content shapes (single-part objects etc)
  const input = (mutable as ResponsesRequest).input;
  if (Array.isArray(input)) {
    (mutable as ResponsesRequest).input = input.map((item) => {
      if (isMessageLike(item)) {
        return { ...item, content: normalizeMessageContent(item.content) };
      }
      return item;
    });
  } else if (isMessageLike(input)) {
    (mutable as ResponsesRequest).input = { ...input, content: normalizeMessageContent(input.content) };
  }

  return mutable as ResponsesRequest;
}

function transformJsonStringsDeep(value: unknown, transform: (s: string) => string): unknown {
  if (typeof value === "string") {
    return transform(value);
  }
  if (Array.isArray(value)) {
    return value.map((v) => transformJsonStringsDeep(v, transform));
  }
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj)) {
      out[k] = transformJsonStringsDeep(v, transform);
    }
    return out;
  }
  return value;
}

proxyRoutes.post(
  "/responses",
  zValidator("json", ResponsesSchema, (result, c) => {
    if (!result.success) {
      return c.json(
        {
          error: {
            message: "Invalid request body",
            type: "invalid_request_error",
            param: null,
            code: null,
          },
        },
        400,
      );
    }
  }),
  async (c) => {
    const startTime = Date.now();
    let body = normalizeResponsesRequest(c.req.valid("json") as ResponsesRequest);
    const config = getConfig();
    const router = getRouter();

    let secretsResult: SecretsDetectionResult | undefined;
    let redactionContext: RedactionContext | undefined;
    let secretsRedacted = false;

    if (config.secrets_detection.enabled) {
      const text = extractTextFromResponsesRequest(body);
      secretsResult = detectSecrets(text, config.secrets_detection);

      if (secretsResult.detected) {
        const secretTypes = secretsResult.matches.map((m) => m.type);
        const secretTypesStr = secretTypes.join(",");

        if (config.secrets_detection.action === "block") {
          c.header("X-PasteGuard-Secrets-Detected", "true");
          c.header("X-PasteGuard-Secrets-Types", secretTypesStr);

          logRequest(
            {
              timestamp: new Date().toISOString(),
              mode: config.mode,
              provider: "upstream",
              model: body.model || "unknown",
              piiDetected: false,
              entities: [],
              latencyMs: Date.now() - startTime,
              scanTimeMs: 0,
              language: config.pii_detection.fallback_language,
              languageFallback: false,
              secretsDetected: true,
              secretsTypes: secretTypes,
            },
            c.req.header("User-Agent") || null,
          );

          return c.json(
            {
              error: {
                message: `Request blocked: detected secret material (${secretTypesStr}). Remove secrets and retry.`,
                type: "invalid_request_error",
                param: null,
                code: "secrets_detected",
              },
            },
            400,
          );
        }

        if (config.secrets_detection.action === "redact") {
          const system =
            typeof body.instructions === "string" && body.instructions.trim()
              ? ([{ role: "system", content: body.instructions }] as ChatMessage[])
              : ([] as ChatMessage[]);
          const inputMessages = normalizeResponsesInputToMessages(body.input);
          const combined = [...system, ...inputMessages];

          const redactedMessages = redactMessagesWithSecrets(
            combined,
            secretsResult,
            config.secrets_detection,
          );

          redactionContext = redactedMessages.context;
          secretsRedacted = true;

          if (system.length > 0) {
            body.instructions = extractTextContent(redactedMessages.messages[0].content);
            const redactedInput = redactedMessages.messages.slice(1);
            body.input = applyMaskedMessagesToResponsesInput(body.input, redactedInput);
          } else {
            body.input = applyMaskedMessagesToResponsesInput(body.input, redactedMessages.messages);
          }
        }
      }
    }

    const systemForRouting =
      typeof body.instructions === "string" && body.instructions.trim()
        ? ([{ role: "system", content: body.instructions }] as ChatMessage[])
        : ([] as ChatMessage[]);
    const inputForRouting = normalizeResponsesInputToMessages(body.input);
    const routingMessages = [...systemForRouting, ...inputForRouting];

    let decision: RoutingDecision;
    try {
      decision = await router.decide(routingMessages, secretsResult);
    } catch (error) {
      console.error("PII detection error:", error);
      throw new HTTPException(503, { message: "PII detection service unavailable" });
    }

    if (decision.provider === "local") {
      throw new HTTPException(501, {
        message:
          "Local provider does not support OpenAI Responses API. Use /openai/v1/chat/completions for local routing, or switch to mask mode.",
      });
    }

    const maskingConfig = router.getMaskingConfig();
    const authHeader = c.req.header("Authorization");

    let request: ResponsesRequest = body;
    let maskedContent: string | undefined;

    if (isMaskDecision(decision)) {
      const hasSystem = systemForRouting.length > 0;
      const maskedSystem = hasSystem ? decision.maskedMessages[0] : null;
      const maskedInput = hasSystem ? decision.maskedMessages.slice(1) : decision.maskedMessages;

      request = {
        ...body,
        instructions: maskedSystem ? extractTextContent(maskedSystem.content) : body.instructions,
        input: applyMaskedMessagesToResponsesInput(body.input, maskedInput),
      };
      maskedContent = formatMessagesForLog(decision.maskedMessages);
    }

    try {
      const client = router.getClient("upstream");
      const result: ResponsesResult = await client.responses(request as Record<string, unknown>, authHeader);

      const secretsDetected = secretsResult?.detected ?? false;
      const secretsTypes = secretsResult?.matches.map((m) => m.type) ?? [];
      setPasteGuardHeaders(c, decision, secretsDetected, secretsTypes, secretsRedacted);

      if (result.isStreaming) {
        logRequest(
          {
            timestamp: new Date().toISOString(),
            mode: decision.mode,
            provider: "upstream",
            model: result.model,
            piiDetected: decision.piiResult.hasPII,
            entities: [...new Set(decision.piiResult.newEntities.map((e) => e.entity_type))],
            latencyMs: Date.now() - startTime,
            scanTimeMs: decision.piiResult.scanTimeMs,
            language: decision.piiResult.language,
            languageFallback: decision.piiResult.languageFallback,
            detectedLanguage: decision.piiResult.detectedLanguage,
            maskedContent,
            secretsDetected,
            secretsTypes,
          },
          c.req.header("User-Agent") || null,
        );

        c.header("Content-Type", "text/event-stream");
        c.header("Cache-Control", "no-cache");
        c.header("Connection", "keep-alive");

        const needsPIIUnmasking = isMaskDecision(decision);
        const needsSecretsUnredaction = redactionContext !== undefined;

        if (needsPIIUnmasking || needsSecretsUnredaction) {
          const unmaskingStream = createUnmaskingResponsesStream(
            result.response,
            isMaskDecision(decision) ? decision.maskingContext : undefined,
            maskingConfig,
            redactionContext,
          );
          return c.body(unmaskingStream);
        }

        return c.body(result.response);
      }

      logRequest(
        {
          timestamp: new Date().toISOString(),
          mode: decision.mode,
          provider: "upstream",
          model: result.model,
          piiDetected: decision.piiResult.hasPII,
          entities: [...new Set(decision.piiResult.newEntities.map((e) => e.entity_type))],
          latencyMs: Date.now() - startTime,
          scanTimeMs: decision.piiResult.scanTimeMs,
          language: decision.piiResult.language,
          languageFallback: decision.piiResult.languageFallback,
          detectedLanguage: decision.piiResult.detectedLanguage,
          maskedContent,
          secretsDetected,
          secretsTypes,
        },
        c.req.header("User-Agent") || null,
      );

      let response: unknown = result.response;

      if (isMaskDecision(decision)) {
        response = transformJsonStringsDeep(response, (s) => unmask(s, decision.maskingContext, maskingConfig));
      }

      if (redactionContext) {
        response = transformJsonStringsDeep(response, (s) => unredactSecrets(s, redactionContext));
      }

      return c.json(response);
    } catch (error) {
      console.error("LLM request error:", error);
      const message = error instanceof Error ? error.message : "Unknown error";
      throw new HTTPException(502, { message: `LLM provider error: ${message}` });
    }
  },
);

/**
 * POST /v1/chat/completions - OpenAI-compatible chat completion endpoint
 */
proxyRoutes.post(
  "/chat/completions",
  zValidator("json", ChatCompletionSchema, (result, c) => {
    if (!result.success) {
      return c.json(
        {
          error: {
            message: "Invalid request body",
            type: "invalid_request_error",
            param: null,
            code: null,
          },
        },
        400,
      );
    }
  }),
  async (c) => {
    const startTime = Date.now();
    let body = normalizeChatCompletionRequest(c.req.valid("json") as ChatCompletionRequest);
    const config = getConfig();
    const router = getRouter();

    // Track secrets detection state for response handling
    let secretsResult: SecretsDetectionResult | undefined;
    let redactionContext: RedactionContext | undefined;
    let secretsRedacted = false;

    // Secrets detection runs before PII detection
    if (config.secrets_detection.enabled) {
      const text = extractTextFromRequest(body);
      secretsResult = detectSecrets(text, config.secrets_detection);

      if (secretsResult.detected) {
        const secretTypes = secretsResult.matches.map((m) => m.type);
        const secretTypesStr = secretTypes.join(",");

        // Block action - return 400 error
        if (config.secrets_detection.action === "block") {
          // Set headers before returning error
          c.header("X-PasteGuard-Secrets-Detected", "true");
          c.header("X-PasteGuard-Secrets-Types", secretTypesStr);

          // Log metadata only (no secret content)
          logRequest(
            {
              timestamp: new Date().toISOString(),
              mode: config.mode,
              provider: "upstream", // Note: Request never reached provider
              model: body.model || "unknown",
              piiDetected: false,
              entities: [],
              latencyMs: Date.now() - startTime,
              scanTimeMs: 0,
              language: config.pii_detection.fallback_language,
              languageFallback: false,
              secretsDetected: true,
              secretsTypes: secretTypes,
            },
            c.req.header("User-Agent") || null,
          );

          return c.json(
            {
              error: {
                message: `Request blocked: detected secret material (${secretTypesStr}). Remove secrets and retry.`,
                type: "invalid_request_error",
                param: null,
                code: "secrets_detected",
              },
            },
            400,
          );
        }

        // Redact action - replace secrets with placeholders and continue
        if (config.secrets_detection.action === "redact") {
          const redactedMessages = redactMessagesWithSecrets(
            body.messages,
            secretsResult,
            config.secrets_detection,
          );
          body = { ...body, messages: redactedMessages.messages };
          redactionContext = redactedMessages.context;
          secretsRedacted = true;
        }

        // route_local action is handled in handleCompletion via secretsResult
      }
    }

    let decision: RoutingDecision;
    try {
      decision = await router.decide(body.messages, secretsResult);
    } catch (error) {
      console.error("PII detection error:", error);
      throw new HTTPException(503, { message: "PII detection service unavailable" });
    }

    return handleCompletion(
      c,
      body,
      decision,
      startTime,
      router,
      secretsResult,
      redactionContext,
      secretsRedacted,
    );
  },
);

/**
 * Redacts secrets in all messages based on detection result
 * Returns redacted messages and the redaction context for unredaction
 */
function redactMessagesWithSecrets(
  messages: ChatMessage[],
  secretsResult: SecretsDetectionResult,
  config: SecretsDetectionConfig,
): { messages: ChatMessage[]; context: RedactionContext } {
  // Build a map of message content to redactions
  // Since we concatenated all messages with \n, we need to track positions per message
  let currentOffset = 0;
  const messagePositions: { start: number; end: number }[] = [];

  for (const msg of messages) {
    const text = extractTextContent(msg.content);
    const length = text.length;
    messagePositions.push({ start: currentOffset, end: currentOffset + length });
    currentOffset += length + 1; // +1 for \n separator
  }

  // Create redaction context
  let context: RedactionContext = {
    mapping: {},
    reverseMapping: {},
    counters: {},
  };

  // Apply redactions to each message
  const redactedMessages = messages.map((msg, i) => {
    // Handle null/undefined content
    if (!msg.content) {
      return msg;
    }

    // Handle array content (multimodal messages)
    if (Array.isArray(msg.content)) {
      const msgPos = messagePositions[i];

      // Filter redactions for this message
      const messageRedactions = (secretsResult.redactions || [])
        .filter((r) => r.start >= msgPos.start && r.end <= msgPos.end)
        .map((r) => ({
          ...r,
          start: r.start - msgPos.start,
          end: r.end - msgPos.start,
        }));

      if (messageRedactions.length === 0) {
        return msg;
      }

      // Track offset position within the concatenated text for this message
      // (matches how extractTextContent joins parts with \n)
      let partOffset = 0;
      
      // Redact only text parts of array content with proper offset tracking
      const redactedContent = msg.content.map((part: ContentPart) => {
        if (typeof part.text === "string") {
          const partLength = part.text.length;
          
          // Find redactions that apply to this specific part
          const partRedactions = messageRedactions
            .filter((r) => r.start < partOffset + partLength && r.end > partOffset)
            .map((r) => ({
              ...r,
              start: Math.max(0, r.start - partOffset),
              end: Math.min(partLength, r.end - partOffset),
            }));
          
          if (partRedactions.length > 0) {
            const { redacted, context: updatedContext } = redactSecrets(
              part.text,
              partRedactions,
              config,
              context,
            );
            context = updatedContext;
            partOffset += partLength + 1; // +1 for \n separator
            return { ...part, text: redacted };
          }
          
          partOffset += partLength + 1; // +1 for \n separator
          return part;
        }
        return part;
      });

      return { ...msg, content: redactedContent };
    }

    // Handle string content (text-only messages)
    if (typeof msg.content !== "string") {
      return msg;
    }

    const msgPos = messagePositions[i];

    // Filter redactions that fall within this message's position
    const messageRedactions = (secretsResult.redactions || [])
      .filter((r) => r.start >= msgPos.start && r.end <= msgPos.end)
      .map((r) => ({
        ...r,
        start: r.start - msgPos.start,
        end: r.end - msgPos.start,
      }));

    if (messageRedactions.length === 0) {
      return msg;
    }

    const { redacted, context: updatedContext } = redactSecrets(
      msg.content,
      messageRedactions,
      config,
      context,
    );
    context = updatedContext;

    return { ...msg, content: redacted };
  });

  return { messages: redactedMessages, context };
}

/**
 * Handle chat completion for both route and mask modes
 */
async function handleCompletion(
  c: Context,
  body: ChatCompletionRequest,
  decision: RoutingDecision,
  startTime: number,
  router: ReturnType<typeof getRouter>,
  secretsResult?: SecretsDetectionResult,
  redactionContext?: RedactionContext,
  secretsRedacted?: boolean,
) {
  const client = router.getClient(decision.provider);
  const maskingConfig = router.getMaskingConfig();
  const authHeader = decision.provider === "upstream" ? c.req.header("Authorization") : undefined;

  // Prepare request and masked content for logging
  let request: ChatCompletionRequest = body;
  let maskedContent: string | undefined;

  if (isMaskDecision(decision)) {
    request = { ...body, messages: decision.maskedMessages };
    maskedContent = formatMessagesForLog(decision.maskedMessages);
  }

  try {
    const result = await client.chatCompletion(request, authHeader);

    // Determine secrets state from passed result
    const secretsDetected = secretsResult?.detected ?? false;
    const secretsTypes = secretsResult?.matches.map((m) => m.type) ?? [];

    setPasteGuardHeaders(c, decision, secretsDetected, secretsTypes, secretsRedacted);

    if (result.isStreaming) {
      return handleStreamingResponse(
        c,
        result,
        decision,
        startTime,
        maskedContent,
        maskingConfig,
        secretsDetected,
        secretsTypes,
        redactionContext,
      );
    }

    return handleJsonResponse(
      c,
      result,
      decision,
      startTime,
      maskedContent,
      maskingConfig,
      secretsDetected,
      secretsTypes,
      redactionContext,
    );
  } catch (error) {
    console.error("LLM request error:", error);
    const message = error instanceof Error ? error.message : "Unknown error";
    throw new HTTPException(502, { message: `LLM provider error: ${message}` });
  }
}

/**
 * Set X-PasteGuard response headers
 */
function setPasteGuardHeaders(
  c: Context,
  decision: RoutingDecision,
  secretsDetected?: boolean,
  secretsTypes?: string[],
  secretsRedacted?: boolean,
) {
  c.header("X-PasteGuard-Mode", decision.mode);
  c.header("X-PasteGuard-Provider", decision.provider);
  c.header("X-PasteGuard-PII-Detected", decision.piiResult.hasPII.toString());
  c.header("X-PasteGuard-Language", decision.piiResult.language);
  if (decision.piiResult.languageFallback) {
    c.header("X-PasteGuard-Language-Fallback", "true");
  }
  if (decision.mode === "mask") {
    c.header("X-PasteGuard-PII-Masked", decision.piiResult.hasPII.toString());
  }
  if (secretsDetected && secretsTypes && secretsTypes.length > 0) {
    c.header("X-PasteGuard-Secrets-Detected", "true");
    c.header("X-PasteGuard-Secrets-Types", secretsTypes.join(","));
  }
  if (secretsRedacted) {
    c.header("X-PasteGuard-Secrets-Redacted", "true");
  }
}

/**
 * Handle streaming response
 */
function handleStreamingResponse(
  c: Context,
  result: LLMResult & { isStreaming: true },
  decision: RoutingDecision,
  startTime: number,
  maskedContent: string | undefined,
  maskingConfig: MaskingConfig,
  secretsDetected?: boolean,
  secretsTypes?: string[],
  redactionContext?: RedactionContext,
) {
  logRequest(
    createLogData(
      decision,
      result,
      startTime,
      undefined,
      maskedContent,
      secretsDetected,
      secretsTypes,
    ),
    c.req.header("User-Agent") || null,
  );

  c.header("Content-Type", "text/event-stream");
  c.header("Cache-Control", "no-cache");
  c.header("Connection", "keep-alive");

  // Determine if we need to transform the stream
  const needsPIIUnmasking = isMaskDecision(decision);
  const needsSecretsUnredaction = redactionContext !== undefined;

  if (needsPIIUnmasking || needsSecretsUnredaction) {
    const unmaskingStream = createUnmaskingStream(
      result.response,
      needsPIIUnmasking ? decision.maskingContext : undefined,
      maskingConfig,
      redactionContext,
    );
    return c.body(unmaskingStream);
  }

  return c.body(result.response);
}

/**
 * Handle JSON response
 */
function handleJsonResponse(
  c: Context,
  result: LLMResult & { isStreaming: false },
  decision: RoutingDecision,
  startTime: number,
  maskedContent: string | undefined,
  maskingConfig: MaskingConfig,
  secretsDetected?: boolean,
  secretsTypes?: string[],
  redactionContext?: RedactionContext,
) {
  logRequest(
    createLogData(
      decision,
      result,
      startTime,
      result.response,
      maskedContent,
      secretsDetected,
      secretsTypes,
    ),
    c.req.header("User-Agent") || null,
  );

  let response = result.response;

  // First unmask PII if needed
  if (isMaskDecision(decision)) {
    response = unmaskResponse(response, decision.maskingContext, maskingConfig);
  }

  // Then unredact secrets if needed
  if (redactionContext) {
    response = unredactResponse(response, redactionContext);
  }

  return c.json(response);
}

/**
 * Create log data from decision and result
 */
function createLogData(
  decision: RoutingDecision,
  result: LLMResult,
  startTime: number,
  response?: ChatCompletionResponse,
  maskedContent?: string,
  secretsDetected?: boolean,
  secretsTypes?: string[],
): RequestLogData {
  return {
    timestamp: new Date().toISOString(),
    mode: decision.mode,
    provider: decision.provider,
    model: result.model,
    piiDetected: decision.piiResult.hasPII,
    entities: [...new Set(decision.piiResult.newEntities.map((e) => e.entity_type))],
    latencyMs: Date.now() - startTime,
    scanTimeMs: decision.piiResult.scanTimeMs,
    promptTokens: response?.usage?.prompt_tokens,
    completionTokens: response?.usage?.completion_tokens,
    language: decision.piiResult.language,
    languageFallback: decision.piiResult.languageFallback,
    detectedLanguage: decision.piiResult.detectedLanguage,
    maskedContent,
    secretsDetected,
    secretsTypes,
  };
}

/**
 * Format messages for logging
 */
function formatMessagesForLog(messages: ChatMessage[]): string {
  return messages
    .map((m) => {
      const text = extractTextContent(m.content);
      const isMultimodal = Array.isArray(m.content);
      return `[${m.role}${isMultimodal ? " multimodal" : ""}] ${text}`;
    })
    .join("\n");
}
