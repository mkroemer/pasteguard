/**
 * Utility functions for handling OpenAI message content
 *
 * OpenAI's Chat Completions API supports two content formats:
 * 1. String content (text-only messages)
 * 2. Array content (multimodal messages with text and images)
 */

/**
 * Content part for multimodal messages
 */
export interface ContentPart {
  type: string;
  text?: string;
  image_url?: {
    url: string;
    detail?: string;
  };
}

/**
 * Message content can be a string (text-only) or array (multimodal)
 */
export type MessageContent =
  | string
  | ContentPart[]
  | ContentPart
  | Record<string, unknown>
  | null
  | undefined;

/**
 * Safely extracts text content from a message
 *
 * Handles both string content and array content (multimodal messages).
 * For array content, extracts and concatenates all text parts.
 *
 * @param content - The message content (string, array, null, or undefined)
 * @returns Extracted text content, or empty string if no text found
 *
 * @example
 * // Text-only message
 * extractTextContent("Hello world") // => "Hello world"
 *
 * // Multimodal message
 * extractTextContent([
 *   { type: "text", text: "What's in this image?" },
 *   { type: "image_url", image_url: { url: "..." } }
 * ]) // => "What's in this image?"
 *
 * // Null/undefined
 * extractTextContent(null) // => ""
 */
export function extractTextContent(content: MessageContent): string {
  // Handle null/undefined
  if (!content) {
    return "";
  }

  // Handle string content (simple case)
  if (typeof content === "string") {
    return content;
  }

  // Handle array content (multimodal messages)
  if (Array.isArray(content)) {
    return content
      .filter((part) => typeof part?.text === "string")
      .map((part) => part.text!)
      .join("\n");
  }

  // Handle object content (some clients send a single content-part object)
  if (typeof content === "object") {
    const maybePart = content as Record<string, unknown>;
    const text = maybePart.text;
    if (typeof text === "string") {
      return text;
    }
    const nestedContent = maybePart.content;
    if (typeof nestedContent === "string") {
      return nestedContent;
    }
  }

  // Unexpected type - return empty string
  return "";
}

/**
 * Checks if content has any text
 *
 * @param content - The message content to check
 * @returns true if content contains text, false otherwise
 */
export function hasTextContent(content: MessageContent): boolean {
  return extractTextContent(content).length > 0;
}
