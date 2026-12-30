/** Server-sent events over fetch. EventSource cannot send the access token, so the stream is read by hand. */
import { request, RequestError } from "./client";
import type { RunEvent } from "./types";

/** Split a stream of text into the `data` of each event. Handles chunks that end in the middle of a line. */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let data: string[] = [];
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r\n|\n|\r(?!$)/);
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        else if (line === "" && data.length) {
          yield data.join("\n");
          data = [];
        }
      }
      if (done) return;
    }
  } finally {
    reader.cancel().catch(() => undefined);
  }
}

const wait = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => (clearTimeout(timer), resolve()), { once: true });
  });

interface FollowOptions {
  signal: AbortSignal;
  onEvent: (event: RunEvent) => void;
  onConnection: (state: "live" | "reconnecting") => void;
  /** Asked when the stream ends: true means that nothing more will come. */
  isFinished: () => Promise<boolean>;
}

/** Follow a run until it finishes. A dropped connection resumes after the last event that arrived. */
export async function followRun(runId: string, { signal, onEvent, onConnection, isFinished }: FollowOptions): Promise<void> {
  let last = 0;
  let failures = 0;
  while (!signal.aborted) {
    try {
      const response = await request(`/api/runs/${encodeURIComponent(runId)}/events`, {
        signal,
        headers: { Accept: "text/event-stream", "Last-Event-ID": String(last) },
      });
      onConnection("live");
      if (response.body) {
        for await (const data of readEvents(response.body)) {
          // Events that were already buffered must not reach a page that has moved on.
          if (signal.aborted) return;
          const event = JSON.parse(data) as RunEvent;
          if (event.seq <= last) continue;
          last = event.seq;
          failures = 0;
          onEvent(event);
        }
      }
      if (await isFinished()) return;
    } catch (error) {
      if (signal.aborted) return;
      if (error instanceof RequestError && error.status >= 400 && error.status < 500) throw error;
    }
    if (signal.aborted) return;
    onConnection("reconnecting");
    await wait(Math.min(1000 * 2 ** failures++, 15000), signal);
  }
}
