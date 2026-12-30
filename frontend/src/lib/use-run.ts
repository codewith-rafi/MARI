import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import { followRun } from "../api/sse";
import type { RunDetail } from "../api/types";
import { type Activity, applyEvent, completeActivity, isFinished, NO_ACTIVITY, updateRun } from "./run-state";

/** A run and its live events. */
export function useRun(runId: string) {
  const client = useQueryClient();
  const query = useQuery({ queryKey: ["run", runId], queryFn: ({ signal }) => api.run(runId, signal) });
  const [stream, setStream] = useState<{ runId: string; activity: Activity; connection: "live" | "reconnecting" }>({ runId, activity: NO_ACTIVITY, connection: "live" });
  const found = query.data !== undefined;

  useEffect(() => {
    if (!found) return;
    const control = new AbortController();
    const key = ["run", runId];
    const change = (update: (activity: Activity) => Activity, connection?: "live" | "reconnecting") =>
      setStream((s) => {
        const same = s.runId === runId ? s : { runId, activity: NO_ACTIVITY, connection: "live" as const };
        return { ...same, activity: update(same.activity), connection: connection ?? same.connection };
      });
    change(() => NO_ACTIVITY);
    // Finished runs are followed too: the server replays their events, which gives the timeline.
    const alreadyFinished = isFinished(client.getQueryData<RunDetail>(key)?.status ?? "queued");
    followRun(runId, {
      signal: control.signal,
      onConnection: (connection) => change((a) => a, connection),
      onEvent: (event) => {
        change((activity) => applyEvent(activity, event));
        if (alreadyFinished) return;
        client.setQueryData<RunDetail>(key, (run) => run && updateRun(run, event));
        if (event.type === "status") {
          void client.invalidateQueries({ queryKey: key });
          void client.invalidateQueries({ queryKey: ["runs"] });
        }
      },
      isFinished: async () => alreadyFinished || isFinished((await client.fetchQuery({ queryKey: key, queryFn: () => api.run(runId), staleTime: 0 })).status),
    }).catch(() => client.invalidateQueries({ queryKey: key }));
    return () => control.abort();
  }, [runId, found, client]);

  const run = query.data;
  const activity = run ? completeActivity(stream.runId === runId ? stream.activity : NO_ACTIVITY, run) : NO_ACTIVITY;
  return { run, activity, error: query.error, refetch: query.refetch, reconnecting: stream.connection === "reconnecting" && run !== undefined && !isFinished(run.status) };
}
