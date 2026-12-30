/** Turns the event stream of a run into what the page shows. Pure, so that it can be tested without a browser. */
import type { AgentRole, RunDetail, RunError, RunEvent, RunStatus, ToolCallRecord } from "../api/types";

export interface Step {
  key: string;
  role: AgentRole;
  node: string;
  subQuestionId: string | null;
  state: "running" | "retrying" | "finished" | "failed" | "stopped";
  message: string;
  startedAt: string;
  endedAt: string | null;
}

/** What only the stream tells us. Status, plan and report live on the run itself. */
export interface Activity {
  steps: Step[];
  toolCalls: ToolCallRecord[];
  errors: RunError[];
}

export const NO_ACTIVITY: Activity = { steps: [], toolCalls: [], errors: [] };

export const isFinished = (status: RunStatus): boolean => status === "completed" || status === "failed" || status === "cancelled";

/** Apply an event to the stored run, so that the page does not wait for the next full download. */
export function updateRun(run: RunDetail, event: RunEvent): RunDetail {
  if (event.type === "status") return { ...run, status: event.status };
  if (event.type === "plan") return { ...run, plan: event.plan };
  if (event.type === "report") return { ...run, report: event.report };
  return run;
}

/** The stored run has every call once it is saved, so the longer list wins. */
export function completeActivity(activity: Activity, run: RunDetail): Activity {
  return {
    toolCalls: run.tool_calls.length >= activity.toolCalls.length ? run.tool_calls : activity.toolCalls,
    errors: run.errors.length >= activity.errors.length ? run.errors : activity.errors,
    steps: isFinished(run.status) ? stopOpenSteps(activity.steps) : activity.steps,
  };
}

const isOpen = (step: Step) => step.state === "running" || step.state === "retrying";
const stopOpenSteps = (steps: Step[]): Step[] => (steps.some(isOpen) ? steps.map((s) => (isOpen(s) ? { ...s, state: "stopped" } : s)) : steps);

/** A rejected review is stored among the errors, because that is where a run keeps why it ended early. */
export const rejection = (errors: RunError[]): RunError | undefined => errors.findLast((e) => e.code === "rejected" && e.node === "review");

const sameError = (a: RunError, b: RunError) => a.at === b.at && a.node === b.node && a.code === b.code;

export function applyEvent(state: Activity, event: RunEvent): Activity {
  switch (event.type) {
    case "tool":
      return state.toolCalls.some((c) => c.call_id === event.call.call_id) ? state : { ...state, toolCalls: [...state.toolCalls, event.call] };
    case "error":
      return state.errors.some((e) => sameError(e, event.error)) ? state : { ...state, errors: [...state.errors, event.error] };
    default:
      return state;
    case "step": {
      const subQuestionId = event.sub_question_id ?? null;
      const index = state.steps.findLastIndex((s) => isOpen(s) && s.role === event.role && s.node === event.node && s.subQuestionId === subQuestionId);
      const open = state.steps[index];
      // A node may start again, for a second evidence round or a revision. That is a new step.
      if (!open || event.state === "started") {
        const step: Step = {
          key: `${event.seq}`,
          role: event.role,
          node: event.node,
          subQuestionId,
          state: event.state === "started" ? "running" : event.state,
          message: event.message,
          startedAt: event.at,
          endedAt: event.state === "finished" || event.state === "failed" ? event.at : null,
        };
        return { ...state, steps: [...state.steps, step] };
      }
      const next: Step = {
        ...open,
        state: event.state,
        message: event.message || open.message,
        endedAt: event.state === "retrying" ? null : event.at,
      };
      return { ...state, steps: state.steps.with(index, next) };
    }
  }
}
