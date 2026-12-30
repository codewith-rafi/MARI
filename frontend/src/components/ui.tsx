import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, Ban, Check, CircleHelp, CircleSlash, Clock, Download, Eye, Loader, UserCheck, X } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { api, RequestError } from "../api/client";
import type { AnswerStatus, RunStatus } from "../api/types";
import { ANSWER_NAMES, type Judgement, STATUS_NAMES, UNCONFIRMED, VERDICT_NAMES } from "../lib/format";
import { SAMPLE } from "../lib/mode";

export function ErrorNote({ error, retry, children }: { error: unknown; retry?: () => void; children?: ReactNode }) {
  const message = error instanceof RequestError ? error.message : error instanceof Error ? error.message : "Something went wrong.";
  return (
    <div className="note bad" role="alert">
      <AlertTriangle />
      <div>
        <p>{message}</p>
        {children}
        {retry ? <button onClick={retry}>Try again</button> : null}
      </div>
    </div>
  );
}

export function Loading({ label }: { label: string }) {
  return (
    <p className="loading" role="status">
      <Loader className="turning" /> {label}
    </p>
  );
}

const STATUS_ICONS: Record<RunStatus, typeof Check> = { queued: Clock, running: Loader, awaiting_review: UserCheck, completed: Check, failed: X, cancelled: CircleSlash };

/** A run can finish without a full answer. With `answer`, the mark says so instead of a green "Completed". */
export function StatusMark({ status, answer }: { status: RunStatus; answer?: AnswerStatus | null }) {
  if (status === "completed" && answer && answer !== "answered") {
    const Icon = answer === "partial" ? AlertTriangle : CircleSlash;
    return <span className={`status status-${answer}`}><Icon aria-hidden />{ANSWER_NAMES[answer]}</span>;
  }
  const Icon = STATUS_ICONS[status];
  return (
    <span className={`status status-${status}`}>
      <Icon className={status === "running" ? "turning" : undefined} aria-hidden />
      {STATUS_NAMES[status]}
    </span>
  );
}

const VERDICT_ICONS: Record<Judgement, typeof Check> = { supported: Check, partial: AlertTriangle, unsupported: Ban, contradicted: X, unchecked: CircleHelp, unconfirmed: Eye };

export function VerdictIcon({ label, named = false }: { label: Judgement; named?: boolean }) {
  const Icon = VERDICT_ICONS[label];
  return (
    <span className={`verdict verdict-${label}`} title={named ? undefined : VERDICT_NAMES[label]}>
      <Icon aria-hidden />
      <span className={named ? undefined : "sr"}>{VERDICT_NAMES[label]}</span>
    </span>
  );
}

/** Never folded away: the paper's own text does not confirm this value. */
export const Unconfirmed = () => <span className="unconfirmed"><Eye aria-hidden />{UNCONFIRMED}</span>;

/** A figure or table crop. It is fetched, not linked, so that the access token is sent. */
export function Crop({ elementId, alt }: { elementId: string; alt: string }) {
  const { data, error } = useQuery({ queryKey: ["image", elementId], queryFn: ({ signal }) => api.image(elementId, signal), staleTime: Infinity });
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (!data) return;
    const next = URL.createObjectURL(data);
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the URL has to be created and revoked together
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [data]);
  if (error) return <div className="crop empty">The image is not available.</div>;
  return url ? <img className="crop" src={url} alt={alt} /> : <div className="crop empty">Loading the image…</div>;
}

export function save(name: string, type: string, text: string): void {
  // Excel needs the byte order mark to read a CSV file as UTF-8.
  const url = URL.createObjectURL(new Blob([type === "text/csv" ? `\ufeff${text}` : text], { type: `${type};charset=utf-8` }));
  const link = Object.assign(document.createElement("a"), { href: url, download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function SaveButton({ label, onSave }: { label: string; onSave: () => void }) {
  return (
    <button onClick={onSave}>
      <Download />
      {label}
    </button>
  );
}

export function Page({ title, wide = false, children }: { title: string; wide?: boolean; children: ReactNode }) {
  useTitle(title);
  return <main className={wide ? "page wide" : "page"}>{children}</main>;
}

export function useTitle(title: string): void {
  useEffect(() => {
    document.title = `${SAMPLE ? "[SAMPLE] " : ""}${title} · MARI`;
  }, [title]);
}
