import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useDeferredValue, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { authors, plural } from "../lib/format";
import { ErrorNote, Loading } from "./ui";

export function PaperPicker({ selected, onChange, onClose }: { selected: string[]; onChange: (ids: string[]) => void; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [text, setText] = useState("");
  const query = useDeferredValue(text.trim());
  const papers = useQuery({ queryKey: ["papers", query, 200, 0], queryFn: ({ signal }) => api.papers(query, 200, 0, signal), placeholderData: keepPreviousData });
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);
  const toggle = (id: string) => onChange(selected.includes(id) ? selected.filter((s) => s !== id) : [...selected, id]);
  return (
    <dialog ref={dialog} className="picker" onClose={onClose} aria-labelledby="picker-title">
      <h2 id="picker-title">Which papers should be read?</h2>
      <input type="search" placeholder="Title or author" aria-label="Find a paper" value={text} onChange={(e) => setText(e.target.value)} autoFocus />
      <div className="picker-list">
        {papers.error ? <ErrorNote error={papers.error} /> : null}
        {papers.isPending ? <Loading label="Loading papers" /> : null}
        {papers.data?.papers.map((p) => (
          <label key={p.paper_id} className="check">
            <input type="checkbox" checked={selected.includes(p.paper_id)} onChange={() => toggle(p.paper_id)} />
            <span>{p.title}<span className="quiet"> {authors(p.authors ?? [])}, {p.year ?? "year not listed"}</span></span>
          </label>
        ))}
        {papers.data?.papers.length === 0 ? <p className="quiet">No paper matches.</p> : null}
      </div>
      <div className="tools">
        <span>{selected.length ? `${plural(selected.length, "paper")} chosen` : "All papers will be read"}</span>
        <span className="spring" />
        <button onClick={() => onChange([])} disabled={!selected.length}>Read all papers</button>
        <button className="primary" onClick={() => dialog.current?.close()}>Done</button>
      </div>
    </dialog>
  );
}
