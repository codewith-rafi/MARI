export function Pager({ offset, size, total, onMove }: { offset: number; size: number; total: number; onMove: (offset: number) => void }) {
  if (total <= size && offset === 0) return null;
  return (
    <nav className="tools" aria-label="Pages of the list">
      <button disabled={offset === 0} onClick={() => onMove(Math.max(0, offset - size))}>Previous</button>
      <span>{offset + 1} to {Math.min(total, offset + size)} of {total}</span>
      <button disabled={offset + size >= total} onClick={() => onMove(offset + size)}>Next</button>
    </nav>
  );
}
