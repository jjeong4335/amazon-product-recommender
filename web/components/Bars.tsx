// Horizontal bars with a 95% confidence interval drawn as a whisker.
// Values are fractions; the scale is shared by every row so lengths compare.

export type Bar = {
  label: string;
  note?: string;
  value: number;
  ci?: [number, number] | number[];
  tone: "lead" | "personal" | "plain";
};

export function Bars({ rows, max, format, grow = false, ranked = false, testId }: {
  rows: Bar[];
  max: number;
  format: (v: number) => string;
  grow?: boolean;
  ranked?: boolean;
  testId?: string;
}) {
  const pct = (v: number) => `${Math.min(100, (v / max) * 100)}%`;
  const List = ranked ? "ol" : "ul";
  return (
    <List className={grow ? "bars grow" : "bars"} data-testid={testId}>
      {rows.map((r, i) => (
        <li key={r.label} className={`bar-row tone-${r.tone}`} style={{ ["--i" as string]: i }}>
          {ranked && <span className="bar-rank">{i + 1}</span>}
          <span className="bar-label">
            {r.label}
            {r.note && <span className="bar-note">{r.note}</span>}
          </span>
          <span className="bar-track" aria-hidden>
            <span className="bar-fill" style={{ width: pct(r.value) }} />
            {r.ci && (
              <span className="bar-ci" style={{ left: pct(r.ci[0]), width: `calc(${pct(r.ci[1])} - ${pct(r.ci[0])})` }} />
            )}
          </span>
          <span className="bar-value">
            {format(r.value)}
            {r.ci && <span className="bar-range">{format(r.ci[0])} to {format(r.ci[1])}</span>}
          </span>
        </li>
      ))}
    </List>
  );
}
