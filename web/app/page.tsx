import Link from "next/link";
import { Bars, type Bar } from "@/components/Bars";
import R from "@/lib/results.json";

// Every number on this page comes from lib/results.json, which
// scripts/export_web_results.py copies from the repository's results/ folder.

const GITHUB = "https://github.com/jjeong4335/amazon-recsys";
const n = (x: number) => x.toLocaleString("en-US");
const f3 = (x: number) => x.toFixed(3);
const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
const signed = (x: number) => (x >= 0 ? `+${f3(x)}` : `−${f3(-x)}`);

export default function Landing() {
  const board = R.leaderboard;
  const [first, second] = board;
  const ranker = board.find((b) => b.model === "ranker")!;
  const recent = board.find((b) => b.model === "recent_popular")!;
  const boardRows: Bar[] = board.map((b) => ({
    label: b.name,
    note: b.personalised ? `different list per player, covers ${pct(b.coverage)} of the catalogue`
                         : `same list for everyone, covers ${pct(b.coverage, 2)} of the catalogue`,
    value: b.ndcg,
    ci: b.ci,
    tone: b === first || b === second ? "lead" : b.personalised ? "personal" : "plain",
  }));
  const cs3 = R.coldstart["3"];
  const coldRows: Bar[] = (["1", "2", "3"] as const).flatMap((s) => [
    { label: `${s} saved ${s === "1" ? "game" : "games"}, wishlist neighbours`, value: R.coldstart[s].wishlist_knn.ndcg,
      ci: R.coldstart[s].wishlist_knn.ci, tone: "personal" as const },
    { label: `${s} saved ${s === "1" ? "game" : "games"}, popularity list`, value: R.coldstart[s].recent_popular.ndcg,
      ci: R.coldstart[s].recent_popular.ci, tone: "plain" as const },
  ]);
  const sc = R.search.category;
  const searchRows: Bar[] = [
    { label: "By meaning (embeddings)", value: sc.semantic.p10, ci: sc.semantic.ci, tone: "lead" },
    { label: "Both, fused", value: sc.hybrid.p10, ci: sc.hybrid.ci, tone: "personal" },
    { label: "Exact words (full-text)", note: `no result for ${sc.keyword.no_result} of ${R.search.queries} queries`,
      value: sc.keyword.p10, ci: sc.keyword.ci, tone: "plain" },
  ];
  const ratio = sc.semantic.p10 / sc.keyword.p10;

  return (
    <article className="landing">
      <header className="hero-board">
        <h1>Which model recommends games best? A plain popularity list nearly won.</h1>
        <p className="lede">
          Five models were scored on the same {n(R.data.eval_users)} Amazon shoppers, each predicting the games a
          shopper reviewed after a fixed date. The score is NDCG@10, higher is better; the thin band is the 95%
          confidence interval.
        </p>
        <Bars rows={boardRows} max={0.025} format={f3} grow ranked testId="leaderboard" />
        <p className="verdict">
          The two-stage ranker and the 180-day popularity list are statistically tied (difference{" "}
          {signed(R.ranker_vs_recent.diff)}, interval {signed(R.ranker_vs_recent.ci[0])} to{" "}
          {signed(R.ranker_vs_recent.ci[1])}). The popularity list shows everyone the same ten games; the ranker
          personalises across {Math.round(ranker.coverage / recent.coverage)}× more of the catalogue, and beats matrix
          factorisation by {signed(R.ranker_vs_als.diff)}.
        </p>
        <div className="actions">
          <Link href="/search" className="button" data-testid="cta-demo">Try the demo</Link>
          <a href={GITHUB} className="button quiet">Read the code</a>
        </div>
      </header>

      <section className="finding">
        <h2>New players: three saved games beat the popularity list</h2>
        <p>
          {pct(R.data.cold_share, 0)} of test reviews come from shoppers or products the models had never seen. For a
          new player, the site sums the item-to-item similarities of the games they save. Tested on{" "}
          {n(cs3.users)} new shoppers, with their first reviews standing in for a wishlist, three saved games
          raised NDCG@10 {(cs3.wishlist_knn.ndcg / cs3.recent_popular.ndcg).toFixed(1)}-fold over the popularity list ({signed(R.coldstart_seed3_diff.diff)}, interval {signed(R.coldstart_seed3_diff.ci[0])} to{" "}
          {signed(R.coldstart_seed3_diff.ci[1])}).
        </p>
        <Bars rows={coldRows} max={0.06} format={f3} />
      </section>

      <section className="finding">
        <h2>Search: by meaning finds {ratio.toFixed(1)}× more of the right products</h2>
        <p>
          {R.search.queries} category searches such as &ldquo;xbox one headsets&rdquo;, against titles only. The
          score is the share of the top ten that belong to the category. Fusing both methods made it worse, so
          meaning is the default. When the query describes a game without naming it, exact-word search returns
          nothing {R.search.describe_keyword_no_result} times out of {n(R.search.describe_queries)}.
        </p>
        <Bars rows={searchRows} max={0.45} format={f3} />
      </section>

      <section className="finding">
        <h2>How the numbers were kept honest</h2>
        <ul className="rules">
          <li>One global cut-off date: models learn from reviews before it and are tested on reviews after it.</li>
          <li>Settings are tuned on a validation period; the test period is scored once per model.</li>
          <li>Item ratings collected in 2023 are never loaded, because they include the test period.</li>
          <li>Every comparison is paired on the same shoppers, with a bootstrap interval.</li>
        </ul>
      </section>

      <section className="finding">
        <h2>How it&apos;s built</h2>
        <ol className="pipeline">
          <li><strong>{n(R.data.interactions)} reviews</strong> from {n(R.data.users)} shoppers and {n(R.data.items)} products</li>
          <li><strong>Candidates</strong> from matrix factorisation, item neighbours and recent popularity</li>
          <li><strong>LightGBM ranker</strong> reorders about {R.candidates_per_user} candidates per shopper</li>
          <li><strong>PostgreSQL + pgvector</strong> hold precomputed lists and title embeddings</li>
          <li><strong>FastAPI</strong> answers in {R.latency_ms.p50} ms at the median, measured on a laptop</li>
          <li><strong>This site</strong>: Next.js and TypeScript, tested in a real browser with Playwright</li>
        </ol>
      </section>
    </article>
  );
}
