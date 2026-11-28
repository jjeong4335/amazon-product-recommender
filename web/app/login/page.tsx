"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { useAuth } from "@/lib/auth";

export default function LoginPage() {
  const { login, signup } = useAuth();
  const router = useRouter();
  const [creating, setCreating] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await (creating ? signup : login)(email, password);
      const next = new URLSearchParams(window.location.search).get("next");
      router.replace(next && next.startsWith("/") && !next.startsWith("//") ? next : "/wishlist");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="auth">
      <h1>{creating ? "Create an account" : "Sign in"}</h1>
      <form onSubmit={submit}>
        <label>Email
          <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required
                 autoComplete="email" data-testid="email" />
        </label>
        <label>Password
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required
                 minLength={creating ? 8 : undefined} maxLength={128}
                 autoComplete={creating ? "new-password" : "current-password"} data-testid="password" />
        </label>
        {creating && <p className="muted small">At least 8 characters. This is a demo: don&apos;t reuse a real password.</p>}
        {error && <p className="error" role="alert" data-testid="auth-error">{error}</p>}
        <button type="submit" disabled={busy} data-testid="auth-submit">
          {creating ? "Create account" : "Sign in"}
        </button>
      </form>
      <button className="link" onClick={() => { setCreating(!creating); setError(null); }} data-testid="auth-switch">
        {creating ? "I already have an account" : "New here? Create an account"}
      </button>
    </section>
  );
}
