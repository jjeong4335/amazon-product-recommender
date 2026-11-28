"use client";

import Link from "next/link";
import { useAuth } from "@/lib/auth";

export function Nav() {
  const { ready, signedIn, logout } = useAuth();
  return (
    <header className="nav">
      <Link href="/" className="brand">
        <span className="brand-mark" aria-hidden>▲</span> GameFinder
      </Link>
      <nav>
        <Link href="/wishlist" data-testid="nav-wishlist">Wishlist</Link>
        {ready &&
          (signedIn ? (
            <button className="link" onClick={logout} data-testid="nav-logout">Sign out</button>
          ) : (
            <Link href="/login" data-testid="nav-login">Sign in</Link>
          ))}
      </nav>
    </header>
  );
}
